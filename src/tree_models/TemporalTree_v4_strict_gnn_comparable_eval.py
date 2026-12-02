from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


DEFAULT_VITAL_SLOTS = [
    "heart_rate",
    "respiratory_rate",
    "temperature",
    "spo2",
    "bp_systolic",
    "bp_diastolic",
]

DEFAULT_LABOR_SLOTS = [
    "creatinine",
    "urea",
    "sodium",
    "potassium",
    "hemoglobin",
    "leukocytes",
    "thrombocytes",
    "albumin",
    "crp",
    "egfr",
]

OBS_PREFIX_TO_GROUP = {
    "ObservationVitals": "vital",
    "ObservationLabor": "labor",
}

ENCOUNTER_KEY_RE = re.compile(r"^Encounter:(.+)$")
OBS_KEY_RE = re.compile(r"^(ObservationVitals|ObservationLabor):(.+)$")


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except TypeError:
        return False


def _to_float(value: Any, default: float = 0.0) -> float:
    if _is_missing(value):
        return default
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(out) or math.isinf(out):
        return default
    return out


def _parse_datetime(value: Any) -> Optional[pd.Timestamp]:
    if _is_missing(value):
        return None
    ts = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(ts):
        return None
    return ts


def _duration_hours(start: Optional[pd.Timestamp], end: Optional[pd.Timestamp]) -> float:
    if start is None or end is None or end < start:
        return 0.0
    return float((end - start).total_seconds() / 3600.0)


def _flatten_json(prefix: str, value: Any, out: Dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if key in {"post_utilization"}:
                continue
            _flatten_json(f"{prefix}_{key}" if prefix else str(key), child, out)
    elif isinstance(value, (list, tuple)):
        out[f"{prefix}_len"] = len(value)
    else:
        out[prefix] = value


def _encode_label(value: Any) -> int:
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return int(value)
    if isinstance(value, bool):
        return int(value)
    text = str(value).strip().lower()
    positive = {"1", "true", "yes", "y", "ja", "readmission", "readmitted", "positive", "case"}
    negative = {"0", "false", "no", "n", "nein", "none", "negative", "control", "clean_control"}
    if text in positive:
        return 1
    if text in negative:
        return 0
    raise ValueError(f"Cannot encode binary label from value={value!r}")


@dataclass
class TemporalTreeFeatureSerializer:
    max_encounters: int = 5
    include_static_features: bool = True
    include_temporal_features: bool = True
    include_trend_features: bool = True
    include_prior_utilization_features: bool = True
    label_key: str = "readmission"
    vital_slots: Sequence[str] = tuple(DEFAULT_VITAL_SLOTS)
    labor_slots: Sequence[str] = tuple(DEFAULT_LABOR_SLOTS)

    def build_dataframe_from_directory(self, directory_path: str) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
        json_files = sorted(fn for fn in os.listdir(directory_path) if fn.endswith(".json"))
        if not json_files:
            raise FileNotFoundError(f"No .json files found in directory_path={directory_path!r}")

        rows: List[Dict[str, Any]] = []
        labels: List[int] = []
        meta_rows: List[Dict[str, Any]] = []

        for file_name in json_files:
            path = os.path.join(directory_path, file_name)
            with open(path, "r") as f:
                graph = json.load(f)
            row, label, meta = self.build_row(graph, file_name=file_name)
            rows.append(row)
            labels.append(label)
            meta_rows.append(meta)

        X = pd.DataFrame(rows)
        y = pd.Series(labels, name=self.label_key)
        meta_df = pd.DataFrame(meta_rows)

        X = X.reindex(sorted(X.columns), axis=1)
        return X, y, meta_df

    def build_row(self, graph: Dict[str, Any], file_name: Optional[str] = None) -> Tuple[Dict[str, Any], int, Dict[str, Any]]:
        attrs = graph.get("attributes", {}) if isinstance(graph.get("attributes"), dict) else {}
        if self.label_key not in attrs:
            stay = attrs.get("stay", {}) if isinstance(attrs.get("stay"), dict) else {}
            if self.label_key in stay:
                label_raw = stay[self.label_key]
            else:
                raise KeyError(f"label_key={self.label_key!r} not found in graph attributes or attributes['stay']")
        else:
            label_raw = attrs[self.label_key]

        label = _encode_label(label_raw)
        patient_reference = str(attrs.get("patient_reference", file_name or "unknown"))

        row: Dict[str, Any] = {}
        if self.include_static_features:
            row.update(self._static_features(attrs))

        if self.include_temporal_features:
            encounter_infos = self._extract_encounters(graph)
            obs_by_encounter = self._extract_observations(graph)
            condition_counts, procedure_counts = self._count_semantic_nodes_by_encounter(graph)
            temporal = self._temporal_features(encounter_infos, obs_by_encounter, condition_counts, procedure_counts)
            row.update(temporal)

            if self.include_trend_features:
                row.update(self._trend_features(temporal))

        meta = {
            "file_name": file_name,
            "patient_reference": patient_reference,
            "label": label,
            "label_raw": label_raw,
        }
        return row, label, meta

    def _static_features(self, attrs: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}

        if "class" in attrs:
            out["static_condition_class"] = attrs.get("class")
        if "cancer_group" in attrs:
            out["static_cancer_group"] = attrs.get("cancer_group")
        if "index_year" in attrs:
            out["static_index_year"] = attrs.get("index_year")
        if "cohort_role" in attrs:
            out["static_cohort_role"] = attrs.get("cohort_role")

        excluded_top_level = {
            self.label_key,
            "post_utilization",
            "patient_reference",
            "download_label",
            "primary_label",
            "sensitivity_label",
        }

        top_level_feature_groups = ["demographics", "stay"]
        if self.include_prior_utilization_features:
            top_level_feature_groups.append("prior_utilization")

        for top_key in top_level_feature_groups:
            value = attrs.get(top_key)
            if not isinstance(value, dict):
                continue
            for key, child in value.items():
                if key == self.label_key:
                    continue
                _flatten_json(f"static_{top_key}_{key}", child, out)

        for key, value in attrs.items():
            if key in excluded_top_level or key in {"demographics", "prior_utilization", "stay"}:
                continue
            if isinstance(value, (dict, list, tuple)):
                continue
            if key in {"class", "cancer_group", "index_year", "cohort_role"}:
                continue
            out[f"static_{key}"] = value

        return out

    def _extract_encounters(self, graph: Dict[str, Any]) -> List[Dict[str, Any]]:
        encounters: List[Dict[str, Any]] = []
        for node in graph.get("nodes", []):
            if not isinstance(node, dict):
                continue
            key = str(node.get("key", ""))
            match = ENCOUNTER_KEY_RE.match(key)
            if not match:
                continue
            enc_id = match.group(1)
            node_attrs = node.get("attributes", {}) if isinstance(node.get("attributes"), dict) else {}
            start = _parse_datetime(node_attrs.get("encounter_start"))
            end = _parse_datetime(node_attrs.get("encounter_end"))
            encounters.append({
                "encounter_id": str(enc_id),
                "key": key,
                "start": start,
                "end": end,
                "duration_hours": _duration_hours(start, end),
            })

        encounters.sort(key=lambda e: e["start"] if e["start"] is not None else pd.Timestamp.min.tz_localize("UTC"), reverse=True)
        return encounters[: self.max_encounters]

    def _extract_observations(self, graph: Dict[str, Any]) -> Dict[str, Dict[str, Dict[str, Any]]]:
        result: Dict[str, Dict[str, Dict[str, Any]]] = {}

        for node in graph.get("nodes", []):
            if not isinstance(node, dict):
                continue
            key = str(node.get("key", ""))
            match = OBS_KEY_RE.match(key)
            if not match:
                continue

            obs_type, enc_id = match.group(1), str(match.group(2))
            group = OBS_PREFIX_TO_GROUP[obs_type]
            attrs = node.get("attributes", {}) if isinstance(node.get("attributes"), dict) else {}
            slots = attrs.get("slots", [])
            vector = attrs.get("vector", [])
            missing_value = _to_float(attrs.get("missing_value", -1.0), default=-1.0)

            slot_map: Dict[str, Dict[str, float]] = {}
            for slot_name, value in zip(slots, vector):
                raw = _to_float(value, default=missing_value)
                missing = 1.0 if _is_missing(value) or abs(raw - missing_value) < 1e-12 else 0.0
                slot_map[str(slot_name)] = {
                    "value": 0.0 if missing else raw,
                    "missing": missing,
                }

            result.setdefault(str(enc_id), {})[group] = slot_map

        return result

    def _count_semantic_nodes_by_encounter(self, graph: Dict[str, Any]) -> Tuple[Dict[str, int], Dict[str, int]]:
        condition_counts: Dict[str, set] = {}
        procedure_counts: Dict[str, set] = {}

        for edge in graph.get("edges", []):
            if not isinstance(edge, dict):
                continue
            source = str(edge.get("source", ""))
            target = str(edge.get("target", ""))
            parts = []
            for endpoint in (source, target):
                if ":" not in endpoint:
                    parts.append(("", ""))
                else:
                    node_type, node_id = endpoint.split(":", 1)
                    parts.append((node_type, node_id))
            (s_type, s_id), (t_type, t_id) = parts

            if s_type == "Encounter" and t_type == "Condition":
                condition_counts.setdefault(str(s_id), set()).add(str(t_id))
            elif t_type == "Encounter" and s_type == "Condition":
                condition_counts.setdefault(str(t_id), set()).add(str(s_id))
            elif s_type == "Encounter" and t_type == "Procedure":
                procedure_counts.setdefault(str(s_id), set()).add(str(t_id))
            elif t_type == "Encounter" and s_type == "Procedure":
                procedure_counts.setdefault(str(t_id), set()).add(str(s_id))

        return (
            {enc_id: len(nodes) for enc_id, nodes in condition_counts.items()},
            {enc_id: len(nodes) for enc_id, nodes in procedure_counts.items()},
        )

    def _temporal_features(
        self,
        encounter_infos: List[Dict[str, Any]],
        obs_by_encounter: Dict[str, Dict[str, Dict[str, Any]]],
        condition_counts: Dict[str, int],
        procedure_counts: Dict[str, int],
    ) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        index_start = encounter_infos[0]["start"] if encounter_infos else None

        for slot_idx in range(self.max_encounters):
            prefix = f"enc{slot_idx}"
            if slot_idx < len(encounter_infos):
                info = encounter_infos[slot_idx]
                enc_id = info["encounter_id"]
                present = 1.0
                start = info["start"]
                days_before_index = 0.0
                if index_start is not None and start is not None:
                    days_before_index = max(0.0, float((index_start - start).total_seconds() / 86400.0))
                duration_hours = _to_float(info.get("duration_hours"), default=0.0)
                n_conditions = float(condition_counts.get(enc_id, 0))
                n_procedures = float(procedure_counts.get(enc_id, 0))
                obs_groups = obs_by_encounter.get(enc_id, {})
            else:
                present = 0.0
                days_before_index = 0.0
                duration_hours = 0.0
                n_conditions = 0.0
                n_procedures = 0.0
                obs_groups = {}

            out[f"{prefix}_present"] = present
            out[f"{prefix}_days_before_index"] = days_before_index
            out[f"{prefix}_duration_hours"] = duration_hours
            out[f"{prefix}_n_conditions"] = n_conditions
            out[f"{prefix}_n_procedures"] = n_procedures

            vital_present = 0
            for slot in self.vital_slots:
                slot_data = obs_groups.get("vital", {}).get(slot)
                value, missing = self._value_missing_from_slot_data(slot_data)
                out[f"{prefix}_vital_{slot}"] = value
                out[f"{prefix}_vital_{slot}_missing"] = missing
                vital_present += int(missing == 0.0)
            out[f"{prefix}_vital_present_count"] = float(vital_present)

            labor_present = 0
            for slot in self.labor_slots:
                slot_data = obs_groups.get("labor", {}).get(slot)
                value, missing = self._value_missing_from_slot_data(slot_data)
                out[f"{prefix}_labor_{slot}"] = value
                out[f"{prefix}_labor_{slot}_missing"] = missing
                labor_present += int(missing == 0.0)
            out[f"{prefix}_labor_present_count"] = float(labor_present)

        out["encounter_real_count_last_window"] = float(len(encounter_infos))
        return out

    @staticmethod
    def _value_missing_from_slot_data(slot_data: Optional[Dict[str, Any]]) -> Tuple[float, float]:
        if not isinstance(slot_data, dict):
            return 0.0, 1.0
        missing = _to_float(slot_data.get("missing"), default=1.0)
        if missing >= 0.5:
            return 0.0, 1.0
        return _to_float(slot_data.get("value"), default=0.0), 0.0

    def _trend_features(self, temporal: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        all_obs = [("vital", slot) for slot in self.vital_slots] + [("labor", slot) for slot in self.labor_slots]

        for group, slot in all_obs:
            values: List[float] = []
            missing_count = 0
            value_by_enc: Dict[int, Optional[float]] = {}
            for enc_idx in range(self.max_encounters):
                value_key = f"enc{enc_idx}_{group}_{slot}"
                missing_key = f"enc{enc_idx}_{group}_{slot}_missing"
                missing = _to_float(temporal.get(missing_key), default=1.0)
                if missing >= 0.5:
                    missing_count += 1
                    value_by_enc[enc_idx] = None
                else:
                    v = _to_float(temporal.get(value_key), default=0.0)
                    values.append(v)
                    value_by_enc[enc_idx] = v

            base = f"trend_{group}_{slot}"
            out[f"{base}_missing_count_last{self.max_encounters}"] = float(missing_count)
            out[f"{base}_available_count_last{self.max_encounters}"] = float(len(values))

            if values:
                out[f"{base}_mean_last{self.max_encounters}"] = float(np.mean(values))
                out[f"{base}_min_last{self.max_encounters}"] = float(np.min(values))
                out[f"{base}_max_last{self.max_encounters}"] = float(np.max(values))
                out[f"{base}_last_available"] = float(values[0])
                out[f"{base}_all_missing"] = 0.0
            else:
                out[f"{base}_mean_last{self.max_encounters}"] = 0.0
                out[f"{base}_min_last{self.max_encounters}"] = 0.0
                out[f"{base}_max_last{self.max_encounters}"] = 0.0
                out[f"{base}_last_available"] = 0.0
                out[f"{base}_all_missing"] = 1.0

            v0 = value_by_enc.get(0)
            v1 = value_by_enc.get(1)
            if v0 is None or v1 is None:
                out[f"{base}_delta_enc0_enc1"] = 0.0
                out[f"{base}_delta_enc0_enc1_missing"] = 1.0
            else:
                out[f"{base}_delta_enc0_enc1"] = float(v0 - v1)
                out[f"{base}_delta_enc0_enc1_missing"] = 0.0

        return out


def train_val_test_split_dataframe(
    X: pd.DataFrame,
    y: pd.Series,
    meta: Optional[pd.DataFrame] = None,
    test_size: float = 0.20,
    val_size: float = 0.20,
    random_state: int = 42,
) -> Dict[str, Any]:
    from sklearn.model_selection import train_test_split

    X = X.copy(deep=True).reset_index(drop=True)
    y_values = np.asarray(pd.Series(y).astype(int).to_numpy(), dtype=np.int64).copy()
    y = pd.Series(y_values.copy(), name=getattr(y, "name", "label"))
    meta = None if meta is None else meta.copy(deep=True).reset_index(drop=True)

    idx = np.arange(len(X), dtype=np.int64).copy()
    stratify_all = y_values.copy()
    train_val_idx, test_idx = train_test_split(
        idx,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_all,
    )

    relative_val_size = val_size / (1.0 - test_size)
    train_val_idx = np.asarray(train_val_idx, dtype=np.int64).copy()
    stratify_train_val = y_values[train_val_idx].copy()
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=relative_val_size,
        random_state=random_state,
        stratify=stratify_train_val,
    )

    train_idx = np.asarray(train_idx, dtype=np.int64).copy()
    val_idx = np.asarray(val_idx, dtype=np.int64).copy()
    test_idx = np.asarray(test_idx, dtype=np.int64).copy()

    return {
        "X_train": X.iloc[train_idx].copy(deep=True).reset_index(drop=True),
        "y_train": y.iloc[train_idx].copy(deep=True).reset_index(drop=True),
        "X_val": X.iloc[val_idx].copy(deep=True).reset_index(drop=True),
        "y_val": y.iloc[val_idx].copy(deep=True).reset_index(drop=True),
        "X_test": X.iloc[test_idx].copy(deep=True).reset_index(drop=True),
        "y_test": y.iloc[test_idx].copy(deep=True).reset_index(drop=True),
        "meta_train": None if meta is None else meta.iloc[train_idx].copy(deep=True).reset_index(drop=True),
        "meta_val": None if meta is None else meta.iloc[val_idx].copy(deep=True).reset_index(drop=True),
        "meta_test": None if meta is None else meta.iloc[test_idx].copy(deep=True).reset_index(drop=True),
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
    }


def fit_transform_tree_splits(split: Dict[str, Any]) -> Dict[str, Any]:
    X_train = split["X_train"].copy()
    X_val = split["X_val"].copy()
    X_test = split["X_test"].copy()

    columns = sorted(set(X_train.columns) | set(X_val.columns) | set(X_test.columns))
    X_train = X_train.reindex(columns=columns)
    X_val = X_val.reindex(columns=columns)
    X_test = X_test.reindex(columns=columns)

    categorical_cols = []
    for col in columns:
        if (
            X_train[col].dtype == "object"
            or X_val[col].dtype == "object"
            or X_test[col].dtype == "object"
            or str(X_train[col].dtype).startswith("category")
        ):
            categorical_cols.append(col)

    category_mappings: Dict[str, Dict[str, int]] = {}
    for col in categorical_cols:
        train_values = X_train[col].fillna("Missing").astype(str)
        categories = sorted(train_values.unique().tolist())
        mapping = {cat: i for i, cat in enumerate(categories)}
        category_mappings[col] = mapping

        def map_series(s: pd.Series) -> pd.Series:
            return s.fillna("Missing").astype(str).map(mapping).fillna(-1).astype(float)

        X_train[col] = map_series(X_train[col])
        X_val[col] = map_series(X_val[col])
        X_test[col] = map_series(X_test[col])

    for df in (X_train, X_val, X_test):
        for col in columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df.fillna(0.0, inplace=True)

    out = dict(split)
    out.update({
        "X_train": X_train.astype(float),
        "X_val": X_val.astype(float),
        "X_test": X_test.astype(float),
        "category_mappings": category_mappings,
        "feature_columns": columns,
    })
    return out


class TemporalTreeTrainer:

    def __init__(
        self,
        algo: str = "gradientboost",
        random_state: int = 42,
        n_estimators: int = 100,
        max_depth: int = 3,
        learning_rate: float = 0.1,
        class_weight: Optional[str] = None,
    ):
        self.algo = algo.lower()
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.class_weight = class_weight
        self.model = self._build_model()

    def _build_model(self):
        if self.algo == "adaboost":
            base_estimator = DecisionTreeClassifier(max_depth=self.max_depth, random_state=self.random_state)
            return AdaBoostClassifier(
                estimator=base_estimator,
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                random_state=self.random_state,
            )
        if self.algo in {"forest", "randomforest", "rf"}:
            return RandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                random_state=self.random_state,
                class_weight=self.class_weight,
                n_jobs=-1,
            )
        if self.algo in {"gradientboost", "gradientboosting", "gb"}:
            return GradientBoostingClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                random_state=self.random_state,
            )
        if self.algo in {"logisticregression", "logreg", "logistic"}:
            return make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=2000, random_state=self.random_state, class_weight=self.class_weight),
            )
        raise ValueError(
            f"Unknown algo={self.algo!r}. Use one of: adaboost, forest, gradientboost, logisticregression."
        )

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series):
        self.model.fit(X_train, y_train)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)
        scores = self.model.decision_function(X)
        probs_1 = 1.0 / (1.0 + np.exp(-scores))
        return np.vstack([1.0 - probs_1, probs_1]).T

    def evaluate(self, X: pd.DataFrame, y: pd.Series, split_name: str = "test") -> Dict[str, Any]:
        preds = self.predict(X)
        probs = self.predict_proba(X)
        pos_probs = probs[:, 1] if probs.ndim == 2 and probs.shape[1] > 1 else probs.ravel()

        metrics: Dict[str, Any] = {
            "split": split_name,
            "n": int(len(y)),
            "accuracy": float(accuracy_score(y, preds)),
            "precision": float(precision_score(y, preds, zero_division=0)),
            "recall": float(recall_score(y, preds, zero_division=0)),
            "f1": float(f1_score(y, preds, zero_division=0)),
            "confusion_matrix": confusion_matrix(y, preds).tolist(),
        }

        if len(np.unique(y)) >= 2:
            metrics["auc"] = float(roc_auc_score(y, pos_probs))
            metrics["ap"] = float(average_precision_score(y, pos_probs))
        else:
            metrics["auc"] = float("nan")
            metrics["ap"] = float("nan")

        return metrics

    def feature_importances(self, feature_columns: Sequence[str], top_k: int = 30) -> pd.DataFrame:
        model = self.model
        if hasattr(model, "named_steps"):
            final = list(model.named_steps.values())[-1]
        else:
            final = model

        if hasattr(final, "feature_importances_"):
            values = np.asarray(final.feature_importances_)
        elif hasattr(final, "coef_"):
            values = np.abs(np.asarray(final.coef_)).reshape(-1)
        else:
            return pd.DataFrame(columns=["feature", "importance"])

        df = pd.DataFrame({"feature": list(feature_columns), "importance": values})
        return df.sort_values("importance", ascending=False).head(top_k).reset_index(drop=True)
