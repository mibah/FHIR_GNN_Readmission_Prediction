from __future__ import annotations

import json
import math
import re
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from scipy.stats import ks_2samp, pointbiserialr

warnings.filterwarnings("ignore")

RUN_MODE = "final_panel"

PARAMS = {
    "data_dir": "data/temporal_primary_case_control",
    "outdir": ".",
    "min_candidate_coverage": 0.10,
    "plot_set": RUN_MODE,
}

DATA_DIR = Path("data/temporal_filtered_stric")

LAB_SLOTS = [
    "creatinine", "urea", "sodium", "potassium", "hemoglobin",
    "leukocytes", "thrombocytes", "albumin", "crp", "egfr",
]

ROUTINE_LAB_PANEL_SLOTS = [
    "sodium", "potassium", "hemoglobin", "thrombocytes", "leukocytes", "creatinine"
]
VITAL_SLOTS = [
    "heart_rate", "respiratory_rate", "temperature", "spo2", "bp_systolic", "bp_diastolic",
]
MISSING_SENTINELS = {-1, -1.0, "-1", "-1.0", "", "None", "none", "nan", "NaN", None}
ENCOUNTER_RE = re.compile(r"^Encounter:(.+)$")
OBS_RE = re.compile(r"^(ObservationVitals|ObservationLabor):(.+)$")

LAB_REFERENCE_RANGES = {
    "crp": (None, 5.0),
    "leukocytes": (4.0, 10.0),
    "creatinine": (0.6, 1.3),
    "urea": (7.0, 20.0),
    "sodium": (135.0, 145.0),
    "potassium": (3.5, 5.0),
    "hemoglobin": (12.0, 17.5),
    "thrombocytes": (150.0, 450.0),
    "albumin": (3.5, 5.0),
    "egfr": (60.0, None),
}
VITAL_REFERENCE_RANGES = {
    "heart_rate": (50.0, 100.0),
    "respiratory_rate": (12.0, 20.0),
    "temperature": (36.0, 38.0),
    "spo2": (94.0, None),
    "bp_systolic": (90.0, 180.0),
    "bp_diastolic": (60.0, 120.0),
}


def _is_missing(value: Any) -> bool:
    if value in MISSING_SENTINELS:
        return True
    try:
        if pd.isna(value):
            return True
    except Exception:
        pass
    return False


def _to_float(value: Any) -> float:
    if _is_missing(value):
        return np.nan
    try:
        out = float(value)
    except Exception:
        return np.nan
    if math.isnan(out) or math.isinf(out) or out == -1.0:
        return np.nan
    return out


def _parse_datetime(value: Any) -> Optional[pd.Timestamp]:
    if _is_missing(value):
        return None
    ts = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(ts):
        return None
    return ts


def _normalize_label(value: Any) -> str:
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if value is None:
        return "Unknown"
    s = str(value).strip().lower()
    if s in {"1", "yes", "true", "y", "readmitted", "case"}:
        return "Yes"
    if s in {"0", "no", "false", "n", "not_readmitted", "non-readmitted", "control"}:
        return "No"
    return str(value).strip().capitalize() if str(value).strip() else "Unknown"


def _binary_readmission(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().map({
        "yes": 1, "true": 1, "1": 1, "case": 1,
        "no": 0, "false": 0, "0": 0, "control": 0,
    })


def _node_key(node: Dict[str, Any], fallback: str = "") -> str:
    key = node.get("key")
    if isinstance(key, str):
        return key
    attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
    label = attrs.get("label")
    if isinstance(label, str):
        return label
    for k in ("id", "node_id", "reference", "resource_id"):
        val = node.get(k)
        if val is not None:
            return str(val)
    return fallback


def _node_attrs(node: Dict[str, Any]) -> Dict[str, Any]:
    attrs = node.get("attributes")
    return attrs if isinstance(attrs, dict) else {}


def _node_type(node: Dict[str, Any], key: Optional[str] = None) -> str:
    attrs = _node_attrs(node)
    for obj in (attrs, node):
        for k in ("node_type", "type", "resourceType", "resource_type", "label"):
            val = obj.get(k) if isinstance(obj, dict) else None
            if isinstance(val, str):
                if ":" in val:
                    return val.split(":", 1)[0]
                return val
    key = key or _node_key(node)
    if ":" in key:
        return key.split(":", 1)[0]
    m = re.match(r"([A-Za-z]+)", key)
    return m.group(1) if m else "Unknown"


def _flatten_nodes(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw_nodes = data.get("nodes", [])
    out: List[Dict[str, Any]] = []

    if isinstance(raw_nodes, list):
        for i, node in enumerate(raw_nodes):
            if not isinstance(node, dict):
                node = {"value": node}
            node = dict(node)
            key = _node_key(node, fallback=f"node_{i}")
            node["_key"] = key
            node["_type"] = _node_type(node, key)
            out.append(node)
        return out

    if isinstance(raw_nodes, dict):
        for group_type, group in raw_nodes.items():
            if isinstance(group, dict):
                iterator = group.items()
            elif isinstance(group, list):
                iterator = enumerate(group)
            else:
                continue
            for raw_key, node in iterator:
                if not isinstance(node, dict):
                    node = {"value": node}
                node = dict(node)
                key = _node_key(node, fallback=str(raw_key))
                if ":" not in key and str(group_type) not in key:
                    key = f"{group_type}:{key}"
                node["_key"] = key
                node["_type"] = str(group_type)
                out.append(node)
    return out


def _get_first(mapping: Dict[str, Any], keys: Sequence[str]) -> Any:
    for k in keys:
        if k in mapping and not _is_missing(mapping[k]):
            return mapping[k]
    return None


def _finite_values(values: Sequence[float]) -> List[float]:
    return [float(v) for v in values if not np.isnan(_to_float(v))]


def _safe_mean(values: Sequence[float]) -> float:
    vals = _finite_values(values)
    return float(np.mean(vals)) if vals else np.nan


def _safe_max(values: Sequence[float]) -> float:
    vals = _finite_values(values)
    return float(np.max(vals)) if vals else np.nan


def _safe_min(values: Sequence[float]) -> float:
    vals = _finite_values(values)
    return float(np.min(vals)) if vals else np.nan


def _encounter_datetime(node: Dict[str, Any]) -> Optional[pd.Timestamp]:
    attrs = _node_attrs(node)
    raw = _get_first(attrs, [
        "encounter_start", "start", "period_start", "time", "date", "timestamp",
        "admission_date", "admit_time",
    ])
    if raw is None:
        period = attrs.get("period") if isinstance(attrs.get("period"), dict) else {}
        raw = _get_first(period, ["start"])
    if raw is None:
        period = node.get("period") if isinstance(node.get("period"), dict) else {}
        raw = _get_first(period, ["start"])
    return _parse_datetime(raw)


def _encounter_id_from_key(key: str) -> Optional[str]:
    m = ENCOUNTER_RE.match(key)
    return m.group(1) if m else None


def _obs_kind_and_encounter(key: str) -> Tuple[Optional[str], Optional[str]]:
    m = OBS_RE.match(key)
    if not m:
        return None, None
    kind = "vital" if m.group(1) == "ObservationVitals" else "lab"
    return kind, m.group(2)


def _vector_from_attrs(attrs: Dict[str, Any], expected_slots: Sequence[str]) -> Dict[str, float]:
    vector = attrs.get("vector")
    slots = attrs.get("slots")

    if isinstance(vector, list):
        if isinstance(slots, list) and len(slots) == len(vector):
            values = {str(slot): _to_float(val) for slot, val in zip(slots, vector)}
            return {slot: values.get(slot, np.nan) for slot in expected_slots}
        if len(vector) == len(expected_slots):
            return {slot: _to_float(val) for slot, val in zip(expected_slots, vector)}

    for vector_key in ("values", "value", "features", "feature_vector", "observation_values", "x"):
        val = attrs.get(vector_key)
        if isinstance(val, list) and len(val) == len(expected_slots):
            return {slot: _to_float(v) for slot, v in zip(expected_slots, val)}

    return {slot: _to_float(attrs.get(slot)) for slot in expected_slots}


def _read_observation_node(node: Dict[str, Any]) -> Tuple[Optional[str], Optional[str], Dict[str, float]]:
    key = str(node.get("_key", _node_key(node)))
    attrs = _node_attrs(node)
    kind, enc_id = _obs_kind_and_encounter(key)

    ntype = str(node.get("_type", "")) or str(attrs.get("node_type", ""))
    if kind is None:
        if "ObservationVitals" in ntype or "Vitals" in key:
            kind = "vital"
        elif "ObservationLabor" in ntype or "Labor" in key:
            kind = "lab"

    if enc_id is None:
        raw_enc = attrs.get("encounter_id") or attrs.get("encounter") or attrs.get("encounter_reference")
        if isinstance(raw_enc, str):
            enc_id = raw_enc.replace("Encounter:", "").replace("Encounter/", "")

    if kind == "lab":
        return kind, enc_id, _vector_from_attrs(attrs, LAB_SLOTS)
    if kind == "vital":
        return kind, enc_id, _vector_from_attrs(attrs, VITAL_SLOTS)
    return None, None, {}


def _latest_available(by_enc: Dict[str, Dict[str, float]], slot: str, ordered_enc_ids: List[str]) -> float:
    for enc_id in reversed(ordered_enc_ids):
        values = by_enc.get(enc_id, {})
        val = _to_float(values.get(slot))
        if not np.isnan(val):
            return val
    for values in by_enc.values():
        val = _to_float(values.get(slot))
        if not np.isnan(val):
            return val
    return np.nan


def _slot_values(by_enc: Dict[str, Dict[str, float]], slot: str, ordered_enc_ids: List[str]) -> List[float]:
    values: List[float] = []
    used = set()
    for enc_id in ordered_enc_ids:
        used.add(enc_id)
        val = _to_float(by_enc.get(enc_id, {}).get(slot))
        if not np.isnan(val):
            values.append(val)
    for enc_id, enc_values in by_enc.items():
        if enc_id in used:
            continue
        val = _to_float(enc_values.get(slot))
        if not np.isnan(val):
            values.append(val)
    return values


def _availability_fraction(by_enc: Dict[str, Dict[str, float]], slots: Sequence[str], encounter_count: int) -> float:
    if encounter_count <= 0:
        return np.nan
    observed = 0
    for enc_values in by_enc.values():
        for slot in slots:
            if not np.isnan(_to_float(enc_values.get(slot))):
                observed += 1
    denom = encounter_count * len(slots)
    return observed / denom if denom else np.nan


def _routine_lab_panel_coverage(labs_by_enc: Dict[str, Dict[str, float]], encounter_count: int) -> float:
    return _availability_fraction(labs_by_enc, ROUTINE_LAB_PANEL_SLOTS, encounter_count)


def _is_abnormal(slot: str, value: Any, ranges: Dict[str, Tuple[Optional[float], Optional[float]]]) -> Optional[bool]:
    val = _to_float(value)
    if np.isnan(val) or slot not in ranges:
        return None
    low, high = ranges[slot]
    if low is not None and val < low:
        return True
    if high is not None and val > high:
        return True
    return False


def _abnormal_fraction(by_enc: Dict[str, Dict[str, float]], slots: Sequence[str], ranges: Dict[str, Tuple[Optional[float], Optional[float]]]) -> float:
    abnormal = 0
    observed = 0
    for enc_values in by_enc.values():
        for slot in slots:
            res = _is_abnormal(slot, enc_values.get(slot), ranges)
            if res is None:
                continue
            observed += 1
            abnormal += int(res)
    return abnormal / observed if observed else np.nan


def _encounter_abnormal_fraction(by_enc: Dict[str, Dict[str, float]], slots: Sequence[str], ranges: Dict[str, Tuple[Optional[float], Optional[float]]], ordered_enc_ids: List[str]) -> float:
    flags = []
    for enc_id in ordered_enc_ids:
        enc_values = by_enc.get(enc_id, {})
        seen = False
        any_abnormal = False
        for slot in slots:
            res = _is_abnormal(slot, enc_values.get(slot), ranges)
            if res is None:
                continue
            seen = True
            any_abnormal = any_abnormal or bool(res)
        if seen:
            flags.append(any_abnormal)
    return float(np.mean(flags)) if flags else np.nan


def news2_resp_rate(rr: Any) -> float:
    rr = _to_float(rr)
    if np.isnan(rr):
        return np.nan
    if rr <= 8:
        return 3
    if rr <= 11:
        return 1
    if rr <= 20:
        return 0
    if rr <= 24:
        return 2
    return 3


def news2_spo2_scale1(spo2: Any) -> float:
    spo2 = _to_float(spo2)
    if np.isnan(spo2):
        return np.nan
    if spo2 <= 91:
        return 3
    if spo2 <= 93:
        return 2
    if spo2 <= 95:
        return 1
    return 0


def news2_sbp(sbp: Any) -> float:
    sbp = _to_float(sbp)
    if np.isnan(sbp):
        return np.nan
    if sbp <= 90:
        return 3
    if sbp <= 100:
        return 2
    if sbp <= 110:
        return 1
    if sbp <= 219:
        return 0
    return 3


def news2_pulse(hr: Any) -> float:
    hr = _to_float(hr)
    if np.isnan(hr):
        return np.nan
    if hr <= 40:
        return 3
    if hr <= 50:
        return 1
    if hr <= 90:
        return 0
    if hr <= 110:
        return 1
    if hr <= 130:
        return 2
    return 3


def news2_temperature(temp: Any) -> float:
    temp = _to_float(temp)
    if np.isnan(temp):
        return np.nan
    if temp > 45:
        temp = (temp - 32.0) * 5.0 / 9.0
    if temp <= 35.0:
        return 3
    if temp <= 36.0:
        return 1
    if temp <= 38.0:
        return 0
    if temp <= 39.0:
        return 1
    return 2


def partial_news2_from_vitals(v: Dict[str, float]) -> Tuple[float, int, float]:
    components = [
        news2_resp_rate(v.get("respiratory_rate")),
        news2_spo2_scale1(v.get("spo2")),
        news2_sbp(v.get("bp_systolic")),
        news2_pulse(v.get("heart_rate")),
        news2_temperature(v.get("temperature")),
    ]
    valid = [c for c in components if not np.isnan(_to_float(c))]
    if not valid:
        return np.nan, 0, 0.0
    return float(np.sum(valid)), len(valid), len(valid) / 5.0


def _news2_summaries(vitals_by_enc: Dict[str, Dict[str, float]], ordered_enc_ids: List[str]) -> Dict[str, float]:
    scores = []
    coverages = []
    latest = np.nan
    for enc_id in ordered_enc_ids:
        score, n_components, coverage = partial_news2_from_vitals(vitals_by_enc.get(enc_id, {}))
        if n_components > 0:
            scores.append(score)
            coverages.append(coverage)
            latest = score
    for enc_id, v in vitals_by_enc.items():
        if enc_id in set(ordered_enc_ids):
            continue
        score, n_components, coverage = partial_news2_from_vitals(v)
        if n_components > 0:
            scores.append(score)
            coverages.append(coverage)
            if np.isnan(latest):
                latest = score
    max_score = _safe_max(scores)
    return {
        "latest_news2_vitals_only": latest,
        "max_news2_vitals_only_last5": max_score,
        "mean_news2_vitals_only_last5": _safe_mean(scores),
        "news2_vitals_component_coverage_mean": _safe_mean(coverages),
        "news2_vitals_encounter_count": len(scores),
        "any_partial_news2_ge5_last5": float(max_score >= 5) if not np.isnan(max_score) else np.nan,
    }


def extract_features(file_path: Path) -> Dict[str, Any]:
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    attrs = data.get("attributes") if isinstance(data.get("attributes"), dict) else {}
    demographics = attrs.get("demographics") if isinstance(attrs.get("demographics"), dict) else {}
    nodes = _flatten_nodes(data)

    encounter_records = []
    for idx, node in enumerate(nodes):
        key = str(node.get("_key", ""))
        if not key.startswith("Encounter:") and node.get("_type") != "Encounter":
            continue
        enc_id = _encounter_id_from_key(key) or key.replace("Encounter:", "")
        encounter_records.append({"encounter_id": enc_id, "dt": _encounter_datetime(node), "idx": idx})

    encounter_records = sorted(
        encounter_records,
        key=lambda r: (r["dt"] is None, r["dt"] if r["dt"] is not None else pd.Timestamp.min.tz_localize("UTC"), r["idx"]),
    )
    ordered_enc_ids = [r["encounter_id"] for r in encounter_records]
    encounter_count = len(ordered_enc_ids)
    dated = [r["dt"] for r in encounter_records if r["dt"] is not None]
    trajectory_span_days = float((max(dated) - min(dated)).days) if len(dated) >= 2 else np.nan

    labs_by_enc: Dict[str, Dict[str, float]] = defaultdict(lambda: {slot: np.nan for slot in LAB_SLOTS})
    vitals_by_enc: Dict[str, Dict[str, float]] = defaultdict(lambda: {slot: np.nan for slot in VITAL_SLOTS})

    for node in nodes:
        key = str(node.get("_key", ""))
        if not (key.startswith("Observation") or "Observation" in str(node.get("_type", ""))):
            continue
        kind, enc_id, values = _read_observation_node(node)
        if enc_id is None or kind is None:
            continue
        target = labs_by_enc if kind == "lab" else vitals_by_enc
        slots = LAB_SLOTS if kind == "lab" else VITAL_SLOTS
        for slot in slots:
            val = _to_float(values.get(slot))
            if not np.isnan(val):
                target[enc_id][slot] = val

    row: Dict[str, Any] = {
        "patient_reference": attrs.get("patient_reference", file_path.stem),
        "readmission": _normalize_label(attrs.get("readmission", attrs.get("label", "Unknown"))),
        "Age": _to_float(demographics.get("Age", demographics.get("age"))),
        "encounter_count_last5": encounter_count,
        "trajectory_span_days": trajectory_span_days,
        "lab_available_fraction_last5": _availability_fraction(labs_by_enc, LAB_SLOTS, encounter_count),
        "routine_lab_panel_coverage_last5": _routine_lab_panel_coverage(labs_by_enc, encounter_count),
        "vital_available_fraction_last5": _availability_fraction(vitals_by_enc, VITAL_SLOTS, encounter_count),
        "abnormal_lab_fraction_last5": _abnormal_fraction(labs_by_enc, LAB_SLOTS, LAB_REFERENCE_RANGES),
        "abnormal_vital_fraction_last5": _abnormal_fraction(vitals_by_enc, VITAL_SLOTS, VITAL_REFERENCE_RANGES),
        "encounter_with_any_abnormal_lab_fraction_last5": _encounter_abnormal_fraction(labs_by_enc, LAB_SLOTS, LAB_REFERENCE_RANGES, ordered_enc_ids),
        "encounter_with_any_abnormal_vital_fraction_last5": _encounter_abnormal_fraction(vitals_by_enc, VITAL_SLOTS, VITAL_REFERENCE_RANGES, ordered_enc_ids),
    }

    for slot in LAB_SLOTS:
        vals = _slot_values(labs_by_enc, slot, ordered_enc_ids)
        row[f"latest_available_{slot}"] = _latest_available(labs_by_enc, slot, ordered_enc_ids)
        row[f"max_{slot}_last5"] = _safe_max(vals)
        row[f"min_{slot}_last5"] = _safe_min(vals)
        row[f"mean_{slot}_last5"] = _safe_mean(vals)
        row[f"{slot}_coverage_last5"] = len(vals) / encounter_count if encounter_count else np.nan
    for slot in VITAL_SLOTS:
        vals = _slot_values(vitals_by_enc, slot, ordered_enc_ids)
        row[f"latest_available_{slot}"] = _latest_available(vitals_by_enc, slot, ordered_enc_ids)
        row[f"max_{slot}_last5"] = _safe_max(vals)
        row[f"min_{slot}_last5"] = _safe_min(vals)
        row[f"mean_{slot}_last5"] = _safe_mean(vals)
        row[f"{slot}_coverage_last5"] = len(vals) / encounter_count if encounter_count else np.nan

    row.update(_news2_summaries(vitals_by_enc, ordered_enc_ids))
    return row


def load_all_patients(data_dir: Path) -> pd.DataFrame:
    rows = []
    for file in sorted(data_dir.glob("*.json")):
        try:
            rows.append(extract_features(file))
        except Exception as exc:
            print(f"⚠️ Error loading {file.name}: {exc}")
    return pd.DataFrame(rows)


def _coverage(df: pd.DataFrame, col: str) -> float:
    return float(df[col].notna().mean()) if col in df.columns and len(df) else 0.0


def base_candidates() -> List[str]:
    return [
        "Age",
        "encounter_count_last5",
        "trajectory_span_days",
        "lab_available_fraction_last5",
        "routine_lab_panel_coverage_last5",
        "vital_available_fraction_last5",
        "abnormal_lab_fraction_last5",
        "abnormal_vital_fraction_last5",
        "encounter_with_any_abnormal_lab_fraction_last5",
        "encounter_with_any_abnormal_vital_fraction_last5",
        "latest_news2_vitals_only",
        "max_news2_vitals_only_last5",
        "mean_news2_vitals_only_last5",
        "news2_vitals_component_coverage_mean",
        "any_partial_news2_ge5_last5",
        "max_heart_rate_last5",
        "mean_heart_rate_last5",
        "max_respiratory_rate_last5",
        "min_spo2_last5",
        "min_bp_systolic_last5",
        "max_temperature_last5",
        "max_crp_last5",
        "max_leukocytes_last5",
        "max_creatinine_last5",
        "min_egfr_last5",
        "max_urea_last5",
        "min_albumin_last5",
        "min_hemoglobin_last5",
        "heart_rate_coverage_last5",
        "spo2_coverage_last5",
        "respiratory_rate_coverage_last5",
        "crp_coverage_last5",
        "leukocytes_coverage_last5",
        "creatinine_coverage_last5",
        "egfr_coverage_last5",
    ]


def figure5_feature_sets() -> Dict[str, List[str]]:
    final_panel = [
        "Age",
        "encounter_count_last5",
        "trajectory_span_days",
        "lab_available_fraction_last5",
        "vital_available_fraction_last5",
        "routine_lab_panel_coverage_last5",
        "spo2_coverage_last5",
        "max_news2_vitals_only_last5",
        "max_heart_rate_last5",
    ]
    coverage_news2 = [
        "Age",
        "encounter_count_last5",
        "trajectory_span_days",
        "lab_available_fraction_last5",
        "vital_available_fraction_last5",
        "crp_coverage_last5",
        "leukocytes_coverage_last5",
        "spo2_coverage_last5",
        "max_news2_vitals_only_last5",
    ]
    coverage_plus_hr = [
        "Age",
        "encounter_count_last5",
        "trajectory_span_days",
        "lab_available_fraction_last5",
        "vital_available_fraction_last5",
        "crp_coverage_last5",
        "spo2_coverage_last5",
        "max_news2_vitals_only_last5",
        "max_heart_rate_last5",
    ]
    return {
        "final_panel": final_panel,
        "coverage_news2": coverage_news2,
        "coverage_plus_hr": coverage_plus_hr,
    }


def figure5_features(df: pd.DataFrame, feature_set: str = "coverage_news2") -> List[str]:
    sets = figure5_feature_sets()
    if feature_set not in sets:
        raise ValueError(f"Unknown feature_set={feature_set}. Choose one of {list(sets)}")
    return sets[feature_set]

def summarize_features(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    y = _binary_readmission(df["readmission"])
    classes = sorted([c for c in df["readmission"].dropna().unique() if c != "Unknown"])
    rows = []
    for f in features:
        if f not in df.columns:
            df[f] = np.nan
        valid = df[f].notna()
        row = {
            "feature": f,
            "coverage": valid.mean(),
            "n_non_missing": int(valid.sum()),
            "overall_mean": df.loc[valid, f].mean(),
            "overall_std": df.loc[valid, f].std(),
        }
        for cls in classes:
            vals = df.loc[df["readmission"] == cls, f].dropna()
            row[f"{cls}_mean"] = vals.mean() if len(vals) else np.nan
            row[f"{cls}_std"] = vals.std() if len(vals) else np.nan
            row[f"{cls}_median"] = vals.median() if len(vals) else np.nan
            row[f"{cls}_n"] = int(len(vals))
        corr_valid = valid & y.notna()
        if corr_valid.sum() >= 10 and y[corr_valid].nunique() == 2 and df.loc[corr_valid, f].nunique() > 1:
            try:
                r, p = pointbiserialr(y[corr_valid], df.loc[corr_valid, f])
            except Exception:
                r, p = np.nan, np.nan
        else:
            r, p = np.nan, np.nan
        row["point_biserial_r"] = r
        row["point_biserial_abs_r"] = abs(r) if not np.isnan(r) else np.nan
        row["point_biserial_p"] = p
        rows.append(row)
    return pd.DataFrame(rows)


def rank_candidates(df: pd.DataFrame, candidates: List[str], min_coverage: float = 0.10) -> pd.DataFrame:
    y = _binary_readmission(df["readmission"])
    classes = sorted([c for c in df["readmission"].dropna().unique() if c != "Unknown"])
    rows = []
    for f in candidates:
        if f not in df.columns:
            continue
        valid = y.notna() & df[f].notna()
        coverage = float(df[f].notna().mean()) if len(df) else 0.0
        if valid.sum() < 10 or y[valid].nunique() < 2 or df.loc[valid, f].nunique() <= 1:
            r, p, ks, ks_p = np.nan, np.nan, np.nan, np.nan
        else:
            try:
                r, p = pointbiserialr(y[valid], df.loc[valid, f])
            except Exception:
                r, p = np.nan, np.nan
            if len(classes) == 2:
                a = df.loc[df["readmission"] == classes[0], f].dropna()
                b = df.loc[df["readmission"] == classes[1], f].dropna()
                if len(a) and len(b) and pd.concat([a, b]).nunique() > 1:
                    ks, ks_p = ks_2samp(a, b)
                else:
                    ks, ks_p = np.nan, np.nan
            else:
                ks, ks_p = np.nan, np.nan
        rows.append({
            "feature": f,
            "coverage": coverage,
            "n": int(valid.sum()),
            "point_biserial_r": r,
            "abs_r": abs(r) if not np.isnan(r) else np.nan,
            "point_biserial_p": p,
            "ks_stat": ks,
            "ks_p": ks_p,
            "rank_score": (abs(r) if not np.isnan(r) else 0.0) + (0.5 * ks if not np.isnan(ks) else 0.0),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out[out["coverage"] >= min_coverage].copy()
    out = out.sort_values(["rank_score", "coverage"], ascending=[False, False])
    return out


def run_pointbiserial(df: pd.DataFrame, features: List[str], out_csv: Path) -> pd.DataFrame:
    y = _binary_readmission(df["readmission"])
    rows = []
    print("\n📊 Point-biserial correlations with readmission:")
    for f in features:
        valid = y.notna() & df[f].notna()
        if valid.sum() >= 10 and y[valid].nunique() == 2 and df.loc[valid, f].nunique() > 1:
            r, p = pointbiserialr(y[valid], df.loc[valid, f])
            print(f"  {f:45s} r={r: .3f}, p={p:.3g}, n={valid.sum()}")
            rows.append({"feature": f, "r": r, "p_value": p, "n": int(valid.sum())})
        else:
            print(f"  {f:45s} insufficient data, n={valid.sum()}")
            rows.append({"feature": f, "r": np.nan, "p_value": np.nan, "n": int(valid.sum())})
    out = pd.DataFrame(rows)
    out.to_csv(out_csv, index=False)
    return out


def run_ks(df: pd.DataFrame, features: List[str], out_csv: Path) -> pd.DataFrame:
    classes = sorted([c for c in df["readmission"].dropna().unique() if c != "Unknown"])
    rows = []
    if len(classes) != 2:
        print(f"❌ KS tests require exactly two classes, found {classes}")
        return pd.DataFrame()
    a_cls, b_cls = classes
    print(f"\n🔬 KS tests comparing {a_cls} vs {b_cls}:")
    for f in features:
        a = df.loc[df["readmission"] == a_cls, f].dropna()
        b = df.loc[df["readmission"] == b_cls, f].dropna()
        if len(a) > 0 and len(b) > 0 and pd.concat([a, b]).nunique() > 1:
            stat, p = ks_2samp(a, b)
            print(f"  {f:45s} KS={stat:.3f}, p={p:.3g}")
            rows.append({"feature": f, "ks_stat": stat, "p_value": p, f"n_{a_cls}": len(a), f"n_{b_cls}": len(b)})
        else:
            print(f"  {f:45s} insufficient data")
            rows.append({"feature": f, "ks_stat": np.nan, "p_value": np.nan, f"n_{a_cls}": len(a), f"n_{b_cls}": len(b)})
    out = pd.DataFrame(rows)
    out.to_csv(out_csv, index=False)
    return out


def score_summary_by_class(df: pd.DataFrame, out_csv: Path) -> pd.DataFrame:
    score_cols = [
        "abnormal_lab_fraction_last5",
        "abnormal_vital_fraction_last5",
        "encounter_with_any_abnormal_lab_fraction_last5",
        "encounter_with_any_abnormal_vital_fraction_last5",
        "latest_news2_vitals_only",
        "max_news2_vitals_only_last5",
        "mean_news2_vitals_only_last5",
        "news2_vitals_component_coverage_mean",
        "any_partial_news2_ge5_last5",
        "max_heart_rate_last5",
        "min_spo2_last5",
        "max_respiratory_rate_last5",
    ]
    rows = []
    classes = sorted([c for c in df["readmission"].dropna().unique() if c != "Unknown"])
    for col in score_cols:
        if col not in df.columns:
            continue
        for cls in classes:
            vals = df.loc[df["readmission"] == cls, col].dropna()
            rows.append({
                "feature": col,
                "readmission": cls,
                "n": int(len(vals)),
                "coverage": float(len(vals) / max(1, (df["readmission"] == cls).sum())),
                "mean": vals.mean() if len(vals) else np.nan,
                "std": vals.std() if len(vals) else np.nan,
                "median": vals.median() if len(vals) else np.nan,
                "q25": vals.quantile(0.25) if len(vals) else np.nan,
                "q75": vals.quantile(0.75) if len(vals) else np.nan,
            })
    out = pd.DataFrame(rows)
    out.to_csv(out_csv, index=False)
    return out


def _pretty_label(feature: str) -> str:
    mapping = {
        "Age": "Age",
        "encounter_count_last5": "Encounter count",
        "trajectory_span_days": "Trajectory span (days)",
        "lab_available_fraction_last5": "Lab availability fraction",
        "routine_lab_panel_coverage_last5": "Routine lab panel coverage",
        "vital_available_fraction_last5": "Vital availability fraction",
        "abnormal_lab_fraction_last5": "Abnormal lab fraction",
        "abnormal_vital_fraction_last5": "Abnormal vital fraction",
        "encounter_with_any_abnormal_lab_fraction_last5": "Encounters with abnormal labs",
        "encounter_with_any_abnormal_vital_fraction_last5": "Encounters with abnormal vitals",
        "latest_news2_vitals_only": "Latest partial NEWS2",
        "max_news2_vitals_only_last5": "Max partial NEWS2",
        "mean_news2_vitals_only_last5": "Mean partial NEWS2",
        "news2_vitals_component_coverage_mean": "NEWS2 component coverage",
        "any_partial_news2_ge5_last5": "Any partial NEWS2 ≥5",
        "max_heart_rate_last5": "Max heart rate",
        "mean_heart_rate_last5": "Mean heart rate",
        "max_respiratory_rate_last5": "Max respiratory rate",
        "min_spo2_last5": "Minimum SpO₂",
        "min_bp_systolic_last5": "Minimum systolic BP",
        "max_temperature_last5": "Maximum temperature",
        "max_crp_last5": "Max CRP",
        "max_leukocytes_last5": "Max leukocytes",
        "max_creatinine_last5": "Max creatinine",
        "min_egfr_last5": "Minimum eGFR",
        "max_urea_last5": "Max urea",
        "min_albumin_last5": "Minimum albumin",
        "min_hemoglobin_last5": "Minimum hemoglobin",
    }
    return mapping.get(feature, feature.replace("latest_available_", "Latest ").replace("_last5", "").replace("_", " "))


def _plot_panel(ax: plt.Axes, df: pd.DataFrame, feature: str, cats: List[str], palette: Dict[str, Any]) -> None:
    has_any = False
    for cat in cats:
        vals = df.loc[df["readmission"] == cat, feature].dropna()
        if len(vals) == 0:
            continue
        has_any = True
        if vals.nunique() <= 8 or len(vals) < 8:
            sns.histplot(vals, stat="density", common_norm=False, alpha=0.45, color=palette[cat], label=cat, ax=ax)
        else:
            try:
                sns.kdeplot(x=vals, fill=True, alpha=0.45, common_norm=False, color=palette[cat], label=cat, ax=ax)
            except Exception:
                sns.histplot(vals, stat="density", common_norm=False, alpha=0.45, color=palette[cat], label=cat, ax=ax)

    ax.set_title(_pretty_label(feature), fontsize=18)
    ax.set_xlabel("")
    ax.set_ylabel("Density")
    ax.tick_params(axis="x", labelsize=11)
    ax.tick_params(axis="y", labelsize=11)
    ax.xaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    if not has_any:
        ax.text(0.5, 0.5, "No non-missing\nvalues", ha="center", va="center", transform=ax.transAxes, fontsize=13)
        ax.set_xticks([])
        ax.set_yticks([])


def plot_distributions(df: pd.DataFrame, features: List[str], out_pdf: Path) -> None:
    df = df.copy()
    for f in features:
        if f not in df.columns:
            df[f] = np.nan
    cats = sorted([c for c in df["readmission"].dropna().unique() if c != "Unknown"])
    if not cats:
        cats = sorted(df["readmission"].dropna().unique())
    colors = sns.color_palette("Dark2", n_colors=max(len(cats), 2))[::-1]
    palette = dict(zip(cats, colors))

    fig, axes = plt.subplots(3, 3, figsize=(15.3, 12.3))
    axes = axes.ravel()
    for i, feature in enumerate(features):
        _plot_panel(axes[i], df, feature, cats, palette)
        if i == 0:
            axes[i].legend(title="Readmission", fontsize=12, title_fontsize=13)
        else:
            leg = axes[i].get_legend()
            if leg:
                leg.remove()
    fig.tight_layout()
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Saved fixed 3x3 clinical plot to {out_pdf}")


def plot_corr(df: pd.DataFrame, features: List[str], out_pdf: Path) -> None:
    use = [f for f in features if f in df.columns and df[f].notna().sum() > 1 and df[f].nunique(dropna=True) > 1]
    if len(use) < 2:
        print("⚠️ Not enough non-empty variable features for correlation heatmap.")
        return
    corr = df[use].corr()
    plt.figure(figsize=(11, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True, cbar_kws={"shrink": 0.8}, annot_kws={"size": 9})
    plt.xticks(rotation=45, ha="right", fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    plt.tight_layout()
    plt.savefig(out_pdf, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved clinical correlation heatmap to {out_pdf}")


def _safe_filename_part(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")


def run_one_figure_set(df: pd.DataFrame, features: List[str], label: str, outdir: Path) -> None:
    for f in features:
        if f not in df.columns:
            df[f] = np.nan

    safe = _safe_filename_part(label)
    prefix = outdir / f"figure5_clinical_utility_{safe}"

    print(f"\n✅ Fixed Figure 5 features [{label}]:")
    for i, f in enumerate(features, 1):
        print(f"  {i}. {f:45s} coverage={_coverage(df, f):6.2%}, non_missing={df[f].notna().sum()}")

    summarize_features(df, features).to_csv(prefix.with_name(prefix.name + "_feature_summary.csv"), index=False)
    plot_distributions(df, features, prefix.with_name(prefix.name + "_distributions.pdf"))
    plot_corr(df, features, prefix.with_name(prefix.name + "_correlation.pdf"))
    run_pointbiserial(df, features, prefix.with_name(prefix.name + "_pointbiserial.csv"))
    run_ks(df, features, prefix.with_name(prefix.name + "_ks.csv"))


def main(params: dict | None = None) -> pd.DataFrame:
    params = dict(PARAMS if params is None else params)

    data_dir = Path(params.get("data_dir", DATA_DIR))
    outdir = Path(params.get("outdir", "."))
    min_candidate_coverage = float(params.get("min_candidate_coverage", 0.10))
    plot_set = params.get("plot_set", RUN_MODE)

    outdir.mkdir(parents=True, exist_ok=True)
    df = load_all_patients(data_dir)
    print(f"📊 Loaded {len(df)} patients from {data_dir}")
    if df.empty:
        raise SystemExit("No JSON files loaded. Check PARAMS['data_dir'].")

    all_candidates = sorted(set(base_candidates()))
    ranking = rank_candidates(df, all_candidates, min_coverage=min_candidate_coverage)
    ranking_path = outdir / "figure5_clinical_utility_all_candidate_ranking_v5.csv"
    ranking.to_csv(ranking_path, index=False)

    raw_path = outdir / "figure5_clinical_utility_raw_features_v5.csv"
    df.to_csv(raw_path, index=False)
    score_summary_by_class(df, outdir / "figure5_clinical_utility_score_summary_by_class_v5.csv")

    print("\n🔎 Top clinical candidate features by combined abs(r)+0.5*KS score:")
    if not ranking.empty:
        show_cols = ["feature", "coverage", "abs_r", "ks_stat", "rank_score", "n"]
        print(ranking[show_cols].head(25).to_string(index=False))
    else:
        print("  No candidates passed the coverage/data filters.")

    sets = figure5_feature_sets()
    if plot_set == "both":
        selected = list(sets.items())
    else:
        if plot_set not in sets:
            raise ValueError(f"plot_set/RUN_MODE must be one of {list(sets)} or 'both', got: {plot_set!r}")
        selected = [(plot_set, sets[plot_set])]

    for label, features in selected:
        run_one_figure_set(df, features, label, outdir)

    print(f"\n✅ Saved raw feature table to {raw_path}")
    print(f"✅ Saved candidate ranking to {ranking_path}")
    print("✅ Done. Generated Figure-5 variants:")
    for label, _ in selected:
        safe = _safe_filename_part(label)
        print(f"  - {outdir / f'figure5_clinical_utility_{safe}_distributions.pdf'}")

    return df

if __name__ == "__main__":
    main()
