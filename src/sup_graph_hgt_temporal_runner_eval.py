from __future__ import annotations

import os
import sys
import re
import math
import random
import json
from datetime import datetime, timezone
from collections import Counter
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.configurations.configurator import Configurator

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
if project_root not in sys.path:
    sys.path.append(project_root)
print("Current sys.path:", sys.path)

try:
    import wandb
except Exception:
    wandb = None

from utils.data_loader import data_loader
from utils.graph_utils import Supervised_utils
from src.configurations.hetero_graph_config import hetero_graph_config

try:
    from nn_models.HGT_temporal_eval import HGT_Encounter_GRU_Classifier
except ImportError:
    from src.nn_models.HGT_temporal_eval import HGT_Encounter_GRU_Classifier

os.environ["TORCH"] = torch.__version__
print(torch.__version__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RUNNER_VERSION = "temporal_hgt_gru_obs_v1_real_split_eval"
print(f"RUNNER_VERSION={RUNNER_VERSION}")

ENCOUNTER_RE = re.compile(r"^Encounter:(.+)$")
OBS_VITAL_RE = re.compile(r"^ObservationVitals:(.+)$")
OBS_LABOR_RE = re.compile(r"^ObservationLabor:(.+)$")
SEMANTIC_NODE_TYPES = ("Encounter", "Condition", "Procedure")
OBS_PREFIXES = ("ObservationVitals:", "ObservationLabor:")
MISSING_VALUE = -1.0
N_VITAL = 6
N_LABOR = 10
OBS_VALUE_DIM = N_VITAL + N_LABOR
OBS_INPUT_DIM = OBS_VALUE_DIM * 2


def _param(params: Optional[Dict[str, Any]], key: str, default: Any) -> Any:
    if params is not None and key in params:
        return params[key]
    return default


def _node_key(node: Any) -> Optional[str]:
    if not isinstance(node, dict):
        return None
    key = node.get("key")
    if isinstance(key, str):
        return key
    attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
    label = attrs.get("label")
    return label if isinstance(label, str) else None


def _node_attrs(node: Any) -> Dict[str, Any]:
    if isinstance(node, dict) and isinstance(node.get("attributes"), dict):
        return node["attributes"]
    return {}


def _raw_nodes_by_type(raw: Mapping[str, Any]) -> Dict[str, list]:
    nodes = raw.get("nodes", {}) if isinstance(raw, dict) else {}
    if isinstance(nodes, dict):
        return {k: v for k, v in nodes.items() if isinstance(v, list)}
    if isinstance(nodes, list):
        out: Dict[str, list] = {}
        for node in nodes:
            key = _node_key(node)
            if isinstance(key, str) and ":" in key:
                node_type, _ = key.split(":", 1)
                out.setdefault(node_type, []).append(node)
        return out
    raise ValueError("Expected batch['raw']['nodes'] to be a dict or list.")


def _parse_timestamp(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        value = str(value).strip()
        if not value:
            return None
        value = value.replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(value)
        except ValueError:
            dt = None
            for fmt in ("%Y-%m-%d %H:%M:%S%z", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
                try:
                    dt = datetime.strptime(value[:25], fmt)
                    break
                except ValueError:
                    pass
            if dt is None:
                return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _vector_from_attrs(attrs: Mapping[str, Any], expected_len: int):
    vector = attrs.get("vector") if isinstance(attrs, Mapping) else None
    if not isinstance(vector, (list, tuple)):
        return [MISSING_VALUE] * expected_len
    out = []
    for value in list(vector)[:expected_len]:
        try:
            if value is None:
                out.append(MISSING_VALUE)
            else:
                out.append(float(value))
        except (TypeError, ValueError):
            out.append(MISSING_VALUE)
    if len(out) < expected_len:
        out.extend([MISSING_VALUE] * (expected_len - len(out)))
    return out


def _make_obs_input(vital_values, labor_values):
    values = list(vital_values)[:N_VITAL] + list(labor_values)[:N_LABOR]
    values = values[:OBS_VALUE_DIM]
    if len(values) < OBS_VALUE_DIM:
        values.extend([MISSING_VALUE] * (OBS_VALUE_DIM - len(values)))

    cleaned = []
    missing = []
    for value in values:
        is_missing = value is None
        if not is_missing:
            try:
                v = float(value)
                if math.isnan(v) or v == MISSING_VALUE:
                    is_missing = True
            except (TypeError, ValueError):
                is_missing = True
        if is_missing:
            cleaned.append(0.0)
            missing.append(1.0)
        else:
            cleaned.append(float(value))
            missing.append(0.0)
    return cleaned + missing


def _extract_encounter_id_from_observation_key(key: str) -> Optional[str]:
    for pattern in (OBS_VITAL_RE, OBS_LABOR_RE):
        match = pattern.match(key)
        if match:
            return match.group(1)
    return None


def _to_context_tensor(context_features, device=None, standardize: bool = True):
    if context_features is None:
        return None
    if torch.is_tensor(context_features):
        tensor = context_features.detach().clone().float()
    elif isinstance(context_features, pd.DataFrame):
        tensor = torch.tensor(context_features.values, dtype=torch.float32)
    else:
        tensor = torch.tensor(np.asarray(context_features), dtype=torch.float32)

    if tensor.numel() == 0:
        return None
    tensor = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
    if tensor.dim() == 1:
        tensor = tensor.view(1, -1)

    if standardize and tensor.size(0) > 1:
        mean = tensor.mean(dim=0, keepdim=True)
        std = tensor.std(dim=0, keepdim=True, unbiased=False).clamp(min=1e-6)
        tensor = (tensor - mean) / std

    if device is not None:
        tensor = tensor.to(device)
    return tensor


def _safe_get_context_features(batch, device=None, standardize=True):
    context = batch.get("context_features")
    if not isinstance(context, dict):
        return None
    return _to_context_tensor(context.get("context_features"), device=device, standardize=standardize)


def _labels_to_batch_size(labels) -> int:
    if labels is None:
        return 0
    if torch.is_tensor(labels):
        return int(labels.numel())
    return len(labels)


def _semantic_edge_index_dict(data, semantic_node_types=SEMANTIC_NODE_TYPES):
    semantic = set(semantic_node_types)
    out = {}
    for edge_type, edge_index in data.edge_index_dict.items():
        src_type, rel, dst_type = edge_type
        if src_type in semantic and dst_type in semantic:
            out[(src_type, rel, dst_type)] = edge_index
    return out


def _semantic_x_dict(data, node_in_channels: int, semantic_node_types=SEMANTIC_NODE_TYPES):
    out = {}
    x_dict = data.x_dict
    for node_type in semantic_node_types:
        if node_type in x_dict:
            out[node_type] = x_dict[node_type]
        else:
            out[node_type] = torch.zeros(0, node_in_channels, dtype=torch.float32)
    return out


def _build_attr_lookup(nodes_by_type):
    attr_by_key = {}
    for node_list in nodes_by_type.values():
        for node in node_list:
            key = _node_key(node)
            if isinstance(key, str):
                attr_by_key[key] = _node_attrs(node)
    return attr_by_key


def _patient_ref_to_graph_idx(batch):
    mapping = batch.get("adjacency_patient_mapping", {})
    out = {}
    if isinstance(mapping, dict):
        for graph_idx, patient_ref in mapping.items():
            try:
                graph_idx_int = int(graph_idx)
            except Exception:
                continue
            out[str(patient_ref)] = graph_idx_int
    return out


def _make_empty_node_to_token_dict(x_dict):
    return {node_type: torch.full((int(x.size(0)),), -1, dtype=torch.long) for node_type, x in x_dict.items()}


def build_temporal_hetero_batch(
    batch,
    max_encounters: int = 5,
    device=None,
    node_in_channels: int = 50,
    semantic_node_types=SEMANTIC_NODE_TYPES,
    log_delta_time: bool = True,
    standardize_context: bool = True,
):
    data = batch["data"]
    raw = batch["raw"]
    labels = batch["graph_labels"]
    batch_size = _labels_to_batch_size(labels)
    if batch_size <= 0:
        raise ValueError("Batch appears to contain zero graphs.")

    nodes_by_type = _raw_nodes_by_type(raw)
    attr_by_key = _build_attr_lookup(nodes_by_type)
    patient_to_graph = _patient_ref_to_graph_idx(batch)

    x_dict = _semantic_x_dict(data, node_in_channels=node_in_channels, semantic_node_types=semantic_node_types)
    edge_index_dict = _semantic_edge_index_dict(data, semantic_node_types=semantic_node_types)
    node_to_token_dict = _make_empty_node_to_token_dict(x_dict)

    encounters_by_graph = {g: [] for g in range(batch_size)}
    for local_idx, node in enumerate(nodes_by_type.get("Encounter", [])):
        key = _node_key(node)
        if not isinstance(key, str) or ENCOUNTER_RE.match(key) is None:
            continue
        attrs = _node_attrs(node)
        patient_ref = attrs.get("patient_reference")
        graph_idx = patient_to_graph.get(str(patient_ref))
        if graph_idx is None or graph_idx < 0 or graph_idx >= batch_size:
            continue
        start_raw = attrs.get("encounter_start") or attrs.get("start") or attrs.get("period_start")
        end_raw = attrs.get("encounter_end") or attrs.get("end") or attrs.get("period_end")
        encounters_by_graph.setdefault(graph_idx, []).append({
            "key": key,
            "encounter_id": key.split(":", 1)[1],
            "node_type": "Encounter",
            "local_idx": int(local_idx),
            "start_raw": start_raw,
            "end_raw": end_raw,
            "start_ts": _parse_timestamp(start_raw),
        })

    token_by_encounter_key: Dict[str, int] = {}
    sequence_mask = torch.zeros(batch_size, max_encounters, dtype=torch.bool)
    delta_time_sequence = torch.zeros(batch_size, max_encounters, 1, dtype=torch.float32)

    for graph_idx in range(batch_size):
        records = encounters_by_graph.get(graph_idx, [])
        records = sorted(
            records,
            key=lambda r: (
                r["start_ts"] is None,
                r["start_ts"] if r["start_ts"] is not None else datetime.min,
                r["key"],
            ),
        )
        if len(records) > max_encounters:
            records = records[-max_encounters:]

        previous_ts = None
        for pos, record in enumerate(records):
            token = graph_idx * max_encounters + pos
            token_by_encounter_key[record["key"]] = token
            sequence_mask[graph_idx, pos] = True
            local_idx = record["local_idx"]
            if "Encounter" in node_to_token_dict and local_idx < node_to_token_dict["Encounter"].numel():
                node_to_token_dict["Encounter"][local_idx] = token

            current_ts = record["start_ts"]
            if previous_ts is not None and current_ts is not None:
                delta_days = max((current_ts - previous_ts).total_seconds() / 86400.0, 0.0)
                if log_delta_time:
                    delta_days = math.log1p(delta_days)
                delta_time_sequence[graph_idx, pos, 0] = float(delta_days)
            previous_ts = current_ts

    vital_by_encounter_key = {}
    labor_by_encounter_key = {}
    for node_type in ("ObservationVitals", "ObservationLabor"):
        for node in nodes_by_type.get(node_type, []):
            key = _node_key(node)
            if not isinstance(key, str):
                continue
            enc_id = _extract_encounter_id_from_observation_key(key)
            if enc_id is None:
                continue
            enc_key = f"Encounter:{enc_id}"
            attrs = _node_attrs(node)
            if node_type == "ObservationVitals":
                vital_by_encounter_key[enc_key] = _vector_from_attrs(attrs, N_VITAL)
            else:
                labor_by_encounter_key[enc_key] = _vector_from_attrs(attrs, N_LABOR)

    obs_sequence = torch.zeros(batch_size, max_encounters, OBS_INPUT_DIM, dtype=torch.float32)
    for enc_key, token in token_by_encounter_key.items():
        graph_idx = token // max_encounters
        pos = token % max_encounters
        vital = vital_by_encounter_key.get(enc_key, [MISSING_VALUE] * N_VITAL)
        labor = labor_by_encounter_key.get(enc_key, [MISSING_VALUE] * N_LABOR)
        obs_sequence[graph_idx, pos, :] = torch.tensor(_make_obs_input(vital, labor), dtype=torch.float32)

    for edge_type, edge_index in edge_index_dict.items():
        src_type, _, dst_type = edge_type
        src_is_enc = src_type == "Encounter"
        dst_is_enc = dst_type == "Encounter"
        if src_is_enc == dst_is_enc:
            continue

        other_type = dst_type if src_is_enc else src_type
        if other_type not in {"Condition", "Procedure"}:
            continue
        if other_type not in node_to_token_dict or "Encounter" not in node_to_token_dict:
            continue

        edge_cpu = edge_index.detach().cpu()
        for src_idx, dst_idx in edge_cpu.t().tolist():
            src_idx = int(src_idx)
            dst_idx = int(dst_idx)
            enc_idx = src_idx if src_is_enc else dst_idx
            other_idx = dst_idx if src_is_enc else src_idx
            if enc_idx >= node_to_token_dict["Encounter"].numel():
                continue
            token = int(node_to_token_dict["Encounter"][enc_idx].item())
            if token < 0:
                continue
            if other_idx < node_to_token_dict[other_type].numel() and int(node_to_token_dict[other_type][other_idx].item()) < 0:
                node_to_token_dict[other_type][other_idx] = token

    context_features = _safe_get_context_features(batch, device=None, standardize=standardize_context)

    temporal = {
        "x_dict": x_dict,
        "edge_index_dict": edge_index_dict,
        "node_to_token_dict": node_to_token_dict,
        "obs_sequence": obs_sequence,
        "delta_time_sequence": delta_time_sequence,
        "sequence_mask": sequence_mask,
        "context_features": context_features,
        "labels": labels,
    }

    if device is not None:
        for key, value in list(temporal.items()):
            if torch.is_tensor(value):
                temporal[key] = value.to(device)
        temporal["x_dict"] = {k: v.to(device) for k, v in temporal["x_dict"].items()}
        temporal["edge_index_dict"] = {k: v.to(device) for k, v in temporal["edge_index_dict"].items()}
        temporal["node_to_token_dict"] = {k: v.to(device) for k, v in temporal["node_to_token_dict"].items()}
        if temporal["context_features"] is not None:
            temporal["context_features"] = temporal["context_features"].to(device)

    return temporal


def forward_temporal_batch(model, batch, max_encounters, device, node_in_channels=50, standardize_context=True):
    temporal = build_temporal_hetero_batch(
        batch=batch,
        max_encounters=max_encounters,
        device=device,
        node_in_channels=node_in_channels,
        standardize_context=standardize_context,
    )
    return model(
        x_dict=temporal["x_dict"],
        edge_index_dict=temporal["edge_index_dict"],
        node_to_token_dict=temporal["node_to_token_dict"],
        obs_sequence=temporal["obs_sequence"],
        delta_time_sequence=temporal["delta_time_sequence"],
        sequence_mask=temporal["sequence_mask"],
        context_features=temporal["context_features"],
    ), temporal["labels"]


def evaluate_temporal(model, batches, max_encounters, device, split_name="test", node_in_channels=50, standardize_context=True):
    model.eval()
    all_probs = []
    all_preds = []
    all_labels = []
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for _, batch in batches.items():
            out, labels = forward_temporal_batch(
                model,
                batch,
                max_encounters=max_encounters,
                device=device,
                node_in_channels=node_in_channels,
                standardize_context=standardize_context,
            )
            labels = labels.to(device).long()
            loss = F.nll_loss(out, labels)
            probs = out.exp()
            preds = probs.argmax(dim=1)

            total_loss += float(loss.detach().cpu())
            n_batches += 1
            if probs.size(1) > 1:
                all_probs.extend(probs[:, 1].detach().cpu().tolist())
            else:
                all_probs.extend(probs[:, 0].detach().cpu().tolist())
            all_preds.extend(preds.detach().cpu().tolist())
            all_labels.extend(labels.detach().cpu().tolist())

    metrics = {"loss": total_loss / max(n_batches, 1), "n": len(all_labels)}
    if all_labels:
        metrics["accuracy"] = sum(int(p == y) for p, y in zip(all_preds, all_labels)) / len(all_labels)
    else:
        metrics["accuracy"] = float("nan")

    try:
        from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix

        metrics["precision"] = precision_score(all_labels, all_preds, zero_division=0)
        metrics["recall"] = recall_score(all_labels, all_preds, zero_division=0)
        metrics["f1"] = f1_score(all_labels, all_preds, zero_division=0)
        metrics["confusion_matrix"] = confusion_matrix(all_labels, all_preds).tolist()
        if len(set(all_labels)) == 2:
            metrics["auc"] = roc_auc_score(all_labels, all_probs)
            metrics["ap"] = average_precision_score(all_labels, all_probs)
    except Exception as exc:
        metrics["metric_warning"] = str(exc)

    print(
        f"[{split_name}] loss={metrics['loss']:.4f}, acc={metrics['accuracy']:.4f}, "
        f"precision={metrics.get('precision', float('nan')):.4f}, recall={metrics.get('recall', float('nan')):.4f}, "
        f"f1={metrics.get('f1', float('nan')):.4f}, n={metrics['n']}, "
        f"auc={metrics.get('auc', float('nan')):.4f}, ap={metrics.get('ap', float('nan')):.4f}"
    )
    if "confusion_matrix" in metrics:
        print(f"[{split_name}] confusion_matrix={metrics['confusion_matrix']}")
    return metrics


def collect_temporal_predictions(
    model,
    batches,
    max_encounters,
    device,
    split_name="test",
    node_in_channels=50,
    standardize_context=True,
):
    model.eval()
    all_probs = []
    all_preds = []
    all_labels = []
    all_losses = []
    all_batch_keys = []

    with torch.no_grad():
        for batch_key, batch in batches.items():
            out, labels = forward_temporal_batch(
                model,
                batch,
                max_encounters=max_encounters,
                device=device,
                node_in_channels=node_in_channels,
                standardize_context=standardize_context,
            )
            labels = labels.to(device).long()
            loss = F.nll_loss(out, labels, reduction="none")
            probs = out.exp()
            preds = probs.argmax(dim=1)

            if probs.size(1) > 1:
                pos_probs = probs[:, 1]
            else:
                pos_probs = probs[:, 0]

            all_probs.extend(pos_probs.detach().cpu().tolist())
            all_preds.extend(preds.detach().cpu().tolist())
            all_labels.extend(labels.detach().cpu().tolist())
            all_losses.extend(loss.detach().cpu().tolist())
            all_batch_keys.extend([batch_key] * int(labels.numel()))

    y_true = np.asarray(all_labels, dtype=int)
    y_pred = np.asarray(all_preds, dtype=int)
    y_prob = np.asarray(all_probs, dtype=float)
    losses = np.asarray(all_losses, dtype=float)

    metrics = compute_classification_metrics(y_true, y_pred, y_prob)
    metrics["loss"] = float(np.nanmean(losses)) if len(losses) else float("nan")
    metrics["n"] = int(len(y_true))

    print(
        f"[{split_name}] loss={metrics['loss']:.4f}, acc={metrics['accuracy']:.4f}, "
        f"n={metrics['n']}, auc={metrics.get('auc', float('nan')):.4f}, "
        f"ap={metrics.get('ap', float('nan')):.4f}"
    )
    return {
        "metrics": metrics,
        "labels": y_true,
        "preds": y_pred,
        "probs": y_prob,
        "losses": losses,
        "batch_keys": all_batch_keys,
    }


def compute_classification_metrics(y_true, y_pred, y_prob=None):
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score,
        average_precision_score,
    )

    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) else float("nan"),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)) if len(y_true) else float("nan"),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)) if len(y_true) else float("nan"),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)) if len(y_true) else float("nan"),
    }
    if y_prob is not None and len(y_true) and len(set(y_true.tolist())) == 2:
        try:
            out["auc"] = float(roc_auc_score(y_true, y_prob))
        except Exception:
            out["auc"] = float("nan")
        try:
            out["ap"] = float(average_precision_score(y_true, y_prob))
        except Exception:
            out["ap"] = float("nan")
    else:
        out["auc"] = float("nan")
        out["ap"] = float("nan")
    return out


def bootstrap_metric_cis(y_true, y_pred, y_prob, n_bootstraps=5000, confidence_level=0.95, seed=42):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    observed = compute_classification_metrics(y_true, y_pred, y_prob)
    metric_names = ["accuracy", "precision", "recall", "f1", "auc", "ap"]
    values = {name: [] for name in metric_names}

    if n == 0 or n_bootstraps <= 0:
        return {
            name: {
                "observed": observed.get(name, float("nan")),
                "bootstrap_median": float("nan"),
                "ci_low": float("nan"),
                "ci_high": float("nan"),
                "n_boot_valid": 0,
            }
            for name in metric_names
        }

    rng = np.random.default_rng(seed)
    alpha_low = (1.0 - confidence_level) / 2.0 * 100.0
    alpha_high = (1.0 + confidence_level) / 2.0 * 100.0

    for _ in range(n_bootstraps):
        idx = rng.choice(n, size=n, replace=True)
        sample_metrics = compute_classification_metrics(y_true[idx], y_pred[idx], y_prob[idx])
        for name in metric_names:
            val = sample_metrics.get(name, float("nan"))
            if np.isfinite(val):
                values[name].append(float(val))

    ci = {}
    for name in metric_names:
        vals = np.asarray(values[name], dtype=float)
        if vals.size == 0:
            ci[name] = {
                "observed": observed.get(name, float("nan")),
                "bootstrap_median": float("nan"),
                "ci_low": float("nan"),
                "ci_high": float("nan"),
                "n_boot_valid": 0,
            }
        else:
            ci[name] = {
                "observed": observed.get(name, float("nan")),
                "bootstrap_median": float(np.nanmedian(vals)),
                "ci_low": float(np.nanpercentile(vals, alpha_low)),
                "ci_high": float(np.nanpercentile(vals, alpha_high)),
                "n_boot_valid": int(vals.size),
            }
    return ci


def print_metric_ci_table(ci_by_metric, title="Final test metrics with bootstrapped 95% CIs"):
    print(f"\n=== {title} ===")
    for name in ["accuracy", "precision", "recall", "f1", "auc", "ap"]:
        row = ci_by_metric.get(name, {})
        obs = row.get("observed", float("nan"))
        lo = row.get("ci_low", float("nan"))
        hi = row.get("ci_high", float("nan"))
        valid = row.get("n_boot_valid", 0)
        print(f"{name:>10}: {obs:.4f} (95% CI {lo:.4f} - {hi:.4f}; valid_boot={valid})")


def save_final_evaluation_outputs(eval_payload, ci_by_metric, output_dir, prefix="hgt_gru_obs_best_test"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    y_true = eval_payload["labels"]
    y_pred = eval_payload["preds"]
    y_prob = eval_payload["probs"]
    losses = eval_payload.get("losses", np.full(len(y_true), np.nan))
    batch_keys = eval_payload.get("batch_keys", [None] * len(y_true))

    pred_df = pd.DataFrame(
        {
            "batch_key": batch_keys,
            "label": y_true,
            "prediction": y_pred,
            "prob_readmission": y_prob,
            "correct": (y_true == y_pred).astype(int),
            "loss": losses,
        }
    )
    pred_path = output_dir / f"{prefix}_predictions.csv"
    pred_df.to_csv(pred_path, index=False)

    rows = []
    for metric, row in ci_by_metric.items():
        rows.append({"metric": metric, **row})
    ci_df = pd.DataFrame(rows)
    ci_path = output_dir / f"{prefix}_metrics_with_ci.csv"
    ci_df.to_csv(ci_path, index=False)

    json_path = output_dir / f"{prefix}_metrics_with_ci.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"metrics_with_ci": ci_by_metric}, f, indent=2)

    print(f"✅ Saved final predictions to {pred_path}")
    print(f"✅ Saved metric CIs to {ci_path}")
    print(f"✅ Saved metric CIs JSON to {json_path}")
    return {"predictions_csv": str(pred_path), "metrics_csv": str(ci_path), "metrics_json": str(json_path)}

def _batch_label_counter(batch):
    labels = batch.get("graph_labels")
    if labels is None:
        return Counter()
    if torch.is_tensor(labels):
        values = labels.detach().cpu().view(-1).tolist()
    else:
        values = list(labels)
    return Counter(int(x) for x in values)


def _label_counter_for_batches(batches):
    counts = Counter()
    for batch in batches.values():
        counts.update(_batch_label_counter(batch))
    return counts


def _num_graphs_in_batches(batches):
    return sum(sum(_batch_label_counter(batch).values()) for batch in batches.values())


def _make_subset(batches, keys):
    return {key: batches[key] for key in keys}


def split_batches_by_key(batches, data_split="trainvaltest", test_percentage=0.20, val_percentage=0.20, seed=42):
    keys = list(batches.keys())
    if len(keys) == 0:
        raise ValueError("Cannot split empty batches.")

    rng = random.Random(seed)
    keys = sorted(keys)
    rng.shuffle(keys)
    n = len(keys)

    if data_split == "smoke":
        return batches, None, batches

    if n == 1:
        raise ValueError(
            "Only one loader batch is available. For a real split, rerun with a smaller batch_size "
            "or add more data. Smoke mode is the only valid one-batch mode."
        )

    n_test = int(round(n * test_percentage))
    n_test = max(1, min(n_test, n - 1))
    test_keys = keys[:n_test]
    remaining = keys[n_test:]

    if data_split == "traintest":
        if len(remaining) == 0:
            raise ValueError("Train split would be empty; reduce test_percentage or add data.")
        return _make_subset(batches, remaining), None, _make_subset(batches, test_keys)

    if data_split == "trainvaltest":
        if len(remaining) < 2:
            raise ValueError(
                "Need at least three loader batches for trainvaltest. Use data_split='traintest' "
                "or rerun with smaller batch_size."
            )
        n_val = int(round(n * val_percentage))
        n_val = max(1, min(n_val, len(remaining) - 1))
        val_keys = remaining[:n_val]
        train_keys = remaining[n_val:]
        return _make_subset(batches, train_keys), _make_subset(batches, val_keys), _make_subset(batches, test_keys)

    raise ValueError(f"Unsupported custom split mode: {data_split}")


def print_split_summary(train_batches, val_batches, test_batches):
    train_keys = set(train_batches.keys())
    val_keys = set(val_batches.keys()) if val_batches is not None else set()
    test_keys = set(test_batches.keys())
    print("=== Split summary ===")
    print(f"train batch keys: {sorted(train_keys)}")
    if val_batches is not None:
        print(f"val batch keys:   {sorted(val_keys)}")
    print(f"test batch keys:  {sorted(test_keys)}")
    print(f"train/test overlap: {sorted(train_keys & test_keys)}")
    if val_batches is not None:
        print(f"train/val overlap:  {sorted(train_keys & val_keys)}")
        print(f"val/test overlap:   {sorted(val_keys & test_keys)}")
    print(f"train graphs: {_num_graphs_in_batches(train_batches)}, labels: {dict(_label_counter_for_batches(train_batches))}")
    if val_batches is not None:
        print(f"val graphs:   {_num_graphs_in_batches(val_batches)}, labels: {dict(_label_counter_for_batches(val_batches))}")
    print(f"test graphs:  {_num_graphs_in_batches(test_batches)}, labels: {dict(_label_counter_for_batches(test_batches))}")


def build_semantic_metadata(batches, semantic_node_types=SEMANTIC_NODE_TYPES):
    node_types = set(semantic_node_types)
    edge_types = set()
    semantic = set(semantic_node_types)
    for batch in batches.values():
        data = batch["data"]
        for edge_type in data.edge_index_dict.keys():
            src_type, rel, dst_type = edge_type
            if src_type in semantic and dst_type in semantic:
                edge_types.add((src_type, rel, dst_type))
    return list(node_types), sorted(edge_types)


def _infer_context_dimensions(batches, context_drop, standardize_context):
    if context_drop == "all":
        return 0
    for batch in batches.values():
        context = _safe_get_context_features(batch, device=None, standardize=standardize_context)
        if context is not None:
            return int(context.size(1))
    return 18 - len(context_drop) if isinstance(context_drop, list) else 0


def main(params: Optional[Dict[str, Any]] = None):
    params = params or {}

    configurator = Configurator()
    config_path = _param(params, "config_path", "configurations/sup_node_hgt_config.yaml")
    try:
        _ = configurator.get_config(config_path)
    except Exception as exc:
        print(f"WARNING: Could not load config_path={config_path}: {exc}")

    loader = data_loader()
    graph_config = hetero_graph_config()
    node_types = graph_config.node_types

    data_set_name = _param(params, "data_set_name", "temporal_primary_case_control")
    data_file_path = _param(params, "data_file_path", os.path.join(current_dir, "data", data_set_name))
    temp_dir = os.path.join(data_file_path, "hetero/tmp")
    os.makedirs(temp_dir, exist_ok=True)
    temp_file_path = os.path.join(temp_dir, _param(params, "temp_file_name", "batches_hgt_temporal_gru_obs.pkl"))

    context_drop = _param(params, "context_drop", ["readmission"])
    standardize_context = bool(_param(params, "standardize_context", True))

    num_epochs = int(_param(params, "num_epochs", 100))
    default_feature_size = int(_param(params, "default_feature_size", 50))
    hgt_hidden_channels = int(_param(params, "hgt_hidden_channels", 64))
    gru_hidden_channels = int(_param(params, "gru_hidden_channels", 128))
    obs_embedding_dim = int(_param(params, "obs_embedding_dim", 32))
    batch_size = int(_param(params, "batch_size", 100))
    lr = float(_param(params, "lr", 0.001))
    weight_decay = float(_param(params, "weight_decay", 0.0))
    num_layers = int(_param(params, "num_layers", 1))
    num_heads = int(_param(params, "num_heads", 2))
    max_encounters = int(_param(params, "max_encounters", 5))
    test_percentage = float(_param(params, "test_percentage", 0.20))
    val_percentage = float(_param(params, "val_percentage", 0.20))
    data_split = _param(params, "data_split", "trainvaltest")
    seed = int(_param(params, "seed", 42))
    n_bootstraps = int(_param(params, "n_bootstraps", 5000))
    ci_seed = int(_param(params, "ci_seed", 42))

    embedding_type = _param(params, "embedding_type", "bfarm")
    graph_label_key = _param(params, "graph_label_key", "readmission")
    classes = int(_param(params, "classes", 2))
    graph_label_key, icd_codes = graph_config.get_labels(graph_label_key)

    embedding_dict = _param(params, "embedding_path", {
        "Procedure": "embeddings/ops2023_embeddings_50.pkl",
        "Condition": "embeddings/icd_embeddings_50.pkl",
        "ATC": "embeddings/atc_embeddings_50.pkl",
    })

    use_wandb = bool(_param(params, "use_wandb", True))
    wandb_project = _param(params, "wandb_project", "sup_graph")
    wandb_run_name = _param(params, "wandb_run_name", "sup_graph_hgt_gru_obs_read")
    group_id = _param(params, "group_id", 7)
    group_name = _param(params, "group_name", f"{data_split}_hgt_gru_obs_{group_id}")

    print("\n=== Config ===")
    print(f"data_file_path={data_file_path}")
    print(f"num_epochs={num_epochs}, node_features={default_feature_size}, hgt_hidden={hgt_hidden_channels}, ")
    print(f"gru_hidden={gru_hidden_channels}, obs_emb={obs_embedding_dim}, lr={lr}, weight_decay={weight_decay}")
    print(f"batch_size={batch_size}, data_split={data_split}, test={test_percentage}, val={val_percentage}")
    print(f"num_layers={num_layers}, num_heads={num_heads}, max_encounters={max_encounters}")
    print(f"embedding_type={embedding_type}, graph_label_key={graph_label_key}, classes={classes}")
    print(f"context_drop={context_drop}, standardize_context={standardize_context}")

    if use_wandb and wandb is None:
        print("wandb requested but not importable; continuing without wandb.")
        use_wandb = False

    if use_wandb:
        wandb.init(
            project=wandb_project,
            name=f"{wandb_run_name}_label:{graph_label_key}",
            group=group_name,
            config={
                "runner_version": RUNNER_VERSION,
                "data_set_name": data_set_name,
                "graph_label_key": graph_label_key,
                "num_epochs": num_epochs,
                "default_feature_size": default_feature_size,
                "hgt_hidden_channels": hgt_hidden_channels,
                "gru_hidden_channels": gru_hidden_channels,
                "obs_embedding_dim": obs_embedding_dim,
                "lr": lr,
                "weight_decay": weight_decay,
                "batch_size": batch_size,
                "data_split": data_split,
                "test_percentage": test_percentage,
                "val_percentage": val_percentage,
                "num_layers": num_layers,
                "num_heads": num_heads,
                "max_encounters": max_encounters,
                "context_drop": context_drop,
                "standardize_context": standardize_context,
                "n_bootstraps": n_bootstraps,
                "ci_seed": ci_seed,
            },
        )

    batches = loader.load_hetero_batch_from_json(
        directory_path=data_file_path,
        batch_size=batch_size,
        label_codes=icd_codes,
        node_types=node_types,
        num_features=default_feature_size,
        temp_file_path=temp_file_path,
        refresh_graph=bool(_param(params, "refresh_graph", True)),
        embedding_path=embedding_dict,
        embedding_type=embedding_type,
        graph_label_key=graph_label_key,
        context_drop=context_drop,
    )

    if data_split in {"smoke", "traintest", "trainvaltest"}:
        train_batches, val_batches, test_batches = split_batches_by_key(
            batches=batches,
            data_split=data_split,
            test_percentage=test_percentage,
            val_percentage=val_percentage,
            seed=seed,
        )
    elif data_split == "kfold":
        k_folds = int(_param(params, "k_folds", 4))
        fold_idx = int(_param(params, "fold_idx", 0))
        test_batches, k_fold_splits = loader.k_fold_split_dict_batches(
            batches,
            test_percentage=test_percentage,
            k=k_folds,
            group_name=group_name,
            seed=seed,
        )
        fold = k_fold_splits[fold_idx]
        train_batches = fold[0]
        val_batches = fold[1]
    else:
        raise ValueError(f"Unknown data_split={data_split}")

    evaluation = bool(_param(params, "evaluation", False))
    if evaluation and val_batches is not None:
        print("WARNING: evaluation=True merges val into train. Not recommended for model selection.")
        merged = train_batches.copy()
        for key, value in val_batches.items():
            merged[key] = value
        train_batches = merged
        val_batches = None

    print_split_summary(train_batches, val_batches, test_batches)

    semantic_metadata = build_semantic_metadata(batches, semantic_node_types=SEMANTIC_NODE_TYPES)
    print("\n=== HGT semantic metadata ===")
    print(f"node_types={semantic_metadata[0]}")
    print(f"edge_types={semantic_metadata[1]}")
    if len(semantic_metadata[1]) == 0:
        print("WARNING: No semantic edge types found. HGT will encode isolated semantic nodes only.")

    context_dimensions = _infer_context_dimensions(batches, context_drop=context_drop, standardize_context=standardize_context)
    print(f"context_dimensions={context_dimensions}")

    model = HGT_Encounter_GRU_Classifier(
        metadata=semantic_metadata,
        node_types=SEMANTIC_NODE_TYPES,
        node_in_channels=default_feature_size,
        hgt_hidden_channels=hgt_hidden_channels,
        out_channels=classes,
        num_heads=num_heads,
        num_layers=num_layers,
        obs_input_dim=OBS_INPUT_DIM,
        obs_embedding_dim=obs_embedding_dim,
        gru_hidden_channels=gru_hidden_channels,
        context_dimensions=context_dimensions,
        max_encounters=max_encounters,
        time_dim=1,
        pooling=_param(params, "encounter_pooling", "mean"),
        dropout=float(_param(params, "dropout", 0.5)),
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    checkpoint_dir = _param(params, "checkpoint_dir", "checkpoints_hgt_gru_obs_real_split")
    os.makedirs(checkpoint_dir, exist_ok=True)
    best_model_path = os.path.join(checkpoint_dir, "best_model.pt")
    best_monitor_loss = float("inf")
    best_epoch = -1

    first_batch = next(iter(train_batches.values()))
    diag = build_temporal_hetero_batch(
        first_batch,
        max_encounters=max_encounters,
        device=None,
        node_in_channels=default_feature_size,
        standardize_context=standardize_context,
    )
    semantic_nodes = {k: int(v.size(0)) for k, v in diag["x_dict"].items()}
    semantic_edges = {str(k): int(v.size(1)) for k, v in diag["edge_index_dict"].items()}
    print("\nTemporal HGT smoke diagnostic:")
    print(f"semantic_nodes={semantic_nodes}")
    print(f"semantic_edges={semantic_edges}")
    print(f"obs_sequence={tuple(diag['obs_sequence'].shape)}")
    print(f"sequence_mask_real={int(diag['sequence_mask'].sum().item())}")
    print(f"context_shape={None if diag['context_features'] is None else tuple(diag['context_features'].shape)}")
    print(f"labels={first_batch['graph_labels'].detach().cpu().tolist() if torch.is_tensor(first_batch['graph_labels']) else first_batch['graph_labels']}")

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        n_train_batches = 0

        for batch_idx, batch in train_batches.items():
            optimizer.zero_grad()
            out, labels = forward_temporal_batch(
                model,
                batch,
                max_encounters=max_encounters,
                device=device,
                node_in_channels=default_feature_size,
                standardize_context=standardize_context,
            )
            labels = labels.to(device).long()
            loss = F.nll_loss(out, labels)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.detach().cpu())
            n_train_batches += 1
            print(f"Epoch: {epoch:03d}, Batch: {batch_idx}, Loss: {loss:.4f}")

        avg_train_loss = total_loss / max(n_train_batches, 1)
        print(f"Epoch: {epoch:03d}, avg_train_loss={avg_train_loss:.4f}")

        train_metrics = evaluate_temporal(
            model, train_batches, max_encounters, device, split_name="train",
            node_in_channels=default_feature_size, standardize_context=standardize_context,
        )
        val_metrics = None
        if val_batches is not None:
            val_metrics = evaluate_temporal(
                model, val_batches, max_encounters, device, split_name="val",
                node_in_channels=default_feature_size, standardize_context=standardize_context,
            )
        test_metrics = evaluate_temporal(
            model, test_batches, max_encounters, device, split_name="test",
            node_in_channels=default_feature_size, standardize_context=standardize_context,
        )

        monitor_metrics = val_metrics if val_metrics is not None else test_metrics
        monitor_name = "val" if val_metrics is not None else "test"
        monitor_loss = float(monitor_metrics.get("loss", float("inf")))
        if monitor_loss < best_monitor_loss:
            best_monitor_loss = monitor_loss
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "monitor_name": monitor_name,
                "monitor_loss": monitor_loss,
                "runner_version": RUNNER_VERSION,
                "semantic_metadata": semantic_metadata,
            }, best_model_path)
            print(f"New best model (epoch {epoch} | {monitor_name}_loss={monitor_loss:.4f}) saved to {best_model_path}")

        if use_wandb:
            log_payload = {
                "epoch": epoch,
                "train/loss_epoch": avg_train_loss,
                "train/accuracy": train_metrics.get("accuracy"),
                "train/auc": train_metrics.get("auc"),
                "train/ap": train_metrics.get("ap"),
                "train/f1": train_metrics.get("f1"),
                "test/loss": test_metrics.get("loss"),
                "test/accuracy": test_metrics.get("accuracy"),
                "test/auc": test_metrics.get("auc"),
                "test/ap": test_metrics.get("ap"),
                "test/f1": test_metrics.get("f1"),
            }
            if val_metrics is not None:
                log_payload.update({
                    "val/loss": val_metrics.get("loss"),
                    "val/accuracy": val_metrics.get("accuracy"),
                    "val/auc": val_metrics.get("auc"),
                    "val/ap": val_metrics.get("ap"),
                    "val/f1": val_metrics.get("f1"),
                })
            wandb.log(log_payload)

    print("done")
    try:
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(
            f"Loaded best model from {best_model_path} "
            f"(epoch={checkpoint.get('epoch')}, "
            f"{checkpoint.get('monitor_name')}_loss={checkpoint.get('monitor_loss'):.4f})"
        )
        final_eval = collect_temporal_predictions(
            model,
            test_batches,
            max_encounters=max_encounters,
            device=device,
            split_name="best_test",
            node_in_channels=default_feature_size,
            standardize_context=standardize_context,
        )
        final_test_metrics = final_eval["metrics"]
        print("Final best-test metrics:", final_test_metrics)

        ci_by_metric = bootstrap_metric_cis(
            final_eval["labels"],
            final_eval["preds"],
            final_eval["probs"],
            n_bootstraps=n_bootstraps,
            confidence_level=0.95,
            seed=ci_seed,
        )
        print_metric_ci_table(ci_by_metric, title="Best-test metrics with bootstrapped 95% CIs")
        eval_output_dir = _param(params, "eval_output_dir", checkpoint_dir)
        saved_eval_paths = save_final_evaluation_outputs(
            final_eval,
            ci_by_metric,
            output_dir=eval_output_dir,
            prefix="hgt_gru_obs_best_test",
        )

        if use_wandb:
            wandb_payload = {}
            for metric_name, ci_row in ci_by_metric.items():
                wandb_payload[f"best_test/{metric_name}"] = ci_row.get("observed")
                wandb_payload[f"best_test/{metric_name}_ci_low"] = ci_row.get("ci_low")
                wandb_payload[f"best_test/{metric_name}_ci_high"] = ci_row.get("ci_high")
            wandb_payload["best_test/n"] = final_test_metrics.get("n")
            wandb.log(wandb_payload)
            for _, path in saved_eval_paths.items():
                try:
                    wandb.save(path)
                except Exception:
                    pass
    except Exception as exc:
        print(f"Could not load/evaluate best checkpoint: {exc}")

    if use_wandb:
        wandb.finish()

    return model


if __name__ == "__main__":
    main({
        "data_set_name": "temporal_primary_case_control",
        "graph_label_key": "readmission",
        "data_split": "trainvaltest",
        "batch_size": 100,
        "num_epochs": 100,
        "hgt_hidden_channels": 64,
        "gru_hidden_channels": 128,
        "obs_embedding_dim": 32,
        "num_heads": 2,
        "num_layers": 1,
        "lr": 0.001,
        "refresh_graph": True,
        "use_wandb": True,
        "group_name": "temporal_hgt_gru_obs",
    })
