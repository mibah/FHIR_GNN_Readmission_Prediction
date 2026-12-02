import os
import sys
import re
import math
import random
import json
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict, Counter

from src.configurations.configurator import Configurator
from src.utils.model_checkpoint_manager import ModelCheckpointManager

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(project_root)
print("Current sys.path:", sys.path)

import wandb
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from torch_geometric.utils import subgraph

from utils.data_loader import data_loader
from utils.graph_utils import Supervised_utils
from src.utils.batch_result_set import batch_result_set
from src.configurations.hetero_graph_config import hetero_graph_config

try:
    from nn_models.GCN_temporal_eval import GCN_Encounter_GRU_Classifier
except ImportError:
    from src.nn_models.GCN_temporal_eval import GCN_Encounter_GRU_Classifier

os.environ["TORCH"] = torch.__version__
print(torch.__version__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RUNNER_VERSION = "temporal_gcn_gru_obs_v1_real_split_eval"
print(f"RUNNER_VERSION={RUNNER_VERSION}")

ENCOUNTER_RE = re.compile(r"^Encounter:(\d+)$")
OBS_VITAL_RE = re.compile(r"^ObservationVitals:(\d+)$")
OBS_LABOR_RE = re.compile(r"^ObservationLabor:(\d+)$")
OBS_PREFIXES = ("ObservationVitals:", "ObservationLabor:")
SEMANTIC_PREFIXES = ("Encounter:", "Condition:", "Procedure:")
MISSING_VALUE = -1.0
N_VITAL = 6
N_LABOR = 10
OBS_VALUE_DIM = N_VITAL + N_LABOR
OBS_INPUT_DIM = OBS_VALUE_DIM * 2


def _node_key(node):
    if not isinstance(node, dict):
        return None
    key = node.get("key")
    if isinstance(key, str):
        return key
    attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
    label = attrs.get("label")
    return label if isinstance(label, str) else None


def _node_attrs(node):
    if isinstance(node, dict) and isinstance(node.get("attributes"), dict):
        return node["attributes"]
    return {}


def _flatten_raw_nodes(raw):
    nodes = raw.get("nodes", []) if isinstance(raw, dict) else []
    if isinstance(nodes, dict):
        flat = []
        for _, node_list in nodes.items():
            if isinstance(node_list, list):
                flat.extend(node_list)
        return flat
    if isinstance(nodes, list):
        return nodes
    raise ValueError("Expected batch['raw']['nodes'] to be a dict or list.")


def _build_attr_lookup(raw):
    attr_by_key = {}
    plain_id_to_keys = defaultdict(list)
    for node in _flatten_raw_nodes(raw):
        key = _node_key(node)
        if not isinstance(key, str):
            continue
        attr_by_key[key] = _node_attrs(node)
        if ":" in key:
            _, plain_id = key.split(":", 1)
            plain_id_to_keys[plain_id].append(key)
    return attr_by_key, plain_id_to_keys


def _lookup_mapping_value(mapping, idx):
    if not isinstance(mapping, dict):
        return None
    if idx in mapping:
        return mapping[idx]
    str_idx = str(idx)
    if str_idx in mapping:
        return mapping[str_idx]
    return None


def _get_node_keys_in_x_order(batch, n_nodes):
    raw = batch.get("raw", {})
    attr_by_key, plain_id_to_keys = _build_attr_lookup(raw)
    batch_key_mapping = batch.get("batch_key_mapping", {})
    batch_node_mapping = batch.get("batch_node_mapping", {})

    node_keys = []
    missing = []
    for idx in range(n_nodes):
        key = _lookup_mapping_value(batch_key_mapping, idx)

        if not isinstance(key, str):
            plain_id = _lookup_mapping_value(batch_node_mapping, idx)
            if isinstance(plain_id, str):
                candidate = f"Patient:{plain_id}"
                if candidate in attr_by_key:
                    key = candidate
                else:
                    keys = plain_id_to_keys.get(plain_id, [])
                    if len(keys) == 1:
                        key = keys[0]

        if not isinstance(key, str):
            key = f"__unknown__:{idx}"
            missing.append(idx)
        node_keys.append(key)

    if len(missing) > 0:
        print(
            f"WARNING: Could not recover node keys for {len(missing)}/{n_nodes} data.x rows. "
            "Those rows will be ignored unless they are required semantic nodes."
        )

    return node_keys, attr_by_key


def _is_encounter_key(key):
    return isinstance(key, str) and ENCOUNTER_RE.match(key) is not None


def _is_observation_key(key):
    return isinstance(key, str) and key.startswith(OBS_PREFIXES)


def _is_condition_or_procedure_key(key):
    return isinstance(key, str) and (key.startswith("Condition:") or key.startswith("Procedure:"))


def _is_semantic_key(key):
    return isinstance(key, str) and key.startswith(SEMANTIC_PREFIXES) and not _is_observation_key(key)


def _extract_encounter_id_from_observation_key(key):
    if not isinstance(key, str):
        return None
    for pattern in (OBS_VITAL_RE, OBS_LABOR_RE):
        match = pattern.match(key)
        if match:
            return match.group(1)
    return None


def _parse_timestamp(value):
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
            for fmt in ("%Y-%m-%d %H:%M:%S%z", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
                try:
                    dt = datetime.strptime(value[:25], fmt)
                    break
                except ValueError:
                    dt = None
            if dt is None:
                return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _vector_from_attrs(attrs, expected_len):
    vector = attrs.get("vector") if isinstance(attrs, dict) else None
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


def _safe_get_context_features(batch):
    context = batch.get("context_features", None)
    if not isinstance(context, dict):
        return None
    return context.get("context_features", None)


def _get_batch_size(batch, readout_labels):
    labels = batch.get("graph_labels", None)
    if labels is not None:
        try:
            return int(labels.size(0))
        except AttributeError:
            return len(labels)
    if readout_labels.numel() == 0:
        return 0
    return int(readout_labels.max().item()) + 1


def build_temporal_batch(batch, graph_utils, max_encounters=5, device=None, log_delta_time=True):
    data = batch["data"]
    raw = batch["raw"]

    readout_labels = torch.as_tensor(graph_utils.get_readout_mapping(batch), dtype=torch.long)
    n_nodes = int(data.x.size(0))
    if readout_labels.numel() != n_nodes:
        raise ValueError(
            "Cannot build temporal batch because get_readout_mapping length does not match data.x rows: "
            f"len(readout)={readout_labels.numel()} vs data.x.size(0)={n_nodes}."
        )

    batch_size = _get_batch_size(batch, readout_labels)
    if batch_size <= 0:
        raise ValueError("Batch appears to contain zero graphs.")

    node_keys, attr_by_key = _get_node_keys_in_x_order(batch, n_nodes)
    node_graph = readout_labels.tolist()

    encounters_by_graph = {g: [] for g in range(batch_size)}
    for idx, key in enumerate(node_keys):
        if not _is_encounter_key(key):
            continue
        graph_idx = int(node_graph[idx])
        attrs = attr_by_key.get(key, {})
        start_raw = attrs.get("encounter_start") or attrs.get("start") or attrs.get("period_start")
        end_raw = attrs.get("encounter_end") or attrs.get("end") or attrs.get("period_end")
        encounters_by_graph.setdefault(graph_idx, []).append(
            {
                "key": key,
                "encounter_id": key.split(":", 1)[1],
                "node_idx": idx,
                "start_raw": start_raw,
                "end_raw": end_raw,
                "start_ts": _parse_timestamp(start_raw),
            }
        )

    token_by_encounter_key = {}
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
            current_ts = record["start_ts"]
            if previous_ts is not None and current_ts is not None:
                delta_days = max((current_ts - previous_ts).total_seconds() / 86400.0, 0.0)
                if log_delta_time:
                    delta_days = math.log1p(delta_days)
                delta_time_sequence[graph_idx, pos, 0] = float(delta_days)
            previous_ts = current_ts

    vital_by_encounter_key = {}
    labor_by_encounter_key = {}
    for key, attrs in attr_by_key.items():
        if not isinstance(key, str):
            continue
        if key.startswith("ObservationVitals:"):
            enc_id = _extract_encounter_id_from_observation_key(key)
            if enc_id is not None:
                vital_by_encounter_key[f"Encounter:{enc_id}"] = _vector_from_attrs(attrs, N_VITAL)
        elif key.startswith("ObservationLabor:"):
            enc_id = _extract_encounter_id_from_observation_key(key)
            if enc_id is not None:
                labor_by_encounter_key[f"Encounter:{enc_id}"] = _vector_from_attrs(attrs, N_LABOR)

    obs_sequence = torch.zeros(batch_size, max_encounters, OBS_INPUT_DIM, dtype=torch.float32)
    for enc_key, token in token_by_encounter_key.items():
        graph_idx = token // max_encounters
        pos = token % max_encounters
        vital = vital_by_encounter_key.get(enc_key, [MISSING_VALUE] * N_VITAL)
        labor = labor_by_encounter_key.get(enc_key, [MISSING_VALUE] * N_LABOR)
        obs_sequence[graph_idx, pos, :] = torch.tensor(_make_obs_input(vital, labor), dtype=torch.float32)

    node_to_token = torch.full((n_nodes,), -1, dtype=torch.long)
    for idx, key in enumerate(node_keys):
        if _is_encounter_key(key) and key in token_by_encounter_key:
            node_to_token[idx] = token_by_encounter_key[key]

    edge_index_cpu = data.edge_index.detach().cpu()
    for src_idx, tgt_idx in edge_index_cpu.t().tolist():
        src_key = node_keys[int(src_idx)]
        tgt_key = node_keys[int(tgt_idx)]

        src_is_enc = _is_encounter_key(src_key)
        tgt_is_enc = _is_encounter_key(tgt_key)
        if src_is_enc == tgt_is_enc:
            continue

        enc_key = src_key if src_is_enc else tgt_key
        other_idx = int(tgt_idx) if src_is_enc else int(src_idx)
        other_key = node_keys[other_idx]
        if not _is_condition_or_procedure_key(other_key):
            continue

        token = token_by_encounter_key.get(enc_key)
        if token is not None and node_to_token[other_idx] < 0:
            node_to_token[other_idx] = token

    semantic_mask = torch.tensor(
        [bool(_is_semantic_key(key)) and int(node_to_token[idx]) >= 0 for idx, key in enumerate(node_keys)],
        dtype=torch.bool,
    )

    if semantic_mask.sum().item() > 0:
        semantic_edge_index, _ = subgraph(
            semantic_mask,
            data.edge_index,
            relabel_nodes=True,
            num_nodes=n_nodes,
        )
        semantic_x = data.x[semantic_mask]
        semantic_node_to_token = node_to_token[semantic_mask]
    else:
        semantic_edge_index = torch.empty((2, 0), dtype=torch.long)
        semantic_x = data.x.new_zeros((0, data.x.size(1)))
        semantic_node_to_token = torch.empty((0,), dtype=torch.long)

    context_features = _safe_get_context_features(batch)
    labels = batch["graph_labels"]

    temporal = {
        "semantic_x": semantic_x,
        "semantic_edge_index": semantic_edge_index,
        "semantic_node_to_token": semantic_node_to_token,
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
        if temporal["context_features"] is not None and torch.is_tensor(temporal["context_features"]):
            temporal["context_features"] = temporal["context_features"].to(device)

    return temporal


def forward_temporal_batch(model, batch, graph_utils, max_encounters, device):
    temporal = build_temporal_batch(
        batch=batch,
        graph_utils=graph_utils,
        max_encounters=max_encounters,
        device=device,
    )
    return model(
        semantic_x=temporal["semantic_x"],
        semantic_edge_index=temporal["semantic_edge_index"],
        semantic_node_to_token=temporal["semantic_node_to_token"],
        obs_sequence=temporal["obs_sequence"],
        delta_time_sequence=temporal["delta_time_sequence"],
        sequence_mask=temporal["sequence_mask"],
        context_features=temporal["context_features"],
    ), temporal["labels"]


def evaluate_temporal(model, batches, graph_utils, max_encounters, device, split_name="test"):
    model.eval()
    all_probs = []
    all_preds = []
    all_labels = []
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for _, batch in batches.items():
            out, labels = forward_temporal_batch(model, batch, graph_utils, max_encounters, device)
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
        correct = sum(int(p == y) for p, y in zip(all_preds, all_labels))
        metrics["accuracy"] = correct / len(all_labels)
    else:
        metrics["accuracy"] = float("nan")

    try:
        from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score

        metrics["precision"] = precision_score(all_labels, all_preds, zero_division=0)
        metrics["recall"] = recall_score(all_labels, all_preds, zero_division=0)
        metrics["f1"] = f1_score(all_labels, all_preds, zero_division=0)
        if len(set(all_labels)) == 2:
            metrics["auc"] = roc_auc_score(all_labels, all_probs)
            metrics["ap"] = average_precision_score(all_labels, all_probs)
    except Exception as exc:
        metrics["metric_warning"] = str(exc)

    print(
        f"[{split_name}] loss={metrics['loss']:.4f}, acc={metrics['accuracy']:.4f}, "
        f"n={metrics['n']}, auc={metrics.get('auc', float('nan')):.4f}, "
        f"ap={metrics.get('ap', float('nan')):.4f}"
    )
    return metrics


def collect_temporal_predictions(model, batches, graph_utils, max_encounters, device, split_name="test"):
    model.eval()
    all_probs = []
    all_preds = []
    all_labels = []
    all_losses = []
    all_batch_keys = []

    with torch.no_grad():
        for batch_key, batch in batches.items():
            out, labels = forward_temporal_batch(model, batch, graph_utils, max_encounters, device)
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


def save_final_evaluation_outputs(eval_payload, ci_by_metric, output_dir, prefix="gcn_gru_obs_best_test"):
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


def split_batches_by_key(
    batches,
    data_split="trainvaltest",
    test_percentage=0.20,
    val_percentage=0.20,
    seed=42,
):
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
    print(f"train graphs: { _num_graphs_in_batches(train_batches) }, labels: {dict(_label_counter_for_batches(train_batches))}")
    if val_batches is not None:
        print(f"val graphs:   { _num_graphs_in_batches(val_batches) }, labels: {dict(_label_counter_for_batches(val_batches))}")
    print(f"test graphs:  { _num_graphs_in_batches(test_batches) }, labels: {dict(_label_counter_for_batches(test_batches))}")


def main(params=None):
    params = params or {}

    configurator = Configurator()
    loader = data_loader()
    graph_utils = Supervised_utils()
    graph_config = hetero_graph_config()

    data_set_name = params.get("data_set_name", "temporal_primary_case_control")

    requested_config_path = params.get("config_path")
    candidate_config_paths = []
    if requested_config_path:
        candidate_config_paths.append(requested_config_path)
    candidate_config_paths.extend([
        os.path.join(current_dir, "configurations", "sup_node_gcn_config_eval.yaml"),
        os.path.join(current_dir, "configurations", "sup_node_gcn_config.yaml"),
        os.path.join(current_dir, "configurations", "sup_graph_gcn_config.yaml"),
    ])

    loaded_config = None
    for candidate_config_path in candidate_config_paths:
        if candidate_config_path and os.path.exists(candidate_config_path):
            try:
                loaded_config = configurator.get_config(candidate_config_path)
                print(f"Loaded config: {candidate_config_path}")
                break
            except Exception as exc:
                print(f"WARNING: could not parse config {candidate_config_path}: {exc}")
    if loaded_config is None:
        print("WARNING: no GCN config YAML found; continuing with temporal runner defaults.")

    data_file_path = os.path.join(current_dir, "data", data_set_name)
    temp_dir = os.path.join(data_file_path, "homo/tmp")
    os.makedirs(temp_dir, exist_ok=True)
    temp_file_path = os.path.join(temp_dir, params.get("temp_file_name", "batches_gcn_temporal_gru_obs.pkl"))

    context_drop = params.get("context_drop", ["readmission"])
    if context_drop == "all":
        context_dimensions = 0
    else:
        context_dimensions = 18 - len(context_drop)

    num_epochs = int(params.get("num_epochs", 100))
    default_feature_size = int(params.get("default_feature_size", 50))
    gcn_hidden_channels = int(params.get("gcn_hidden_channels", 64))
    gru_hidden_channels = int(params.get("gru_hidden_channels", 128))
    obs_embedding_dim = int(params.get("obs_embedding_dim", 32))
    batch_size = int(params.get("batch_size", 100))
    lr = float(params.get("lr", 0.001))
    num_layers = int(params.get("num_layers", 3))
    max_encounters = int(params.get("max_encounters", 5))
    test_percentage = float(params.get("test_percentage", 0.20))
    data_split = params.get("data_split", "trainvaltest")
    k_folds = int(params.get("k_folds", 2))
    fold_idx = int(params.get("fold_idx", 0))
    evaluation = bool(params.get("evaluation", False))
    n_bootstraps = int(params.get("n_bootstraps", 5000))
    ci_seed = int(params.get("ci_seed", 42))

    embedding_type = params.get("embedding_type", "bfarm")
    graph_label_key = params.get("graph_label_key", "readmission")
    classes = int(params.get("classes", 2))
    graph_label_key, icd_codes = graph_config.get_labels(graph_label_key)

    embedding_dict = params.get(
        "embedding_path",
        {
            "Procedure": "embeddings/ops2023_embeddings_50.pkl",
            "Condition": "embeddings/icd_embeddings_50.pkl",
            "ATC": "embeddings/atc_embeddings_50.pkl",
        },
    )

    use_wandb = bool(params.get("use_wandb", True))
    wandb_project = params.get("wandb_project", "sup_graph")
    wandb_run_name = params.get("wandb_run_name", "sup_graph_gcn_gru_obs_read")
    group_id = params.get("group_id", 8)
    group_name = params.get("group_name", f"{data_split}_gcn_gru_obs_{group_id}")

    print(
        f"num_epochs={num_epochs}, node_features={default_feature_size}, gcn_hidden={gcn_hidden_channels}, "
        f"gru_hidden={gru_hidden_channels}, obs_emb={obs_embedding_dim}, lr={lr}, "
        f"context_dimensions={context_dimensions}, batch_size={batch_size}, data_split={data_split}, "
        f"k_folds={k_folds}, fold_idx={fold_idx}, max_encounters={max_encounters}, "
        f"data_set_name={data_set_name}, graph_label_key={graph_label_key}, group={group_name}"
    )
    if data_split == "smoke":
        print("SMOKE MODE: using all batches for train and test. Use data_split='trainvaltest' or 'traintest' for real evaluation.")

    if use_wandb:
        wandb.init(
            project=wandb_project,
            name=f"{wandb_run_name}_fold:{fold_idx}_label:{graph_label_key}",
            group=group_name,
            config={
                "num_epochs": num_epochs,
                "default_feature_size": default_feature_size,
                "gcn_hidden_channels": gcn_hidden_channels,
                "gru_hidden_channels": gru_hidden_channels,
                "obs_embedding_dim": obs_embedding_dim,
                "lr": lr,
                "context_dimensions": context_dimensions,
                "batch_size": batch_size,
                "data_split": data_split,
                "k_folds": k_folds,
                "fold_idx": fold_idx,
                "max_encounters": max_encounters,
                "data_set_name": data_set_name,
                "graph_label_key": graph_label_key,
                "runner_version": RUNNER_VERSION,
                "val_percentage": float(params.get("val_percentage", 0.20)),
                "n_bootstraps": n_bootstraps,
                "ci_seed": ci_seed,
            },
        )

    batches = loader.load_homo_batch_from_json(
        directory_path=data_file_path,
        batch_size=batch_size,
        label_codes=icd_codes,
        num_features=default_feature_size,
        temp_file_path=temp_file_path,
        refresh_graph=bool(params.get("refresh_graph", True)),
        with_features=True,
        super_node=bool(params.get("super_node", True)),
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
            val_percentage=float(params.get("val_percentage", 0.20)),
            seed=int(params.get("seed", 42)),
        )
    elif data_split == "kfold":
        test_batches, k_fold_splits = loader.k_fold_split_dict_batches(
            batches,
            test_percentage=test_percentage,
            k=k_folds,
            group_name=group_name,
            seed=int(params.get("seed", 42)),
        )
        fold = k_fold_splits[fold_idx]
        train_batches = fold[0]
        val_batches = fold[1]
    else:
        raise ValueError(f"Unknown data_split={data_split}")

    if evaluation and val_batches is not None:
        print("WARNING: evaluation=True merges val into train. This is not recommended for model selection.")
        merged = train_batches.copy()
        for key, value in val_batches.items():
            merged[key] = value
        train_batches = merged
        val_batches = None

    print_split_summary(train_batches, val_batches, test_batches)

    model = GCN_Encounter_GRU_Classifier(
        node_in_channels=default_feature_size,
        gcn_hidden_channels=gcn_hidden_channels,
        out_channels=classes,
        num_layers=num_layers,
        obs_input_dim=OBS_INPUT_DIM,
        obs_embedding_dim=obs_embedding_dim,
        gru_hidden_channels=gru_hidden_channels,
        context_dimensions=context_dimensions,
        max_encounters=max_encounters,
        time_dim=1,
        pooling=params.get("encounter_pooling", "mean"),
        dropout=float(params.get("dropout", 0.5)),
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    checkpoint_dir = params.get("checkpoint_dir", "checkpoints_gcn_gru_obs_real_split")
    os.makedirs(checkpoint_dir, exist_ok=True)
    best_model_path = os.path.join(checkpoint_dir, "best_model.pt")
    best_monitor_loss = float("inf")
    best_epoch = -1

    batch_container = batch_result_set()
    _ = batch_container

    first_batch = next(iter(train_batches.values()))
    diag = build_temporal_batch(first_batch, graph_utils, max_encounters=max_encounters, device=None)
    print(
        "Temporal GCN smoke diagnostic: "
        f"semantic_nodes={diag['semantic_x'].size(0)}, "
        f"semantic_edges={diag['semantic_edge_index'].size(1)}, "
        f"obs_sequence={tuple(diag['obs_sequence'].shape)}, "
        f"sequence_mask_real={int(diag['sequence_mask'].sum().item())}, "
        f"labels={first_batch['graph_labels'].detach().cpu().tolist() if torch.is_tensor(first_batch['graph_labels']) else first_batch['graph_labels']}"
    )

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        n_train_batches = 0

        for batch_idx, batch in train_batches.items():
            optimizer.zero_grad()
            out, labels = forward_temporal_batch(model, batch, graph_utils, max_encounters, device)
            labels = labels.to(device).long()
            loss = F.nll_loss(out, labels)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.detach().cpu())
            n_train_batches += 1
            print(f"Epoch: {epoch:03d}, Batch: {batch_idx}, Loss: {loss:.4f}")

        avg_train_loss = total_loss / max(n_train_batches, 1)
        print(f"Epoch: {epoch:03d}, avg_train_loss={avg_train_loss:.4f}")

        train_metrics = evaluate_temporal(model, train_batches, graph_utils, max_encounters, device, split_name="train")
        val_metrics = None
        if val_batches is not None:
            val_metrics = evaluate_temporal(model, val_batches, graph_utils, max_encounters, device, split_name="val")
        test_metrics = evaluate_temporal(model, test_batches, graph_utils, max_encounters, device, split_name="test")

        monitor_metrics = val_metrics if val_metrics is not None else test_metrics
        monitor_name = "val" if val_metrics is not None else "test"
        monitor_loss = float(monitor_metrics.get("loss", float("inf")))
        if monitor_loss < best_monitor_loss:
            best_monitor_loss = monitor_loss
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "monitor_name": monitor_name,
                    "monitor_loss": monitor_loss,
                    "runner_version": RUNNER_VERSION,
                },
                best_model_path,
            )
            print(f"New best model (epoch {epoch} | {monitor_name}_loss={monitor_loss:.4f}) saved to {best_model_path}")

        if use_wandb:
            log_payload = {
                "epoch": epoch,
                "train/loss_epoch": avg_train_loss,
                "train/accuracy": train_metrics.get("accuracy"),
                "train/auc": train_metrics.get("auc"),
                "train/ap": train_metrics.get("ap"),
                "test/loss": test_metrics.get("loss"),
                "test/accuracy": test_metrics.get("accuracy"),
                "test/auc": test_metrics.get("auc"),
                "test/ap": test_metrics.get("ap"),
            }
            if val_metrics is not None:
                log_payload.update(
                    {
                        "val/loss": val_metrics.get("loss"),
                        "val/accuracy": val_metrics.get("accuracy"),
                        "val/auc": val_metrics.get("auc"),
                        "val/ap": val_metrics.get("ap"),
                    }
                )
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
            graph_utils,
            max_encounters,
            device,
            split_name="best_test",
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
        eval_output_dir = params.get("eval_output_dir", checkpoint_dir)
        saved_eval_paths = save_final_evaluation_outputs(
            final_eval,
            ci_by_metric,
            output_dir=eval_output_dir,
            prefix="gcn_gru_obs_best_test",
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
    main()
