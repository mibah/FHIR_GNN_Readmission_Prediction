from __future__ import annotations

import json
import os
import pickle
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parent
for p in (str(ROOT), str(SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

PARAMS = {
    "data_set_name": "temporal_primary_case_control",
    "batch_pkl": "data/temporal_primary_case_control/homo/tmp/batches_temporal_gru_obs.pkl",
    "sens_composite_dir": "data/results_top3_case_control_SENS_A_COMPOSITE/dataset_filtered",
    "primary_dir": "data/results_top3_case_control_PRIMARY_CASE_CONTROL/dataset_filtered",
    "out_dir": "review_outputs",
    "max_encounters": 5,
    "main_split_seed": 42,
    "split_seeds": [42, 43, 44, 45, 46],
    "test_percentage": 0.20,
    "val_percentage": 0.20,
    "n_bootstraps": 5000,
    "bootstrap_seed": 42,
    "gin": dict(num_epochs=100, lr=0.01, gin_hidden_channels=64, gru_hidden_channels=128,
                obs_embedding_dim=32, num_layers=3, dropout=0.5, default_feature_size=50),
    "tuning_budget_trees": 12,
    "tuning_budget_gin": 6,
    "prevalence_grid": [0.05, 0.10, 0.20],
    "ref_model_for_paired": "gin__main",
    "device": "cpu",
}


def P(key):
    return PARAMS[key]


def abspath(rel):
    p = Path(rel)
    return p if p.is_absolute() else SRC / p


def out_path(*parts):
    p = abspath(P("out_dir")).joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


ENC_RE = re.compile(r"^Encounter:(.+)$")
OBS_RE = re.compile(r"^(ObservationVitals|ObservationLabor):(.+)$")


def _ts(v):
    t = pd.to_datetime(v, errors="coerce", utc=True)
    return None if pd.isna(t) else t


def parse_patient_json(path):
    g = json.load(open(path))
    a = g["attributes"]
    nodes = {n["key"]: n for n in g["nodes"]}
    encs = {}
    for k, n in nodes.items():
        m = ENC_RE.match(k)
        if m:
            at = n["attributes"]
            encs[k] = dict(key=k, start=_ts(at.get("encounter_start")), end=_ts(at.get("encounter_end")),
                           code=at.get("code"), mortality=at.get("mortality_status"),
                           icd=[], ops=[], vital=None, labor=None)
    code_enc = {}
    for e in g["edges"]:
        s, t = e.get("source", ""), e.get("target", "")
        for x, y in ((s, t), (t, s)):
            if x.startswith("Encounter:") and x in encs:
                if (y.startswith("Condition:") or y.startswith("Procedure:")) and y in nodes:
                    code_enc[y] = x
                if y.startswith("Condition:") and y in nodes:
                    encs[x]["icd"].append(str(nodes[y]["attributes"].get("code")))
                elif y.startswith("Procedure:") and y in nodes:
                    encs[x]["ops"].append(str(nodes[y]["attributes"].get("code")))
    for k, n in nodes.items():
        m = OBS_RE.match(k)
        if m and f"Encounter:{m.group(2)}" in encs:
            vec = n["attributes"].get("vector", [])
            mv = n["attributes"].get("missing_value", -1.0)
            ok = [0 if (v is None or abs(float(v) - mv) < 1e-12) else 1 for v in vec]
            encs[f"Encounter:{m.group(2)}"]["vital" if m.group(1) == "ObservationVitals" else "labor"] = ok
    enc_list = sorted(encs.values(), key=lambda e: (e["start"] is None, e["start"] if e["start"] is not None else pd.Timestamp.min.tz_localize("UTC")))
    return dict(
        pid=f"{a['readmission']}_{a['patient_reference']}", ref=str(a["patient_reference"]),
        label=1 if a["readmission"] == "Yes" else 0, cls=a.get("class"),
        mortality=a.get("mortality"), stay=a.get("stay", {}), prior=a.get("prior_utilization", {}),
        demo=a.get("demographics", {}), post=a.get("post_utilization", {}), drg=a.get("drg"),
        encs=enc_list, code_enc=code_enc, n_nodes=len(g["nodes"]), n_edges=len(g["edges"]), attr_keys=list(a.keys()),
    )


def load_patients(data_dir=None, cache=True):
    data_dir = abspath(data_dir or f"data/{P('data_set_name')}")
    cache_f = out_path("cache", f"patients_{data_dir.name}.pkl")
    if cache and cache_f.exists():
        return pickle.load(open(cache_f, "rb"))
    files = sorted(f for f in os.listdir(data_dir) if f.endswith(".json"))
    pats = [parse_patient_json(data_dir / f) for f in files]
    for p, f in zip(pats, files):
        p["file"] = f
    if cache:
        pickle.dump(pats, open(cache_f, "wb"))
    return pats


def window(p, k=None):
    k = k or P("max_encounters")
    return p["encs"][-k:]


def load_batches():
    f = abspath(P("batch_pkl"))
    with open(f, "rb") as fh:
        return pickle.load(fh)


def batch_pids(batch):
    m = batch["patient_graph_id_mapping"]
    pids = [pid for pid, _ in sorted(m.items(), key=lambda kv: int(kv[1]))]
    labels = [int(x) for x in batch["graph_labels"].tolist()]
    for pid, y in zip(pids, labels):
        assert (pid.startswith("Yes_")) == (y == 1), f"label/pid mismatch {pid} {y}"
    return pids, labels


def split_keys(batches, seed):
    import random
    keys = sorted(batches.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)
    n = len(keys)
    n_test = max(1, min(int(round(n * P("test_percentage"))), n - 1))
    test = keys[:n_test]
    rem = keys[n_test:]
    n_val = max(1, min(int(round(n * P("val_percentage"))), len(rem) - 1))
    return dict(train=rem[n_val:], val=rem[:n_val], test=test)


def split_pids(batches, seed):
    ks = split_keys(batches, seed)
    out = {}
    for name, keys in ks.items():
        ids = []
        for k in keys:
            ids += batch_pids(batches[k])[0]
        out[name] = ids
    return out


def pred_file(model, variant, seed):
    return out_path("predictions", f"{model}__{variant}__split{seed}.csv")


def save_preds(model, variant, seed, df):
    df.to_csv(pred_file(model, variant, seed), index=False)


def load_preds(model, variant, seed):
    f = pred_file(model, variant, seed)
    return pd.read_csv(f) if f.exists() else None


def list_stored(seed=None):
    rows = []
    for f in sorted(out_path("predictions", "x").parent.glob("*.csv")):
        m, rest = f.stem.split("__", 1)
        v, s = rest.rsplit("__", 1)
        s = int(s.replace("split", ""))
        if seed is None or s == seed:
            rows.append((m, v, s, f))
    return rows


def auc_ap(y, p):
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    return float(roc_auc_score(y, p)), float(average_precision_score(y, p))


def point_metrics(y, p, thr=0.5):
    from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, precision_score, recall_score
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    pred = (p >= thr).astype(int)
    auc, ap = auc_ap(y, p)
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    spec = tn / max(tn + fp, 1)
    return dict(n=int(len(y)), n_pos=int(y.sum()), accuracy=accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0), recall=recall_score(y, pred, zero_division=0),
                specificity=spec, f1=f1_score(y, pred, zero_division=0), auc=auc, auprc=ap,
                brier=float(brier_score_loss(y, np.clip(p, 0, 1))), pred_pos_rate=float(pred.mean()))


def boot_ci(y, p, fn, n=None, seed=None):
    n = n or P("n_bootstraps")
    rng = np.random.default_rng(seed if seed is not None else P("bootstrap_seed"))
    y = np.asarray(y)
    p = np.asarray(p)
    N = len(y)
    vals = []
    for _ in range(n):
        i = rng.integers(0, N, N)
        if len(np.unique(y[i])) < 2:
            continue
        vals.append(fn(y[i], p[i]))
    vals = np.asarray(vals, dtype=float)
    return float(fn(y, p)), float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def fmt_ci(t, d=3):
    return f"{t[0]:.{d}f} [{t[1]:.{d}f}-{t[2]:.{d}f}]"


def patient_meta_frame(pats=None):
    pats = pats or load_patients()
    rows = []
    for p in pats:
        w = window(p)
        last = p["encs"][-1] if p["encs"] else {}
        rows.append(dict(pid=p["pid"], label=p["label"], cls=p["cls"], n_enc_all=len(p["encs"]), n_enc=len(w),
                         age=p["demo"].get("Age"), sex=p["demo"].get("Sex"),
                         last_type=last.get("code"), last_start=last.get("start"), last_end=last.get("end"),
                         stay_type=p["stay"].get("encounter_type"), mortality=p["mortality"]))
    return pd.DataFrame(rows)
