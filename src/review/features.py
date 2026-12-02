from __future__ import annotations

import pickle
from collections import Counter

import numpy as np
import pandas as pd

from .common import P, load_patients, out_path, window

VITALS = ["heart_rate", "respiratory_rate", "temperature", "spo2", "bp_systolic", "bp_diastolic"]
LABORS = ["creatinine", "urea", "sodium", "potassium", "hemoglobin", "leukocytes", "thrombocytes", "albumin", "crp", "egfr"]
ENC_CLASSES = ["AMB", "IMP", "EMER", "PRENC", "HH"]


def _intervals(w):
    st = [e["start"] for e in w if e["start"] is not None]
    d = [max((b - a).total_seconds() / 86400, 0.0) for a, b in zip(st[:-1], st[1:])]
    return d


def util_features(p):
    w = window(p)
    f = {"n_enc": len(w)}
    vc = [np.mean(e["vital"]) if e["vital"] else 0.0 for e in w]
    lc = [np.mean(e["labor"]) if e["labor"] else 0.0 for e in w]
    f["cov_vital_mean"] = float(np.mean(vc)) if w else 0.0
    f["cov_labor_mean"] = float(np.mean(lc)) if w else 0.0
    f["cov_all_mean"] = float(np.mean([(np.sum(e["vital"] or []) + np.sum(e["labor"] or [])) / 16 for e in w])) if w else 0.0
    f["cov_last_enc"] = (np.sum(w[-1]["vital"] or []) + np.sum(w[-1]["labor"] or [])) / 16 if w else 0.0
    for i, s in enumerate(VITALS):
        f[f"cov_slot_{s}"] = float(np.mean([(e["vital"] or [0] * 6)[i] for e in w])) if w else 0.0
    for i, s in enumerate(LABORS):
        f[f"cov_slot_{s}"] = float(np.mean([(e["labor"] or [0] * 10)[i] for e in w])) if w else 0.0
    d = _intervals(w)
    f["gap_mean_d"] = float(np.mean(d)) if d else 0.0
    f["gap_min_d"] = float(np.min(d)) if d else 0.0
    f["gap_max_d"] = float(np.max(d)) if d else 0.0
    f["gap_last_d"] = float(d[-1]) if d else 0.0
    f["span_d"] = float(np.sum(d)) if d else 0.0
    return f


def count_features(p):
    w = window(p)
    f = {"n_enc": len(w)}
    n_icd = [len(e["icd"]) for e in w]
    n_ops = [len(e["ops"]) for e in w]
    f["n_icd_total"] = int(np.sum(n_icd))
    f["n_ops_total"] = int(np.sum(n_ops))
    f["n_codes_total"] = f["n_icd_total"] + f["n_ops_total"]
    f["n_icd_unique"] = len({c for e in w for c in e["icd"]})
    f["n_ops_unique"] = len({c for e in w for c in e["ops"]})
    f["codes_per_enc_mean"] = f["n_codes_total"] / max(len(w), 1)
    f["codes_per_enc_max"] = int(max([a + b for a, b in zip(n_icd, n_ops)] or [0]))
    f["codes_last_enc"] = int(n_icd[-1] + n_ops[-1]) if w else 0
    for c in ENC_CLASSES:
        f[f"n_class_{c}"] = int(sum(e["code"] == c for e in w))
    f["dur_h_total"] = float(sum(((e["end"] - e["start"]).total_seconds() / 3600) for e in w if e["start"] is not None and e["end"] is not None and e["end"] >= e["start"]))
    return f


def code_tokens(p):
    toks = set()
    for e in window(p):
        toks.update("icd_" + str(c) for c in e["icd"])
        toks.update("ops_" + str(c) for c in e["ops"])
    return toks


def build_tables():
    f = out_path("cache", "tabular_tables.pkl")
    pats = load_patients()
    if f.exists():
        return pickle.load(open(f, "rb"))
    t = dict(
        pid=[p["pid"] for p in pats], y=np.array([p["label"] for p in pats]),
        util=pd.DataFrame([util_features(p) for p in pats]),
        counts=pd.DataFrame([count_features(p) for p in pats]),
        tokens=[code_tokens(p) for p in pats],
    )
    pickle.dump(t, open(f, "wb"))
    return t


def serializer_table():
    f = out_path("cache", "serializer_table.pkl")
    if f.exists():
        return pickle.load(open(f, "rb"))
    try:
        from tree_models.TemporalTree_v4_strict_gnn_comparable_eval import TemporalTreeFeatureSerializer
    except ImportError:
        from src.tree_models.TemporalTree_v4_strict_gnn_comparable_eval import TemporalTreeFeatureSerializer
    from .common import abspath
    ser = TemporalTreeFeatureSerializer(max_encounters=P("max_encounters"))
    X, y, meta = ser.build_dataframe_from_directory(str(abspath(f"data/{P('data_set_name')}")))
    meta["pid"] = [("Yes_" if l == 1 else "No_") + str(r) for l, r in zip(meta["label"], meta["patient_reference"])]
    out = dict(X=X, y=y.values, pid=meta["pid"].tolist())
    pickle.dump(out, open(f, "wb"))
    return out


def bow_matrix(tokens, train_idx, min_support=20):
    cnt = Counter()
    for i in train_idx:
        cnt.update(tokens[i])
    vocab = sorted(t for t, c in cnt.items() if c >= min_support)
    pos = {t: j for j, t in enumerate(vocab)}
    M = np.zeros((len(tokens), len(vocab)), dtype=np.float32)
    for i, tk in enumerate(tokens):
        for t in tk:
            j = pos.get(t)
            if j is not None:
                M[i, j] = 1.0
    return pd.DataFrame(M, columns=vocab)
