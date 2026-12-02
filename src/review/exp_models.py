from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .common import P, abspath, load_batches, save_preds, split_pids

DEFAULTS = dict(n_estimators=100, max_depth=3, learning_rate=0.1)


def make(algo, params=None, seed=42):
    p = dict(DEFAULTS, **(params or {}))
    if algo == "gb":
        return GradientBoostingClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"], learning_rate=p["learning_rate"],
                                          subsample=p.get("subsample", 1.0), random_state=seed)
    if algo == "adaboost":
        return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=p["max_depth"], random_state=seed),
                                  n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], random_state=seed)
    if algo == "rf":
        return RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p.get("rf_depth", None), min_samples_leaf=p.get("min_samples_leaf", 1),
                                      random_state=seed, n_jobs=-1)
    if algo == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=p.get("C", 1.0), random_state=seed))
    raise ValueError(algo)


def _prob(m, X):
    return m.predict_proba(X)[:, 1]


def _emer_counts():
    out = {}
    for f in glob.glob(f"{abspath(P('primary_dir'))}/*.json"):
        d = json.load(open(f))
        pid = os.path.basename(f).split("_")[1]
        encs = []
        for n in d["nodes"]:
            if str(n.get("key", "")).startswith("Encounter:") and n["attributes"].get("encounter_end"):
                at = n["attributes"]
                encs.append((pd.to_datetime(at["encounter_start"], utc=True), pd.to_datetime(at["encounter_end"], utc=True), at.get("code")))
        encs.sort(key=lambda e: e[0])
        e6 = 0
        if encs:
            idx_end = encs[-1][1]
            e6 = sum(1 for st, en, c in encs[:-1] if c == "EMER" and idx_end - pd.Timedelta(days=183) <= st <= idx_end)
        out[pid] = (min(int(d["attributes"]["prior_utilization"].get("EMER_visits", 0)), 4), min(e6, 4))
    return out


def lace_preds(split):
    b = load_batches()
    lace = {}
    for bt in b.values():
        for ref, s in bt["lace"].items():
            lace[str(ref)] = s
    emer = _emer_counts()
    ids = split["test"]
    prob = []
    for i in ids:
        ref = i.split("_", 1)[1]
        old = float(lace.get(ref, np.nan))
        if np.isnan(old) or ref not in emer:
            prob.append(np.nan)
        else:
            prob.append((min(old, 19) - emer[ref][0] + emer[ref][1]) / 19)
    return pd.DataFrame(dict(pid=ids, label=[1 if i.startswith("Yes_") else 0 for i in ids], prob=prob, split="test"))


def strict_drop(cols):
    out = []
    for c in cols:
        c = str(c)
        if (c.startswith("trend_") or c.startswith("static_prior_utilization_") or c.endswith("_duration_hours")
                or c == "static_stay_duration_stay" or c.endswith("_n_conditions") or c.endswith("_n_procedures")
                or c.endswith("_labor_present_count") or c.endswith("_vital_present_count")
                or c == "encounter_real_count_last_window"
                or (c.startswith("static_stay_") and any(t in c for t in ("medication_count", "servicerequest_count", "observation_count")))):
            out.append(c)
    return out


def run(ctx):
    b = load_batches()
    for seed in P("split_seeds"):
        save_preds("lace", "score", seed, lace_preds(split_pids(b, seed)))
