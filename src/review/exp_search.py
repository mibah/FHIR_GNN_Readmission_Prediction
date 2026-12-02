from __future__ import annotations

import numpy as np
import pandas as pd

from . import features as FT
from . import zoo
from .common import P, auc_ap, load_batches, out_path, save_preds, split_pids
from .exp_gnn_tuning import HID
from .exp_models import _prob, make, strict_drop

NEIGH = {
    "gb": [dict(n_estimators=200), dict(max_depth=2), dict(max_depth=4), dict(learning_rate=0.05), dict(learning_rate=0.2)],
    "adaboost": [dict(n_estimators=200), dict(max_depth=2), dict(max_depth=4), dict(learning_rate=0.03), dict(learning_rate=0.3)],
    "rf": [dict(n_estimators=300), dict(rf_depth=6), dict(rf_depth=10), dict(min_samples_leaf=3), dict(min_samples_leaf=10)],
    "lr": [dict(C=0.001), dict(C=0.01), dict(C=0.1), dict(C=10), dict(C=100)],
}
JOBS = [(fs, a) for fs in ("tree_strict", "tree_strict+codes") for a in ("gb", "adaboost", "rf", "lr")] + [("util_coverage", "lr"), ("util_counts", "lr")]


def build_sets(b, ser, tab, seed):
    pid_to_row = {p: i for i, p in enumerate(tab["pid"])}
    ser_row = {p: i for i, p in enumerate(ser["pid"])}
    sp = split_pids(b, seed)
    idx = {k: np.array([pid_to_row[p] for p in v]) for k, v in sp.items()}
    sidx = {k: np.array([ser_row[p] for p in v]) for k, v in sp.items()}
    y = {k: tab["y"][i] for k, i in idx.items()}
    Xser = ser["X"].copy()
    for c in Xser.columns:
        if Xser[c].dtype == object:
            m = {v: i for i, v in enumerate(sorted(Xser.iloc[sidx["train"]][c].fillna("Missing").astype(str).unique()))}
            Xser[c] = Xser[c].fillna("Missing").astype(str).map(m).fillna(-1).astype(float)
    Xser = Xser.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    bow = FT.bow_matrix(tab["tokens"], idx["train"])
    Xstrict = Xser.drop(columns=strict_drop(Xser.columns))
    bow_ser = np.zeros((len(ser["pid"]), bow.shape[1]), dtype=np.float32)
    for p, r in pid_to_row.items():
        bow_ser[ser_row[p]] = bow.values[r]
    bow_df = pd.DataFrame(bow_ser, columns=bow.columns)
    sets = {
        "tree_strict": {k: Xstrict.iloc[sidx[k]].reset_index(drop=True) for k in sp},
        "tree_strict+codes": {k: pd.concat([Xstrict, bow_df], axis=1).iloc[sidx[k]].reset_index(drop=True) for k in sp},
        "util_coverage": {k: tab["util"].iloc[idx[k]].reset_index(drop=True) for k in sp},
        "util_counts": {k: tab["counts"].iloc[idx[k]].reset_index(drop=True) for k in sp},
    }
    return sp, y, sets


def run_trees(ctx=None):
    b = load_batches()
    ser = FT.serializer_table()
    tab = FT.build_tables()
    chosen, search, runs = {}, [], []
    for seed in P("split_seeds"):
        sp, y, sets = build_sets(b, ser, tab, seed)
        for fs, algo in JOBS:
            S = sets[fs]
            if seed == P("main_split_seed"):
                cfgs = [("default", None)] + [(", ".join(f"{k}={v}" for k, v in c.items()), c) for c in NEIGH[algo]]
                best = None
                for lab, par in cfgs:
                    m = make(algo, par, seed).fit(S["train"], y["train"])
                    va = auc_ap(y["val"], _prob(m, S["val"]))[0]
                    te = auc_ap(y["test"], _prob(m, S["test"]))[0]
                    search.append(dict(model=algo, feature_set=fs, configuration=lab, val_auc=va, test_auc=te))
                    if best is None or va > best[0]:
                        best = (va, lab, par)
                chosen[(fs, algo)] = (best[1], best[2])
                print(f"[search-trees] {algo:9s} {fs:20s} chosen: {best[1]} (val {best[0]:.4f})", flush=True)
            lab, par = chosen[(fs, algo)]
            m = make(algo, par, seed).fit(S["train"], y["train"])
            pt, pv = _prob(m, S["test"]), _prob(m, S["val"])
            save_preds(algo, fs + "__final", seed, pd.DataFrame(dict(pid=sp["test"], label=y["test"], prob=pt, split="test")))
            runs.append(dict(model=algo, feature_set=fs, split_seed=seed, configuration=lab, val_auc=auc_ap(y["val"], pv)[0], test_auc=auc_ap(y["test"], pt)[0]))
        pd.DataFrame(search).to_csv(out_path("tables", "search_trees.csv"), index=False)
        pd.DataFrame(runs).to_csv(out_path("tables", "final_tree_runs.csv"), index=False)
        print(f"[search-trees] split {seed} done", flush=True)


def run_gnn_sixth(ctx=None):
    g = pd.read_csv(out_path("tables", "tuning_search_gnn.csv"))
    g["dropout"] = g.get("dropout", 0.5)
    g["dropout"] = g["dropout"].fillna(0.5)
    seed = P("main_split_seed")
    rows = []
    for name in HID:
        if ((g.model == name) & (g.configuration == "dropout 0.3")).any():
            continue
        graph = "fixedloader" if zoo.SPECS[name]["fam"] == "homo" else "old"
        lr0 = zoo.SPECS[name]["lr"]
        res = zoo.train(name, graph, seed=seed, kw_over={HID[name]: 64, "dropout": 0.3}, lr=lr0)
        va = auc_ap(res["val"].label, res["val"].prob)[0]
        te = auc_ap(res["test"].label, res["test"].prob)[0]
        rows.append(dict(model=name, configuration="dropout 0.3", learning_rate=lr0, hidden_channels=64, dropout=0.3, val_auc=va, test_auc=te))
        print(f"[search-gnn] {name:5s} dropout 0.3 val={va:.4f} test={te:.4f}", flush=True)
    g = pd.concat([g, pd.DataFrame(rows)], ignore_index=True)
    g.to_csv(out_path("tables", "tuning_search_gnn.csv"), index=False)


def run_gnn_final(ctx=None):
    g = pd.read_csv(out_path("tables", "tuning_search_gnn.csv"))
    g["dropout"] = g["dropout"].fillna(0.5)
    out = []
    for name in HID:
        x = g[g.model == name]
        sel = x.sort_values("val_auc", ascending=False).iloc[0]
        graph = "fixedloader" if zoo.SPECS[name]["fam"] == "homo" else "old"
        print(f"[final-gnn] {name} chosen: {sel.configuration} (val {sel.val_auc:.4f})", flush=True)
        for seed in P("split_seeds"):
            res = zoo.train(name, graph, seed=seed, kw_over={HID[name]: int(sel.hidden_channels), "dropout": float(sel.dropout)}, lr=float(sel.learning_rate))
            df = res["test"].copy()
            df["split"] = "test"
            save_preds(name, "final", seed, df)
            va = auc_ap(res["val"].label, res["val"].prob)[0]
            te = auc_ap(df.label, df.prob)[0]
            out.append(dict(model=name, configuration=sel.configuration, split_seed=seed, learning_rate=float(sel.learning_rate), hidden_channels=int(sel.hidden_channels),
                            dropout=float(sel.dropout), val_auc=va, test_auc=te))
            print(f"[final-gnn] {name:5s} split {seed}: val={va:.4f} test={te:.4f}", flush=True)
        pd.DataFrame(out).to_csv(out_path("tables", "final_gnn_runs.csv"), index=False)


def run(ctx=None):
    run_trees()
    run_gnn_sixth()
    run_gnn_final()
