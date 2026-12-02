from __future__ import annotations

import pandas as pd

from . import zoo
from .common import P, auc_ap, out_path, patient_meta_frame, point_metrics, save_preds
from .exp_gnn_tuning import HID

BEST = "gcn"
CONTROLS = ["edges_removed", "edges_shuffled", "edges_random", "cross_encounter_edges", "order_shuffled", "order_and_edges_random"]


def cfg():
    g = pd.read_csv(out_path("tables", "final_gnn_runs.csv"))
    r = g[g.model == BEST].iloc[0]
    return {HID[BEST]: int(r.hidden_channels), "dropout": float(r.dropout)}, float(r.learning_rate)


def run(ctx=None):
    kw, lr = cfg()
    graph = "fixedloader"
    for ctl in CONTROLS:
        for seed in P("split_seeds"):
            res = zoo.train(BEST, graph, seed=seed, tf=zoo.TF[ctl], kw_over=kw, lr=lr)
            df = res["test"].copy(); df["split"] = "test"
            save_preds(BEST, f"final__{ctl}", seed, df)
            print(f"[down] control {ctl:24s} split {seed}: AUC={auc_ap(df.label, df.prob)[0]:.4f}", flush=True)
    for i in range(5):
        res = zoo.train(BEST, graph, seed=i, split_seed=P("main_split_seed"), kw_over=kw, lr=lr)
        df = res["test"].copy(); df["split"] = "test"
        save_preds(BEST, f"final_init{i}", P("main_split_seed"), df)
        print(f"[down] init {i}: AUC={auc_ap(df.label, df.prob)[0]:.4f}", flush=True)
    meta = patient_meta_frame().set_index("pid")
    rows = []
    for k in range(1, 6):
        for seed in P("split_seeds"):
            res = zoo.train(BEST, graph, seed=seed, kw_over=kw, lr=lr, k=k)
            df = res["test"].copy()
            df["n_enc"] = meta.loc[df.pid, "n_enc"].values
            sub = df[df.n_enc >= 5]
            m = point_metrics(sub.label, sub.prob)
            m.update(model=BEST, k=k, split_seed=seed)
            rows.append(m)
            print(f"[down] context k={k} split {seed}: n={m['n']} AUC={m['auc']:.4f}", flush=True)
        pd.DataFrame(rows).to_csv(out_path("tables", "context_k_final_per_split.csv"), index=False)
