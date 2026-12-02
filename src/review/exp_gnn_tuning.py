from __future__ import annotations

import pandas as pd

from . import zoo
from .common import P, auc_ap, out_path

HID = {"gin": "gin_hidden_channels", "gcn": "gcn_hidden_channels", "gat": "gat_hidden_channels", "sage": "sage_hidden_channels",
       "mlp": "mlp_hidden_channels", "rgcn": "rgcn_hidden_channels", "hgt": "hgt_hidden_channels", "hgcn": "hgcn_hidden_channels"}


def run(ctx=None):
    seed = P("main_split_seed")
    rows = []
    for name in HID:
        graph = "fixedloader" if zoo.SPECS[name]["fam"] == "homo" else "old"
        lr0 = zoo.SPECS[name]["lr"]
        cfgs = [("default", lr0, 64), ("lr / 3", lr0 / 3, 64), ("lr x 3", lr0 * 3, 64), ("32 hidden channels", lr0, 32), ("128 hidden channels", lr0, 128)]
        for lab, lr, hid in cfgs:
            res = zoo.train(name, graph, seed=seed, kw_over={HID[name]: hid}, lr=lr)
            va = auc_ap(res["val"].label, res["val"].prob)[0]
            te = auc_ap(res["test"].label, res["test"].prob)[0]
            rows.append(dict(model=name, configuration=lab, learning_rate=round(lr, 5), hidden_channels=hid, val_auc=va, test_auc=te))
            print(f"[gnn-tune] {name:5s} {lab:20s} val_auc={va:.4f} test_auc={te:.4f}", flush=True)
        pd.DataFrame(rows).to_csv(out_path("tables", "tuning_search_gnn.csv"), index=False)
