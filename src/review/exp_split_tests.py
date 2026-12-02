from __future__ import annotations

import pandas as pd

from .common import P, load_preds, out_path
from .exp_stats import delong

REF = ("gcn", "final")
COMPARATORS = {
    "GradientBoost": ("gb", "tree_strict__final"),
    "GradientBoost + codes": ("gb", "tree_strict+codes__final"),
}


def run(ctx=None):
    rows = []
    for name, (model, variant) in COMPARATORS.items():
        for seed in P("split_seeds"):
            a = load_preds(*REF, seed)
            b = load_preds(model, variant, seed)
            m = a.merge(b, on="pid", suffixes=("_ref", "_cmp"))
            assert (m.label_ref == m.label_cmp).all()
            auc_ref, auc_cmp, delta, se, z, p = delong(m.label_ref.values, m.prob_ref.values, m.prob_cmp.values)
            rows.append(dict(comparator=name, split_seed=seed, n=len(m), auc_gcn=auc_ref, auc_comparator=auc_cmp,
                             delta_auc=delta, delong_se=se, delong_p=p))
            print(f"[split_tests] {name:24s} split {seed}: delta {delta:+.4f}, DeLong P={p:.3f}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(out_path("tables", "delong_per_split.csv"), index=False)
    return out
