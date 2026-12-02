from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata

from .common import P, auc_ap, fmt_ci, list_stored, load_preds, out_path, point_metrics

KEY = ["gat/final", "gcn/final", "rgcn/final", "sage/final", "mlp/final", "gin/final", "hgt/final", "hgcn/final",
       "gb/tree_strict__final", "gb/tree_strict+codes__final", "lr/util_coverage__final", "lr/util_counts__final", "lace/score"]
THR = {"lace": 10 / 19}


def auc_fast(y, p):
    r = rankdata(p)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def ap_fast(y, p):
    o = np.argsort(-p, kind="stable")
    ys = y[o]
    tp = np.cumsum(ys)
    return float((tp / np.arange(1, len(ys) + 1) * ys).sum() / max(ys.sum(), 1))


def delong(y, p1, p2):
    y = np.asarray(y)
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()

    def comps(p):
        px, nx = p[pos], p[neg]
        tx, ty = rankdata(px), rankdata(nx)
        tz = rankdata(p)
        auc = (tz[pos].sum() - m * (m + 1) / 2) / (m * n)
        v01 = (tz[pos] - tx) / n
        v10 = 1 - (tz[neg] - ty) / m
        return auc, v01, v10

    a1, v01a, v10a = comps(np.asarray(p1))
    a2, v01b, v10b = comps(np.asarray(p2))
    s01 = np.cov(np.vstack([v01a, v01b]))
    s10 = np.cov(np.vstack([v10a, v10b]))
    S = s01 / m + s10 / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (a1 - a2) / np.sqrt(var) if var > 0 else np.nan
    return a1, a2, a1 - a2, float(np.sqrt(max(var, 0))), z, float(2 * stats.norm.sf(abs(z))) if var > 0 else np.nan


def key_of(m, v):
    return f"{m}/{v}"


def load_split(seed):
    d = {}
    for m, v, s, f in list_stored(seed):
        d[key_of(m, v)] = pd.read_csv(f)
    return d


def aligned(d, keys=None):
    keys = keys or list(d)
    base = d[keys[0]].set_index("pid")
    ids = base.index
    y = base.label.values.astype(int)
    M = {}
    for k in keys:
        df = d[k].set_index("pid")
        assert set(df.index) == set(ids), f"pid mismatch for {k}"
        M[k] = df.loc[ids, "prob"].values.astype(float)
    return ids, y, M


def boot_matrices(y, M, B, seed):
    rng = np.random.default_rng(seed)
    N = len(y)
    keys = list(M)
    A = np.full((B, len(keys)), np.nan)
    AP = np.full((B, len(keys)), np.nan)
    for b in range(B):
        i = rng.integers(0, N, N)
        yy = y[i]
        if yy.min() == yy.max():
            continue
        for j, k in enumerate(keys):
            p = M[k][i]
            A[b, j] = auc_fast(yy, p)
            AP[b, j] = ap_fast(yy, p)
    return keys, A, AP


def ci(a):
    return float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))


def run(ctx):
    seed = P("main_split_seed")
    B = P("n_bootstraps")
    d = load_split(seed)
    d = {k: v for k, v in d.items() if "_init" not in k and (k.endswith("/final") or k.endswith("__final") or "/final__" in k or k == "lace/score")}
    ids, y, M = aligned(d)
    print(f"[stats] {len(M)} models on {len(ids)} test patients (split {seed})")

    keys, A, AP = boot_matrices(y, M, B, P("bootstrap_seed"))
    rows = []
    for j, k in enumerate(keys):
        m, v = k.split("/", 1)
        pm = point_metrics(y, M[k], THR.get(m, 0.5))
        pm.update(model=m, variant=v, auc_ci=fmt_ci((pm["auc"],) + ci(A[:, j])), auprc_ci=fmt_ci((pm["auprc"],) + ci(AP[:, j])))
        rows.append(pm)
    allm = pd.DataFrame(rows)
    cols = ["model", "variant", "n", "auc", "auc_ci", "auprc", "auprc_ci", "accuracy", "f1", "precision", "recall", "specificity", "pred_pos_rate"]
    allm = allm[cols].sort_values("auc", ascending=False)
    allm.to_csv(out_path("tables", "all_models_same_test_set.csv"), index=False)

    refs = [r for r in ("gcn/final",) if r in M]
    drows = []
    for r in refs:
        jr = keys.index(r)
        for j, k in enumerate(keys):
            if k == r:
                continue
            da, dap = A[:, jr] - A[:, j], AP[:, jr] - AP[:, j]
            a1, a2, diff, se, z, pv = delong(y, M[r], M[k])
            drows.append(dict(reference=r, comparator=k, auc_ref=a1, auc_comp=a2, delta_auc=diff, delta_auc_ci=fmt_ci((diff,) + ci(da), 3),
                              boot_p_two_sided=float(min(1.0, 2 * min((da <= 0).mean(), (da >= 0).mean()))),
                              delong_se=se, delong_p=pv, delta_auprc=float(ap_fast(y, M[r]) - ap_fast(y, M[k])),
                              delta_auprc_ci=fmt_ci((float(ap_fast(y, M[r]) - ap_fast(y, M[k])),) + ci(dap), 3)))
    pd.DataFrame(drows).to_csv(out_path("tables", "paired_delta_auc.csv"), index=False)

    srows = []
    for s in P("split_seeds"):
        ds = load_split(s)
        for k, df in ds.items():
            if "_init" in k:
                continue
            m, v = k.split("/", 1)
            pm = point_metrics(df.label.values, df.prob.values, THR.get(m, 0.5))
            srows.append(dict(model=m, variant=v, split_seed=s, **{x: pm[x] for x in ("auc", "auprc", "accuracy", "f1")}))
    sd = pd.DataFrame(srows)
    sd.to_csv(out_path("tables", "per_split_metrics.csv"), index=False)
    if len(sd):
        g = sd.groupby(["model", "variant"])
        agg = g.agg(n_splits=("auc", "size"), auc_mean=("auc", "mean"), auc_sd=("auc", "std"), auprc_mean=("auprc", "mean"), auprc_sd=("auprc", "std"),
                    acc_mean=("accuracy", "mean"), acc_sd=("accuracy", "std"), f1_mean=("f1", "mean"), f1_sd=("f1", "std")).reset_index()
        agg.sort_values("auc_mean", ascending=False).to_csv(out_path("tables", "repeated_splits_mean_sd.csv"), index=False)
        prow = []
        piv = sd.pivot_table(index="split_seed", columns=["model", "variant"], values="auc")
        refs_s = [("gcn", "final")]
        comps = [("gb", "tree_strict__final"), ("gb", "tree_strict+codes__final"), ("lr", "util_coverage__final"), ("lr", "util_counts__final"), ("lace", "score")]
        for r in refs_s:
            for c in comps + [c for c in piv.columns if c[0] == r[0] and "__" in c[1]]:
                if r in piv.columns and c in piv.columns:
                    dd = (piv[r] - piv[c]).dropna()
                    prow.append(dict(reference="/".join(r), comparator="/".join(c), n_splits=len(dd), mean_delta_auc=dd.mean(), sd_delta_auc=dd.std(),
                                     min=dd.min(), max=dd.max(), n_splits_ref_better=int((dd > 0).sum())))
        pd.DataFrame(prow).to_csv(out_path("tables", "paired_delta_auc_across_splits.csv"), index=False)
    irows = []
    for mname in ("gcn",):
        vals = []
        for v in ["final"] + [f"final_init{i}" for i in range(5)]:
            df = load_preds(mname, v, seed)
            if df is not None:
                vals.append(auc_ap(df.label, df.prob)[0])
        if vals:
            irows.append(dict(model=f"{mname} (final)", n_runs=len(vals), auc_mean=np.mean(vals), auc_sd=np.std(vals, ddof=1) if len(vals) > 1 else np.nan, auc_min=min(vals), auc_max=max(vals)))
    pd.DataFrame(irows).to_csv(out_path("tables", "init_seed_variability_fixed_split.csv"), index=False)

    keym = [k for k in ("gcn/final", "gb/tree_strict+codes__final", "lace/score") if k in M]
    prow = []
    for k in keym:
        m = k.split("/")[0]
        pm = point_metrics(y, M[k], THR.get(m, 0.5))
        se, sp = pm["recall"], pm["specificity"]
        for pi in [0.5] + list(P("prevalence_grid")):
            ppv = se * pi / (se * pi + (1 - sp) * (1 - pi))
            npv = sp * (1 - pi) / (sp * (1 - pi) + (1 - se) * pi)
            prow.append(dict(model=k, assumed_prevalence=pi, sensitivity=se, specificity=sp, ppv=ppv, npv=npv))
    pd.DataFrame(prow).to_csv(out_path("tables", "prevalence_adjusted_ppv_npv_illustrative.csv"), index=False)

    ctx["stats_done"] = True
    print(allm[["model", "variant", "auc", "auc_ci", "auprc", "accuracy"]].to_string(index=False))
