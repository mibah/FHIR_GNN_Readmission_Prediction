from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import P, fmt_ci, load_preds, out_path, patient_meta_frame
from .exp_stats import auc_fast, ap_fast, delong

SEED = 42
BEST_KEY, BEST_NAME = "gcn", "GCN-GRU"
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"

MODELS = [
    ("LACE", "lace", "score"),
    ("Logistic regression", "lr", "tree_strict__final"),
    ("Logistic regression + codes", "lr", "tree_strict+codes__final"),
    ("RandomForest", "rf", "tree_strict__final"),
    ("RandomForest + codes", "rf", "tree_strict+codes__final"),
    ("AdaBoost", "adaboost", "tree_strict__final"),
    ("AdaBoost + codes", "adaboost", "tree_strict+codes__final"),
    ("GradientBoost", "gb", "tree_strict__final"),
    ("GradientBoost + codes", "gb", "tree_strict+codes__final"),
    ("Logistic regression, coverage and intervals", "lr", "util_coverage__final"),
    ("Logistic regression, encounter and code counts", "lr", "util_counts__final"),
    ("MLP-GRU", "mlp", "final"),
    ("GCN-GRU", "gcn", "final"),
    ("GIN-GRU", "gin", "final"),
    ("SAGE-GRU", "sage", "final"),
    ("GAT-GRU", "gat", "final"),
    ("HGT-GRU", "hgt", "final"),
    ("RGCN-GRU", "rgcn", "final"),
    ("HGCN-GRU", "hgcn", "final"),
]
THR = {"lace": 10 / 19}


def _pm(x, d=3):
    return f"{x[0]:.{d}f} ({x[1]:.{d}f})"


def _load_all(seed):
    return {name: load_preds(m, v, seed) for name, m, v in MODELS}


def _five_split_stats():
    rows = {}
    for name, m, v in MODELS:
        a, p = [], []
        for s in P("split_seeds"):
            d = load_preds(m, v, s)
            a.append(auc_fast(d.label.values, d.prob.values))
            p.append(ap_fast(d.label.values, d.prob.values))
        rows[name] = (np.mean(a), np.std(a, ddof=1), np.mean(p), np.std(p, ddof=1))
    return rows


def boot_ci(fn, y, p, B, rng_seed=42):
    rng = np.random.default_rng(rng_seed)
    N = len(y)
    v = []
    for _ in range(B):
        i = rng.integers(0, N, N)
        if y[i].min() == y[i].max():
            continue
        v.append(fn(y[i], p[i]))
    return float(fn(y, p)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def table_main_and_appendix(B):
    d = _load_all(SEED)
    five = _five_split_stats()
    main, full = [], []
    for name, m, v in MODELS:
        y = d[name].label.values
        p = d[name].prob.values
        thr = THR.get(m, 0.5)
        pred = (p >= thr).astype(int)
        acc = lambda yy, pp: ((pp >= thr).astype(int) == yy).mean()
        def prec(yy, pp):
            q = (pp >= thr).astype(int); tp = ((q == 1) & (yy == 1)).sum(); return tp / max(q.sum(), 1)
        def rec(yy, pp):
            q = (pp >= thr).astype(int); tp = ((q == 1) & (yy == 1)).sum(); return tp / max(yy.sum(), 1)
        def f1(yy, pp):
            a, b = prec(yy, pp), rec(yy, pp); return 2 * a * b / max(a + b, 1e-12)
        auc = boot_ci(auc_fast, y, p, B)
        ap = boot_ci(ap_fast, y, p, B)
        fa, fp = boot_ci(acc, y, p, B), boot_ci(f1, y, p, B)
        full.append(dict(Model=name, AUC=fmt_ci(auc), AUPRC=fmt_ci(ap), Accuracy=fmt_ci(fa), Precision=fmt_ci(boot_ci(prec, y, p, B)),
                         Recall=fmt_ci(boot_ci(rec, y, p, B)), F1=fmt_ci(fp)))
        a5 = five[name]
        main.append({"Model": name, "AUC [95% CI]": fmt_ci(auc), "AUPRC [95% CI]": fmt_ci(ap), "Accuracy": f"{fa[0]:.3f}", "F1": f"{fp[0]:.3f}",
                     "AUC, mean (SD) over 5 splits": _pm(a5[:2]), "AUPRC, mean (SD) over 5 splits": _pm(a5[2:])})
    pd.DataFrame(main).to_csv(out_path("inserts", "table2_main_full.csv"), index=False)
    pd.DataFrame(full).to_csv(out_path("inserts", "appendix_all_metrics.csv"), index=False)
    return pd.DataFrame(main)


def paired_table(B):
    d = _load_all(SEED)
    comps = [("GradientBoost", "gb/tree_strict__final"), ("GradientBoost + codes", "gb/tree_strict+codes__final"), ("RandomForest + codes", "rf/tree_strict+codes__final"),
             ("Logistic regression, coverage and intervals", "lr/util_coverage__final"), ("Logistic regression, encounter and code counts", "lr/util_counts__final"), ("LACE", "lace/score")]
    rows, plot = [], []
    ref_key = f"{BEST_KEY}/final"
    base = d[BEST_NAME].set_index("pid")
    y = base.label.values
    pr = base.prob.values
    for cname, ckey in comps:
        mm, vv = ckey.split("/")
        pc = load_preds(mm, vv, SEED).set_index("pid").loc[base.index, "prob"].values
        rng = np.random.default_rng(42)
        dd = []
        for _b in range(B):
            i = rng.integers(0, len(y), len(y))
            if y[i].min() == y[i].max():
                continue
            dd.append(auc_fast(y[i], pr[i]) - auc_fast(y[i], pc[i]))
        a1, a2, diff, se, z, pv = delong(y, pr, pc)
        ds = []
        for sp in P("split_seeds"):
            a = load_preds(*ref_key.split("/"), sp).set_index("pid")
            bb = load_preds(mm, vv, sp).set_index("pid").loc[a.index]
            ds.append(auc_fast(a.label.values, a.prob.values) - auc_fast(a.label.values, bb.prob.values))
        ds = np.array(ds)
        z0 = lambda v: "0.000" if abs(v) < 0.0005 else f"{v:.3f}"
        rows.append({"Model": BEST_NAME, "Comparator": cname, "Delta AUC, primary split [95% CI]": f"{z0(diff)} [{z0(np.percentile(dd, 2.5))}, {z0(np.percentile(dd, 97.5))}]",
                     "P (DeLong)": ("<.001" if pv < 0.001 else (f"{pv:.3f}" if pv < 0.01 else f"{pv:.2f}").replace("0.", ".", 1)),
                     "Delta AUC, mean (SD) over 5 splits": _pm((0.0 if abs(ds.mean()) < 0.0005 else ds.mean(), ds.std(ddof=1))),
                     "Splits favoring model": f"{int((ds > 0).sum())} of {len(ds)}"})
        plot.append(dict(model=BEST_NAME, comp=cname, delta=diff, lo=np.percentile(dd, 2.5), hi=np.percentile(dd, 97.5)))
    t = pd.DataFrame(rows)
    t.to_csv(out_path("inserts", "table_paired_delta_auc_full.csv"), index=False)
    pd.DataFrame(plot).to_csv(out_path("inserts", "fig_paired_data.csv"), index=False)
    return pd.DataFrame(plot)


def controls_table():
    rs = pd.read_csv(out_path("tables", "repeated_splits_mean_sd.csv"))
    per = pd.read_csv(out_path("tables", "paired_delta_auc_across_splits.csv"))
    order = [("", "Unchanged"), ("__edges_removed", "All edges removed"), ("__edges_shuffled", "Edges shuffled, star shape kept"),
             ("__edges_random", "Edges random, star shape removed"), ("__cross_encounter_edges", "Edges added between encounters"),
             ("__order_shuffled", "Encounter order shuffled"), ("__order_and_edges_random", "Random edges and encounter order shuffled")]
    rows, plot = [], []
    for m, mn in ((BEST_KEY, BEST_NAME),):
        for suf, lab in order:
            r = rs[(rs.model == m) & (rs.variant == "final" + suf)]
            if not len(r):
                continue
            r = r.iloc[0]
            dd = per[(per.reference == f"{m}/final") & (per.comparator == f"{m}/final{suf}")]
            rows.append({"Model": mn, "Graph input": lab, "AUC, mean (SD)": _pm((r.auc_mean, r.auc_sd)),
                         "AUPRC, mean (SD)": _pm((r.auprc_mean, r.auprc_sd)),
                         "AUC change versus unchanged, mean (SD)": "" if suf == "" else _pm((-dd.iloc[0].mean_delta_auc, dd.iloc[0].sd_delta_auc)),
                         "Splits with lower AUC than unchanged": "" if suf == "" else f"{int(dd.iloc[0].n_splits_ref_better)} of {int(dd.iloc[0].n_splits)}"})
            plot.append(dict(model=mn, label=lab, mean=r.auc_mean, sd=r.auc_sd))
    pd.DataFrame(rows).to_csv(out_path("inserts", "table_structure_controls_full.csv"), index=False)
    return pd.DataFrame(plot)


def subgroup_table(B):
    meta = patient_meta_frame().set_index("pid")
    cols = [(BEST_NAME, BEST_KEY, "final"), ("GradientBoost + codes", "gb", "tree_strict+codes__final")]
    d = {n: load_preds(m, v, SEED).set_index("pid") for n, m, v in cols}
    ids = d[BEST_NAME].index
    y = d[BEST_NAME].label.values
    m = meta.loc[ids]
    groups = [("C34", m.cls == "C34"), ("C43", m.cls == "C43"), ("C50", m.cls == "C50"),
              ("Age <= 67 years", m.age <= 67), ("Age > 67 years", m.age > 67), ("Age <= 61 years", m.age <= 61), ("Age > 61 years", m.age > 61)]
    rows = []
    for g, mask in groups:
        mk = np.asarray(mask)
        r = {"Subgroup": g, "n": int(mk.sum()), "Readmitted, n (%)": f"{int(y[mk].sum())} ({100 * y[mk].mean():.0f}%)"}
        for n, _, _ in cols:
            p = d[n].loc[ids, "prob"].values
            r[f"AUC [95% CI], {n}"] = fmt_ci(boot_ci(auc_fast, y[mk], p[mk], B))
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(out_path("inserts", "table4_subgroups_full.csv"), index=False)
    return t


def table5():
    f = out_path("tables", "context_k_final_per_split.csv")
    if not f.exists():
        return None
    d = pd.read_csv(f)
    rows = []
    for m, mn in ((BEST_KEY, BEST_NAME),):
        base = d[(d.model == m) & (d.k == 5)].set_index("split_seed").auc
        for k in range(1, 6):
            s = d[(d.model == m) & (d.k == k)].set_index("split_seed")
            delta = (s.auc - base.loc[s.index])
            rows.append({"Model": mn, "k": k, "Patients per split, mean": f"{s.n.mean():.0f}", "AUC, mean (SD)": _pm((s.auc.mean(), s.auc.std(ddof=1))),
                         "Accuracy, mean (SD)": _pm((s.accuracy.mean(), s.accuracy.std(ddof=1))), "F1, mean (SD)": _pm((s.f1.mean(), s.f1.std(ddof=1))),
                         "Predicted positive, mean": f"{s.pred_pos_rate.mean():.2f}", "Delta AUC versus k = 5, mean (SD)": _pm((delta.mean(), delta.std(ddof=1)))})
    t = pd.DataFrame(rows)
    t.to_csv(out_path("inserts", "table5_context_length_full.csv"), index=False)
    return t


def _style(ax):
    ax.set_facecolor("#fcfcfb")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_paired(plot):
    comps = ["GradientBoost", "GradientBoost + codes", "Logistic regression, coverage and intervals"]
    fig, ax = plt.subplots(figsize=(7.2, 2.6), dpi=300)
    fig.patch.set_facecolor("#fcfcfb")
    ys = np.arange(len(comps))[::-1]
    for j, (m, c) in enumerate(((BEST_NAME, BLUE),)):
        off = 0.0
        for yy, comp in zip(ys, comps):
            r = plot[(plot.model == m) & (plot.comp == comp)].iloc[0]
            ax.plot([r.lo, r.hi], [yy + off, yy + off], color=c, lw=2, solid_capstyle="round")
            ax.plot(r.delta, yy + off, "o", color=c, ms=7, mec="#fcfcfb", mew=1.5)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([c.replace("Logistic regression, coverage and intervals", "Logistic regression,\ncoverage and intervals") for c in comps], color=INK, fontsize=9)
    ax.set_xlabel("Difference in AUC (model minus comparator), 95% bootstrap interval", color=MUTED, fontsize=9)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out_path("inserts", "figure_paired_delta_auc.png"), facecolor=fig.get_facecolor())
    plt.close(fig)


def fig_controls(plot):
    plot = plot[plot.label != "Edges between encounters and encounter order shuffled"]
    labs = list(dict.fromkeys(plot.label))
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=300)
    fig.patch.set_facecolor("#fcfcfb")
    ys = np.arange(len(labs))[::-1]
    for j, (m, c) in enumerate(((BEST_NAME, BLUE),)):
        off = 0.0
        for yy, lab in zip(ys, labs):
            r = plot[(plot.model == m) & (plot.label == lab)]
            if not len(r):
                continue
            r = r.iloc[0]
            ax.plot([r["mean"] - r.sd, r["mean"] + r.sd], [yy + off, yy + off], color=c, lw=2, solid_capstyle="round")
            ax.plot(r["mean"], yy + off, "o", color=c, ms=7, mec="#fcfcfb", mew=1.5)
    ax.set_yticks(ys)
    ax.set_yticklabels([l.replace("Edges between encounters and encounter order shuffled", "Edges between encounters,\norder shuffled").replace("Random edges and encounter order shuffled", "Random edges,\norder shuffled") for l in labs], color=INK, fontsize=9)
    ax.set_xlabel("AUC, mean and standard deviation over five splits", color=MUTED, fontsize=9)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out_path("inserts", "figure_structure_controls.png"), facecolor=fig.get_facecolor())
    plt.close(fig)


def compact_tables():
    t2 = T_("table2_main_full.csv")
    t2c = t2[["Model", "AUC [95% CI]", "AUPRC [95% CI]", "AUC, mean (SD) over 5 splits"]].rename(columns={"AUC, mean (SD) over 5 splits": "AUC, mean (SD), five splits"})
    t2c.to_csv(out_path("inserts", "table2_main.csv"), index=False)
    pf = T_("table_paired_delta_auc_full.csv")
    keep = ["GradientBoost", "GradientBoost + codes", "Logistic regression, coverage and intervals", "Logistic regression, encounter and code counts"]
    rows = []
    for c in keep:
        x = pf[(pf.Model == BEST_NAME) & (pf.Comparator == c)].iloc[0]
        p = str(x["P (DeLong)"])
        ptxt = "P<.001" if p == "<.001" else "P=" + p
        rows.append({"Comparator": c, "Difference, primary split [95% CI]": x["Delta AUC, primary split [95% CI]"], "P": ptxt.replace("P=", "").replace("P<", "<"),
                     "Difference, five splits, mean (SD)": x["Delta AUC, mean (SD) over 5 splits"], f"Splits favoring {BEST_NAME}": x["Splits favoring model"].replace(" of ", "/")})
    pd.DataFrame(rows).to_csv(out_path("inserts", "table_paired_delta_auc.csv"), index=False)
    cf = T_("table_structure_controls_full.csv")
    labs = ["Unchanged", "All edges removed", "Edges shuffled, star shape kept", "Edges random, star shape removed", "Edges added between encounters", "Encounter order shuffled", "Random edges and encounter order shuffled"]
    rows = []
    for lab in labs:
        x = cf[(cf.Model == BEST_NAME) & (cf["Graph input"] == lab)].iloc[0]
        ch = x["AUC change versus unchanged, mean (SD)"]
        rows.append({"Graph input": lab, "AUC, mean (SD)": x["AUC, mean (SD)"], "Change in AUC, mean (SD)": "" if (isinstance(ch, float) and pd.isna(ch)) else ch})
    pd.DataFrame(rows).to_csv(out_path("inserts", "table_structure_controls.csv"), index=False)
    meta = patient_meta_frame().set_index("pid")
    d = load_preds(BEST_KEY, "final", SEED).set_index("pid")
    m = meta.loc[d.index]
    y, p = d.label.values.astype(int), d.prob.values
    corr = ((p >= 0.5).astype(int) == y).astype(int)
    groups = [("C34", m.cls == "C34"), ("C43", m.cls == "C43"), ("C50", m.cls == "C50"),
              ("Age <= 67 years", m.age <= 67), ("Age > 67 years", m.age > 67), ("Age <= 61 years", m.age <= 61), ("Age > 61 years", m.age > 61)]
    rng = np.random.default_rng(42)
    rows = []
    for g, mask in groups:
        idx = np.where(np.asarray(mask))[0]
        acc = [corr[rng.choice(idx, len(idx))].mean() for _ in range(5000)]
        a = boot_ci(auc_fast, y[idx], p[idx], 5000)
        rows.append({"Subgroup": g, "n (readmitted)": f"{len(idx)} ({int(y[idx].sum())})",
                     "Accuracy [95% CI]": f"{corr[idx].mean():.3f} [{np.percentile(acc, 2.5):.3f}-{np.percentile(acc, 97.5):.3f}]", "AUC [95% CI]": fmt_ci(a)})
    pd.DataFrame(rows).to_csv(out_path("inserts", "table4_subgroups.csv"), index=False)
    from scipy.stats import chi2_contingency, fisher_exact
    tab = pd.crosstab(m.cls.values, corr)
    chi2, pv, dof, _ = chi2_contingency(tab.values, correction=False)
    def fp(mask):
        mk = np.asarray(mask)
        t2 = np.array([[corr[mk].sum(), (1 - corr[mk]).sum()], [corr[~mk].sum(), (1 - corr[~mk]).sum()]])
        return float(fisher_exact(t2)[1])
    aucs = {g: float(auc_fast(y[np.asarray(mk)], p[np.asarray(mk)])) for g, mk in groups}
    json.dump(dict(chi2=float(chi2), dof=int(dof), p_diag=float(pv), p_age67=fp(m.age <= 67), p_age61=fp(m.age <= 61), auc=aucs),
              open(out_path("inserts", "subgroup_tests.json"), "w"), indent=1)
    f5 = out_path("inserts", "table5_context_length_full.csv")
    if f5.exists():
        t5 = pd.read_csv(f5)
        rows = []
        for k in range(1, 6):
            x = t5[(t5.Model == BEST_NAME) & (t5.k == k)].iloc[0]
            rows.append({"Encounters (k)": k, "AUC, mean (SD)": x["AUC, mean (SD)"], "F1, mean (SD)": x["F1, mean (SD)"]})
        pd.DataFrame(rows).to_csv(out_path("inserts", "table5_context_length.csv"), index=False)


def T_(n):
    return pd.read_csv(out_path("inserts", n))


def run(ctx=None, B=5000):
    t2 = table_main_and_appendix(B)
    pl = paired_table(B)
    fig_paired(pl)
    cp = controls_table()
    fig_controls(cp)
    subgroup_table(B)
    t5 = table5()
    compact_tables()
    print(t2.to_string(index=False))
    return t2
