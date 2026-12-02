import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

OUT = "review_outputs/extra"
DATA = "data/results_top3_case_control_PRIMARY_CASE_CONTROL"
PRED = "review_outputs/predictions"
SPLITS = [42, 43, 44, 45, 46]

os.makedirs(OUT, exist_ok=True)


def graph_attrs(folder):
    out = {}
    for f in glob.glob(f"{DATA}/{folder}/*.json"):
        pid = os.path.basename(f).split("_")[1]
        out[pid] = json.load(open(f))["attributes"]
    return out


def boot_ci(y, p, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) > 1:
            v.append(roc_auc_score(y[i], p[i]))
    return np.percentile(v, [2.5, 97.5])


def A_lace_inpatient():
    attrs = graph_attrs("dataset_filtered")
    cls = {k: a["stay"]["encounter_type"] for k, a in attrs.items()}
    models = {"LACE": "lace__score", "GCN-GRU": "gcn__final",
              "GradientBoost (no codes)": "gb__tree_strict__final"}
    rows, unmapped = [], {}
    for name, pref in models.items():
        for s in SPLITS:
            x = pd.read_csv(f"{PRED}/{pref}__split{s}.csv")
            x["pid_num"] = x.pid.astype(str).str.extract(r"(\d+)$")[0]
            x["cls"] = x.pid_num.map(cls)
            unmapped[s] = x[x.cls.isna()].pid.tolist()
            i = x[x.cls == "IMP"]
            lo, hi = boot_ci(i.label, i.prob) if s == 42 else (np.nan, np.nan)
            rows.append(dict(model=name, split=s, n_test=len(x), n_unmapped=int(x.cls.isna().sum()),
                             n_imp=len(i), n_imp_pos=int(i.label.sum()),
                             auc_all=roc_auc_score(x.label, x.prob),
                             auc_imp=roc_auc_score(i.label, i.prob), ci_lo_split42=lo, ci_hi_split42=hi))
    d = pd.DataFrame(rows)
    d.to_csv(f"{OUT}/A_lace_inpatient_index.csv", index=False)
    g = d.groupby("model", sort=False).agg(auc_all_mean=("auc_all", "mean"), auc_all_sd=("auc_all", "std"),
                                           auc_imp_mean=("auc_imp", "mean"), auc_imp_sd=("auc_imp", "std"),
                                           n_imp_mean=("n_imp", "mean"))
    s42 = d[d.split == 42].set_index("model")
    t = ["Mean (SD) over splits 42 to 46; test patients with inpatient (IMP) index encounter.\n",
         "| model | AUC all | AUC IMP index | n IMP per split | AUC IMP split 42 (95% bootstrap CI, 2,000 resamples) |",
         "|---|---|---|---|---|"]
    for m, r in g.iterrows():
        a = s42.loc[m]
        t.append(f"| {m} | {r.auc_all_mean:.3f} ({r.auc_all_sd:.3f}) | {r.auc_imp_mean:.3f} ({r.auc_imp_sd:.3f}) | "
                 f"{r.n_imp_mean:.0f} | {a.auc_imp:.3f} ({a.ci_lo_split42:.3f} to {a.ci_hi_split42:.3f}) |")
    t.append(f"\nTest patients whose graph file has no stay.encounter_type (all test patients have a graph file; these are excluded from the IMP subset): "
             + ", ".join(f"split {s}: {len(v)}" for s, v in unmapped.items()) + ".")
    print("\n".join(t))


def B_validation_selection():
    t = pd.read_csv("review_outputs/tables/final_gnn_runs.csv")
    g = t.groupby("model").agg(val_auc_mean=("val_auc", "mean"), val_auc_sd=("val_auc", "std"),
                               test_auc_mean=("test_auc", "mean"), n_splits=("split_seed", "nunique"),
                               n_configs=("configuration", "nunique")).sort_values("val_auc_mean", ascending=False)
    g.to_csv(f"{OUT}/B_mean_validation_auc.csv")
    lines = ["Model order by mean validation AUC over five splits (rows are *-GRU models).\n",
             "| model | mean val AUC (SD) | mean test AUC | distinct configurations used over splits |", "|---|---|---|---|"]
    for m, r in g.iterrows():
        lines.append(f"| {m} | {r.val_auc_mean:.4f} ({r.val_auc_sd:.4f}) | {r.test_auc_mean:.4f} | {int(r.n_configs)} |")
    print("\n".join(lines))


def H_input_timing():
    rows = []
    for f in glob.glob(f"{DATA}/dataset_filtered/*.json"):
        d = json.load(open(f))
        a = d["attributes"]
        ends, starts, nodes = [], [], []
        for n in d["nodes"]:
            at = n.get("attributes", {})
            typ = str(n.get("key", "")).split(":")[0]
            if typ == "Encounter":
                if at.get("encounter_end"):
                    ends.append(pd.to_datetime(at["encounter_end"], utc=True, errors="coerce"))
                    starts.append(pd.to_datetime(at.get("encounter_start"), utc=True, errors="coerce"))
            elif at.get("time"):
                nodes.append((typ, pd.to_datetime(at["time"], utc=True, errors="coerce")))
        if not ends:
            continue
        idx = max(ends)
        late = [t for t, ts in nodes if pd.notna(ts) and ts.normalize() > idx.normalize()]
        rows.append(dict(pid=os.path.basename(f).split("_")[1], label=a.get("readmission"),
                         n_dated_nodes=len(nodes), n_cond=sum(1 for t, _ in nodes if t == "Condition"), n_late=len(late),
                         n_late_encounters=sum(1 for st in starts if pd.notna(st) and st > idx),
                         **{f"late_{t}": late.count(t) for t in ("Condition", "Procedure", "Observation", "DiagnosticReport", "MedicationRequest")}))
    d = pd.DataFrame(rows)
    d.to_csv(f"{OUT}/H_nodes_dated_after_index_end.csv", index=False)
    t = [f"{len(d)} patients. Index end = latest encounter_end among Encounter nodes of the graph file; node date = attributes.time (day resolution); "
         "a node is late if its date is after the index end date.\n",
         "| group | patients | with at least one late node | share | nodes late / dated nodes |", "|---|---|---|---|---|"]
    for lab, g in d.groupby("label"):
        t.append(f"| readmission={lab} | {len(g)} | {int((g.n_late > 0).sum())} | {(g.n_late > 0).mean() * 100:.1f}% | {int(g.n_late.sum())} / {int(g.n_dated_nodes.sum())} |")
    t.append(f"\nCondition nodes: {int(d.late_Condition.sum())} of {int(d.n_cond.sum())} dated Condition nodes ({d.late_Condition.sum() / d.n_cond.sum() * 100:.1f}%) are dated after the index end.")
    t.append(f"\nLate nodes by type (all patients): " + ", ".join(f"{c[5:]}: {int(d[c].sum())}" for c in d.columns if c.startswith("late_")) + ".")
    print("\n".join(t))


def O_auc_by_encounter_count():
    n_enc = {}
    for f in glob.glob("data/temporal_primary_case_control/*.json"):
        d = json.load(open(f))
        n_enc[os.path.basename(f).split("_")[1]] = min(5, sum(1 for n in d["nodes"] if str(n.get("key", "")).startswith("Encounter:")))
    rows = []
    for sp in SPLITS:
        x = pd.read_csv(f"{PRED}/gcn__final__split{sp}.csv")
        x["k"] = x.pid.astype(str).str.extract(r"(\d+)$")[0].map(n_enc)
        for k, g in x.groupby("k"):
            if g.label.nunique() == 2:
                rows.append(dict(split=sp, n_enc=int(k), n=len(g), n_pos=int(g.label.sum()), auc=roc_auc_score(g.label, g.prob)))
        rows.append(dict(split=sp, n_enc=-1, n=len(x), n_pos=int(x.label.sum()), auc=roc_auc_score(x.label, x.prob)))
    d = pd.DataFrame(rows)
    d.to_csv(f"{OUT}/O_auc_by_encounter_count.csv", index=False)
    g = d.groupby("n_enc").agg(n=("n", "mean"), pos=("n_pos", "mean"), auc=("auc", "mean"), sd=("auc", "std"), splits=("split", "nunique"))
    t = ["GCN-GRU test predictions (five splits), AUC within patients that have the same number of input encounters (1 to 5; mean over splits, SD).\n",
         "| encounters in input | test patients per split | readmitted per split | AUC (SD) |", "|---|---|---|---|"]
    for k, r in g.iterrows():
        t.append(f"| {'all' if k == -1 else k} | {r.n:.0f} | {r.pos:.0f} | {r.auc:.3f} ({r.sd:.3f}) |")
    t.append("\nWithin a fixed number of encounters the readmission share and the AUC show how much of the discrimination remains once the amount of recorded contact is held constant.")
    print("\n".join(t))


def Q_validation_overlap():
    import glob
    sys_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    from review.common import load_batches, split_pids
    b = load_batches()
    sp = {s: split_pids(b, s) for s in SPLITS}
    val42 = set(sp[42]["val"])
    ov = []
    for s in SPLITS[1:]:
        te = set(sp[s]["test"])
        ov.append(dict(split=s, n_test=len(te), n_in_val42=len(te & val42), n_in_train42=len(te & set(sp[42]["train"])),
                       n_test_clean=len(te - val42)))
    ov = pd.DataFrame(ov)
    ov.to_csv(f"{OUT}/Q_validation_overlap_counts.csv", index=False)
    models = {}
    for f in sorted(glob.glob(f"{PRED}/*__split42.csv")):
        name = os.path.basename(f)[:-len("__split42.csv")]
        if name.endswith("__final") or name == "lace__score":
            models[name] = name
    rows, ci = [], []
    rng = np.random.default_rng(0)
    for name in models:
        full, clean = {}, {}
        for s in SPLITS:
            d = pd.read_csv(f"{PRED}/{name}__split{s}.csv")
            full[s] = roc_auc_score(d.label, d.prob)
            dd = d[~d.pid.isin(val42)] if s != 42 else d
            clean[s] = roc_auc_score(dd.label, dd.prob)
        r = dict(model=name)
        for s in SPLITS:
            r[f"full_{s}"] = full[s]
            r[f"clean_{s}"] = clean[s]
        r["mean_full"] = np.mean(list(full.values()))
        r["mean_clean"] = np.mean(list(clean.values()))
        r["diff"] = r["mean_clean"] - r["mean_full"]
        r["mean_full_43_46"] = np.mean([full[s] for s in SPLITS[1:]])
        r["mean_clean_43_46"] = np.mean([clean[s] for s in SPLITS[1:]])
        rows.append(r)
    R = pd.DataFrame(rows).sort_values("mean_full", ascending=False)
    R.to_csv(f"{OUT}/Q_validation_overlap_auc.csv", index=False)
    t = ["Selection of the learning rate and hidden size (GNNs) and of the tree settings used only the validation labels of the primary split (seed 42). "
         "In splits 43 to 46 the test patients that were in the validation set of split 42 were removed; split 42 is unchanged. "
         "Stored test predictions of the final configuration are used, nothing is retrained.\n",
         "| split | test patients | in validation set of split 42 | in training set of split 42 | remaining |", "|---|---|---|---|---|"]
    for _, x in ov.iterrows():
        t.append(f"| {int(x.split)} | {int(x.n_test)} | {int(x.n_in_val42)} | {int(x.n_in_train42)} | {int(x.n_test_clean)} |")
    t += ["\nTest AUC per model, mean over the five splits, with all test patients and with the overlap removed.\n",
          "| model | mean AUC all | mean AUC overlap removed | difference | mean splits 43-46 all | mean splits 43-46 removed |", "|---|---|---|---|---|---|"]
    for _, x in R.iterrows():
        t.append(f"| {x.model} | {x.mean_full:.4f} | {x.mean_clean:.4f} | {x['diff']:+.4f} | {x.mean_full_43_46:.4f} | {x.mean_clean_43_46:.4f} |")
    t.append(f"\nRank order of the models by mean AUC is {'unchanged' if list(R.sort_values('mean_full', ascending=False).model) == list(R.sort_values('mean_clean', ascending=False).model) else 'changed'}. "
             "Per-split values are in the CSV.")
    print("\n".join(t))


def S_planned_readmissions():
    D = f"{OUT}/at5/"
    p1, p2, p3 = (glob.glob(D + f"teil{k}*") for k in (1, 2, 3))
    if not (p1 and p2 and p3):
        return
    t1, t2, t3 = pd.read_csv(p1[0]), pd.read_csv(p2[0]), pd.read_csv(p3[0])
    e = t1.drop_duplicates(["patient_id", "encounter_id", "class_code"]).drop_duplicates("encounter_id").copy()
    assert len(e) == 2812 and e.patient_id.nunique() == 2812
    e["days"] = (pd.to_datetime(e.encounter_end.str[:19]) - pd.to_datetime(e.encounter_start.str[:19])).dt.total_seconds() / 86400
    t3 = t3.assign(c=t3.code.astype(str))
    t3["chemo"] = t3.c.str.startswith("8-54")
    t3["radio"] = t3.c.str.startswith("8-52")
    g = t3.groupby("encounter_id")[["chemo", "radio"]].any()
    e = e.merge(g, left_on="encounter_id", right_index=True, how="left")
    e[["chemo", "radio"]] = e[["chemo", "radio"]].fillna(False).astype(bool)
    e["planned_ops"] = e.chemo | e.radio
    e["cls"] = e.class_display.map({"ambulatory": "ambulatory", "inpatient encounter": "inpatient", "emergency": "emergency"}).fillna("other (home health)")
    e.to_csv(f"{OUT}/S_readmission_contacts_classified.csv", index=False)
    n = len(e)
    tab = e.groupby("cls").agg(n=("cls", "size"), days_median=("days", "median"), q1=("days", lambda x: x.quantile(.25)), q3=("days", lambda x: x.quantile(.75)),
                               chemo=("chemo", "sum"), radio=("radio", "sum"), planned_ops=("planned_ops", "sum"))
    t = [f"Query results for the {n} readmitting contacts of the 2,812 cases (one contact per case). Admit source is empty for all contacts "
         f"({int(t2.admit_source_text.notna().sum())} filled). Planned-likely = at least one OPS code 8-54 (chemotherapy) or 8-52 (radiotherapy) at the readmitting contact; "
         "the OPS rows were available for " + f"{t3.encounter_id.nunique()} of {n} contacts.\n",
         "| class of the readmitting contact | n (%) | duration in days, median (IQR) | OPS 8-54 | OPS 8-52 | OPS 8-54 or 8-52 |", "|---|---|---|---|---|---|"]
    for k, r in tab.sort_values("n", ascending=False).iterrows():
        t.append(f"| {k} | {int(r.n)} ({r.n / n * 100:.1f}%) | {r.days_median:.1f} ({r.q1:.1f} to {r.q3:.1f}) | {int(r.chemo)} | {int(r.radio)} | {int(r.planned_ops)} ({r.planned_ops / r.n * 100:.1f}%) |")
    t.append(f"| all | {n} (100%) | {e.days.median():.1f} ({e.days.quantile(.25):.1f} to {e.days.quantile(.75):.1f}) | {int(e.chemo.sum())} | {int(e.radio.sum())} | {int(e.planned_ops.sum())} ({e.planned_ops.mean() * 100:.1f}%) |")
    subsets = {
        "all cases (reference)": lambda r: True,
        "without cases with OPS 8-54 or 8-52 at the readmitting contact": lambda r: not r.planned_ops,
        "inpatient or emergency contacts without OPS 8-54 or 8-52": lambda r: r.cls in ("inpatient", "emergency") and not r.planned_ops,
        "inpatient contacts only": lambda r: r.cls == "inpatient",
        "emergency contacts only": lambda r: r.cls == "emergency",
        "ambulatory contacts only": lambda r: r.cls == "ambulatory",
    }
    flag = {sid: {int(r.patient_id) for r in e.itertuples() if fn(r)} for sid, fn in subsets.items()}
    names = ["gat__final", "gcn__final", "rgcn__final", "gb__tree_strict+codes__final", "mlp__final", "lace__score"]
    rows = []
    for name in names:
        for sid in subsets:
            per = []
            ncase = []
            for sp in SPLITS:
                d = pd.read_csv(f"{PRED}/{name}__split{sp}.csv")
                d["n"] = d.pid.astype(str).str.extract(r"(\d+)$")[0].astype(int)
                keep = (d.label == 0) | d.n.isin(flag[sid])
                dd = d[keep]
                per.append(roc_auc_score(dd.label, dd.prob))
                ncase.append(int(dd.label.sum()))
            rows.append(dict(model=name, subset=sid, auc_mean=np.mean(per), auc_sd=np.std(per, ddof=1), auc_42=per[0], cases_mean=np.mean(ncase), cases_42=ncase[0]))
    R = pd.DataFrame(rows)
    R.to_csv(f"{OUT}/S_planned_sensitivity_auc.csv", index=False)
    t += ["\nTest AUC of the stored final predictions when only the listed cases and all controls of each test set are kept. Mean (SD) over the five splits; the number of cases is the mean per test set.\n",
          "| cases kept | cases per test set | GAT-GRU | GCN | RGCN | GradientBoost + codes | MLP | LACE |", "|---|---|---|---|---|---|---|---|"]
    for sid in subsets:
        x = R[R.subset == sid].set_index("model")
        t.append(f"| {sid} | {x.loc['gat__final', 'cases_mean']:.0f} | " + " | ".join(f"{x.loc[m, 'auc_mean']:.3f} ({x.loc[m, 'auc_sd']:.3f})" for m in names) + " |")
    print("\n".join(t))


def G_encounter_classes():
    from review.common import load_patients, window
    pats = load_patients()
    rows = []
    for lab in (1, 0):
        sub = [p for p in pats if p["label"] == lab]
        allc = pd.Series([e["code"] for p in sub for e in window(p)]).fillna("None").value_counts()
        last = pd.Series([p["encs"][-1]["code"] for p in sub if p["encs"]]).fillna("None").value_counts()
        for c in sorted(set(allc.index) | set(last.index)):
            rows.append(dict(group="positive" if lab else "control", encounter_class=c, n_in_input_window=int(allc.get(c, 0)),
                             n_as_index_encounter=int(last.get(c, 0)), pct_index=100 * last.get(c, 0) / max(last.sum(), 1)))
    et = pd.DataFrame(rows)
    et.to_csv(f"{OUT}/encounter_types.csv", index=False)
    print(et.to_string(index=False))


def T_tuning_effect():
    st = pd.read_csv("review_outputs/tables/search_trees.csv")
    d_trees = []
    for k, x in st.groupby(["model", "feature_set"]):
        sel = x.sort_values("val_auc", ascending=False).iloc[0]
        d_trees.append(float(sel.test_auc) - float(x[x.configuration == "default"].iloc[0].test_auc))
    gs = pd.read_csv("review_outputs/tables/tuning_search_gnn.csv")
    d_gnn = []
    for m, x in gs.groupby("model"):
        sel = x.sort_values("val_auc", ascending=False).iloc[0]
        d_gnn.append(float(sel.test_auc) - float(x[x.configuration == "default"].iloc[0].test_auc))
    rs = pd.read_csv("review_outputs/tables/repeated_splits_mean_sd.csv")
    g = rs[(rs.variant == "final") & rs.model.isin(["gin", "gcn", "gat", "sage", "mlp", "rgcn", "hgt", "hgcn"])]
    out = pd.DataFrame([dict(quantity="change in test AUC by tuning, tabular and regression models, min to max", low=min(d_trees), high=max(d_trees)),
                        dict(quantity="change in test AUC by tuning, graph models, min to max", low=min(d_gnn), high=max(d_gnn)),
                        dict(quantity="SD of the AUC between splits, graph models, min to max", low=float(g.auc_sd.min()), high=float(g.auc_sd.max()))])
    out.to_csv(f"{OUT}/tuning_effect_and_split_sd.csv", index=False)
    print(out.round(3).to_string(index=False))


def run(ctx=None):
    T_tuning_effect()
    G_encounter_classes()
    A_lace_inpatient()
    B_validation_selection()
    H_input_timing()
    O_auc_by_encounter_count()
    Q_validation_overlap()
    S_planned_readmissions()
