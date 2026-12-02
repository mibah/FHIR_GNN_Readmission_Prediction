from __future__ import annotations

import json

import pandas as pd

from . import gin_core as G
from . import zoo
from .common import abspath, out_path, P, save_preds, auc_ap
from .exp_gnn_tuning import HID

SRC_DIR = "data/temporal_primary_case_control"
NEW_DIR = "data/review_late_codes_removed"
NEW_PKL = f"{NEW_DIR}/homo/tmp/batches_late_removed.pkl"
MODELS = ["gcn"]


def build_dir():
    src, dst = abspath(SRC_DIR), abspath(NEW_DIR)
    dst.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(src.glob("*.json")):
        d = json.load(open(f))
        ends = [pd.to_datetime(n["attributes"]["encounter_end"], utc=True, errors="coerce")
                for n in d["nodes"] if str(n.get("key", "")).startswith("Encounter:") and n["attributes"].get("encounter_end")]
        ends = [e for e in ends if pd.notna(e)]
        drop = set()
        if ends:
            idx = max(ends).normalize()
            for n in d["nodes"]:
                if str(n.get("key", "")).startswith("Condition:") and n["attributes"].get("time"):
                    t = pd.to_datetime(n["attributes"]["time"], utc=True, errors="coerce")
                    if pd.notna(t) and t.normalize() > idx:
                        drop.add(n["key"])
        d["nodes"] = [n for n in d["nodes"] if n["key"] not in drop]
        d["edges"] = [e for e in d["edges"] if e["source"] not in drop and e["target"] not in drop]
        json.dump(d, open(dst / f.name, "w"))
        rows.append(dict(file=f.name, n_removed=len(drop)))
    pd.DataFrame(rows).to_csv(out_path("tables", "late_codes_removed_per_patient.csv"), index=False)
    print(f"[late_codes] wrote {len(rows)} graphs, removed {sum(r['n_removed'] for r in rows)} Condition nodes", flush=True)


def build_batches():
    G.runner()
    from src.configurations.hetero_graph_config import hetero_graph_config
    from utils.data_loader import data_loader
    _, icd_codes = hetero_graph_config().get_labels("readmission")
    emb = {"Procedure": str(abspath("embeddings/ops2023_embeddings_50.pkl")),
           "Condition": str(abspath("embeddings/icd_embeddings_50.pkl")),
           "ATC": str(abspath("embeddings/atc_embeddings_50.pkl"))}
    (abspath(NEW_DIR) / "homo" / "tmp").mkdir(parents=True, exist_ok=True)
    data_loader().load_homo_batch_from_json(
        directory_path=str(abspath(NEW_DIR)), batch_size=100, label_codes=icd_codes, num_features=50,
        temp_file_path=str(abspath(NEW_PKL)), refresh_graph=True, with_features=True, super_node=True, embedding_path=emb,
        embedding_type="bfarm", graph_label_key="readmission", context_drop=["readmission"])


def run(ctx=None):
    build_dir()
    build_batches()
    zoo.PKL[("homo", "late_removed")] = NEW_PKL
    g = pd.read_csv(out_path("tables", "tuning_search_gnn.csv"))
    ref = pd.read_csv(out_path("tables", "final_gnn_runs.csv"))
    rows = []
    for name in MODELS:
        sel = g[g.model == name].sort_values("val_auc", ascending=False).iloc[0]
        for seed in P("split_seeds"):
            res = zoo.train(name, "late_removed", seed=seed, kw_over={HID[name]: int(sel.hidden_channels)}, lr=float(sel.learning_rate))
            df = res["test"].copy()
            df["split"] = "test"
            save_preds(name, "late_removed", seed, df)
            va, te = auc_ap(res["val"].label, res["val"].prob)[0], auc_ap(df.label, df.prob)[0]
            r = ref[(ref.model == name) & (ref.split_seed == seed)].iloc[0]
            rows.append(dict(model=name, split_seed=seed, val_auc_late_removed=va, test_auc_late_removed=te,
                             test_auc_reference=r.test_auc, delta=te - r.test_auc))
            print(f"[late_codes] {name} split {seed}: test {te:.4f} (reference {r.test_auc:.4f})", flush=True)
        pd.DataFrame(rows).to_csv(out_path("tables", "late_codes_ablation.csv"), index=False)
