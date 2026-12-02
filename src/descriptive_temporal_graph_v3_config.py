from __future__ import annotations

import json
import math
import re
import warnings
from collections import Counter, defaultdict
from datetime import datetime, date
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from scipy.stats import ks_2samp, pointbiserialr

warnings.filterwarnings("ignore")

RUN_MODE = "figure6_recurrence"

COMMON_PARAMS = {
    "data_dir": "data/temporal_primary_case_control",
    "outdir": ".",
    "include_observation_nodes": False,

    "raw_output": "figure6_temporal_graph_raw_features.csv",
    "plot_output": "figure6_temporal_graph_distributions.pdf",
    "correlation_output": "figure6_temporal_graph_correlation.pdf",
    "summary_output": "figure6_temporal_graph_feature_summary.csv",
    "pointbiserial_output": "figure6_temporal_graph_pointbiserial.csv",
    "ks_output": "figure6_temporal_graph_ks.csv",
}

PRESETS = {
    "figure6_recurrence": {**COMMON_PARAMS, "temporal_features": "recurrence"},
    "figure6_jaccard": {**COMMON_PARAMS, "temporal_features": "jaccard"},
    "figure6_both": {**COMMON_PARAMS, "temporal_features": "both"},
}

def resolve_params(run_mode: str) -> dict:
    if run_mode not in PRESETS:
        raise ValueError(f"RUN_MODE must be one of {list(PRESETS)}, got: {run_mode!r}")
    return dict(PRESETS[run_mode])

DATA_DIR = Path("data/temporal_filtered")
SEMANTIC_TYPES = {"Encounter", "Condition", "Procedure"}
MISSING_SENTINELS = {-1, -1.0, "-1", "-1.0", "", "None", "none", "nan", "NaN", None}


def _as_float(value: Any) -> float:
    if value in MISSING_SENTINELS:
        return np.nan
    try:
        val = float(value)
    except Exception:
        return np.nan
    if math.isnan(val) or val == -1.0:
        return np.nan
    return val


def _parse_date(value: Any) -> Optional[datetime]:
    if value in MISSING_SENTINELS:
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime.combine(value, datetime.min.time())
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value:
        return None
    for candidate in (value, value.replace("Z", "+00:00")):
        try:
            return datetime.fromisoformat(candidate)
        except Exception:
            pass
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d.%m.%Y", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(value, fmt)
        except Exception:
            pass
    return None


def _get_nested(obj: Any, paths: Iterable[Tuple[str, ...]]) -> Any:
    for path in paths:
        cur = obj
        ok = True
        for part in path:
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                ok = False
                break
        if ok:
            return cur
    return None


def _node_key(node: Dict[str, Any], fallback: str = "") -> str:
    for k in ("key", "id", "node_id", "reference", "resource_id"):
        if k in node and node[k] is not None:
            return str(node[k])
    return fallback


def _infer_node_type(node: Dict[str, Any], key: str = "") -> str:
    for k in ("node_type", "type", "resourceType", "resource_type", "label"):
        if k in node and node[k] is not None:
            val = node[k]
            if isinstance(val, str):
                return val.split(":", 1)[0]
    key = key or _node_key(node)
    if ":" in key:
        return key.split(":", 1)[0]
    if "/" in key:
        return key.split("/", 1)[0]
    m = re.match(r"([A-Za-z]+)", key)
    return m.group(1) if m else "Unknown"


def _flatten_nodes(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw_nodes = data.get("nodes", [])
    out: List[Dict[str, Any]] = []
    if isinstance(raw_nodes, list):
        for i, node in enumerate(raw_nodes):
            if not isinstance(node, dict):
                node = {"value": node}
            node = dict(node)
            key = _node_key(node, fallback=f"node_{i}")
            node["_key"] = key
            node["_type"] = _infer_node_type(node, key)
            out.append(node)
        return out

    if isinstance(raw_nodes, dict):
        for group_type, group in raw_nodes.items():
            if isinstance(group, dict):
                iterator = group.items()
            elif isinstance(group, list):
                iterator = enumerate(group)
            else:
                continue
            for raw_key, node in iterator:
                if not isinstance(node, dict):
                    node = {"value": node}
                node = dict(node)
                key = _node_key(node, fallback=str(raw_key))
                if not key.startswith(str(group_type)) and ":" not in key:
                    key = f"{group_type}:{key}"
                node["_key"] = key
                node["_type"] = str(group_type)
                out.append(node)
    return out


def _flatten_edges(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    raw_edges = data.get("edges", [])
    if isinstance(raw_edges, list):
        return [e for e in raw_edges if isinstance(e, dict)]
    if isinstance(raw_edges, dict):
        edges: List[Dict[str, Any]] = []
        for _, group in raw_edges.items():
            if isinstance(group, list):
                edges.extend([e for e in group if isinstance(e, dict)])
        return edges
    return []


def _edge_source_target(edge: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    source = edge.get("source", edge.get("src", edge.get("from")))
    target = edge.get("target", edge.get("dst", edge.get("to")))
    return (str(source) if source is not None else None, str(target) if target is not None else None)


def _normalize_label(value: Any) -> str:
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if value is None:
        return "Unknown"
    s = str(value).strip().lower()
    if s in {"1", "yes", "true", "y", "readmitted"}:
        return "Yes"
    if s in {"0", "no", "false", "n", "not_readmitted", "non-readmitted"}:
        return "No"
    return str(value).strip().capitalize() if str(value).strip() else "Unknown"


def _binary_readmission(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().map({"yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0})


def _encounter_date(node: Dict[str, Any]) -> Optional[datetime]:
    value = _get_nested(
        node,
        [
            ("period", "start"),
            ("resource", "period", "start"),
            ("attributes", "period", "start"),
            ("start",),
            ("start_date",),
            ("date",),
            ("timestamp",),
            ("admit_time",),
            ("admission_date",),
        ],
    )
    return _parse_date(value)


def _short_id(key: str, expected_type: Optional[str] = None) -> str:
    if expected_type and key.startswith(f"{expected_type}:"):
        return key.split(":", 1)[1]
    if ":" in key:
        return key.split(":", 1)[1]
    if "/" in key:
        return key.split("/", 1)[1]
    return key


def _extract_code(node: Dict[str, Any]) -> str:
    for path in [
        ("code",),
        ("icd_code",),
        ("ops_code",),
        ("concept_code",),
        ("resource", "code", "coding", 0, "code"),
        ("attributes", "code"),
        ("attributes", "icd_code"),
        ("attributes", "ops_code"),
    ]:
        cur: Any = node
        ok = True
        for part in path:
            if isinstance(part, int):
                if isinstance(cur, list) and len(cur) > part:
                    cur = cur[part]
                else:
                    ok = False
                    break
            else:
                if isinstance(cur, dict) and part in cur:
                    cur = cur[part]
                else:
                    ok = False
                    break
        if ok and cur not in MISSING_SENTINELS:
            return str(cur)

    key = str(node.get("_key", ""))
    return _short_id(key)


def _build_encounter_context(nodes: List[Dict[str, Any]]) -> Tuple[List[str], Dict[str, Optional[datetime]], Dict[str, int]]:
    encounter_nodes = [n for n in nodes if n.get("_type") == "Encounter" or str(n.get("_key", "")).startswith("Encounter")]
    encounter_ids: List[str] = []
    encounter_dates: Dict[str, Optional[datetime]] = {}
    for idx, node in enumerate(encounter_nodes):
        key = node.get("_key", f"Encounter:{idx}")
        short = _short_id(key, "Encounter")
        encounter_ids.append(short)
        encounter_dates[short] = _encounter_date(node)

    ordered = sorted(
        encounter_ids,
        key=lambda eid: (
            encounter_dates.get(eid) is None,
            encounter_dates.get(eid) or datetime.min,
            encounter_ids.index(eid),
        ),
    )
    encounter_order = {eid: i for i, eid in enumerate(ordered)}
    return encounter_ids, encounter_dates, encounter_order


def _node_to_encounter_from_attrs(node: Dict[str, Any]) -> Optional[str]:
    value = _get_nested(
        node,
        [
            ("encounter",),
            ("encounter_id",),
            ("encounter_reference",),
            ("resource", "encounter", "reference"),
            ("attributes", "encounter"),
            ("attributes", "encounter_id"),
        ],
    )
    if value is None:
        return None
    s = str(value)
    return _short_id(s, "Encounter")


def _build_code_sets_by_encounter(nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]]) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]]]:
    key_to_node = {n.get("_key"): n for n in nodes}
    key_to_type = {n.get("_key"): n.get("_type") for n in nodes}

    condition_by_enc: Dict[str, Set[str]] = defaultdict(set)
    procedure_by_enc: Dict[str, Set[str]] = defaultdict(set)

    for node in nodes:
        ntype = str(node.get("_type", ""))
        if ntype not in {"Condition", "Procedure"}:
            continue
        enc = _node_to_encounter_from_attrs(node)
        if not enc:
            continue
        code = _extract_code(node)
        if ntype == "Condition":
            condition_by_enc[enc].add(code)
        else:
            procedure_by_enc[enc].add(code)

    for edge in edges:
        source, target = _edge_source_target(edge)
        if not source or not target:
            continue
        s_type = key_to_type.get(source, source.split(":", 1)[0] if ":" in source else "")
        t_type = key_to_type.get(target, target.split(":", 1)[0] if ":" in target else "")

        if s_type in {"Condition", "Procedure"} and t_type == "Encounter":
            clinical_node = key_to_node.get(source, {"_key": source, "_type": s_type})
            enc = _short_id(target, "Encounter")
            code = _extract_code(clinical_node)
            if s_type == "Condition":
                condition_by_enc[enc].add(code)
            else:
                procedure_by_enc[enc].add(code)
        elif t_type in {"Condition", "Procedure"} and s_type == "Encounter":
            clinical_node = key_to_node.get(target, {"_key": target, "_type": t_type})
            enc = _short_id(source, "Encounter")
            code = _extract_code(clinical_node)
            if t_type == "Condition":
                condition_by_enc[enc].add(code)
            else:
                procedure_by_enc[enc].add(code)

    return condition_by_enc, procedure_by_enc


def _recurrence_ratio(code_sets_by_encounter: Dict[str, Set[str]]) -> float:
    counter: Counter = Counter()
    for code_set in code_sets_by_encounter.values():
        for code in code_set:
            counter[code] += 1
    if not counter:
        return np.nan
    recurring = sum(1 for _, count in counter.items() if count >= 2)
    return recurring / len(counter)


def _mean_consecutive_jaccard(code_sets_by_encounter: Dict[str, Set[str]], encounter_order: Dict[str, int]) -> float:
    ordered = sorted([eid for eid in encounter_order], key=lambda eid: encounter_order[eid])
    values: List[float] = []
    for prev, curr in zip(ordered[:-1], ordered[1:]):
        a = code_sets_by_encounter.get(prev, set())
        b = code_sets_by_encounter.get(curr, set())
        union = a | b
        if not union:
            continue
        values.append(len(a & b) / len(union))
    return float(np.mean(values)) if values else np.nan


def _semantic_subgraph(nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]], include_observation_nodes: bool = False) -> nx.DiGraph:
    allowed = set(SEMANTIC_TYPES)
    if include_observation_nodes:
        allowed |= {"ObservationLabor", "ObservationVitals"}

    key_to_type = {n.get("_key"): n.get("_type") for n in nodes}
    allowed_keys = {n.get("_key") for n in nodes if n.get("_type") in allowed}

    graph = nx.DiGraph()
    for key in allowed_keys:
        if key:
            graph.add_node(key)

    for edge in edges:
        source, target = _edge_source_target(edge)
        if source in allowed_keys and target in allowed_keys:
            graph.add_edge(source, target)
    return graph


def extract_graph_features(file_path: Path, include_observation_nodes: bool = False) -> Dict[str, Any]:
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    attributes = data.get("attributes", {}) if isinstance(data.get("attributes", {}), dict) else {}
    nodes = _flatten_nodes(data)
    edges = _flatten_edges(data)
    encounter_ids, _, encounter_order = _build_encounter_context(nodes)
    condition_by_enc, procedure_by_enc = _build_code_sets_by_encounter(nodes, edges)

    graph = _semantic_subgraph(nodes, edges, include_observation_nodes=include_observation_nodes)
    num_nodes = graph.number_of_nodes()
    num_edges = graph.number_of_edges()

    encounter_count = len(encounter_ids)
    total_condition_assignments = sum(len(s) for s in condition_by_enc.values())
    total_procedure_assignments = sum(len(s) for s in procedure_by_enc.values())

    row = {
        "patient_reference": attributes.get("patient_reference", file_path.stem),
        "readmission": _normalize_label(attributes.get("readmission", attributes.get("label", "Unknown"))),
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "avg_degree": (sum(dict(graph.degree()).values()) / num_nodes) if num_nodes > 0 else 0.0,
        "density": nx.density(graph) if num_nodes > 1 else 0.0,
        "encounter_count_last5": encounter_count,
        "mean_conditions_per_encounter": total_condition_assignments / encounter_count if encounter_count else np.nan,
        "mean_procedures_per_encounter": total_procedure_assignments / encounter_count if encounter_count else np.nan,
        "condition_recurrence_ratio": _recurrence_ratio(condition_by_enc),
        "procedure_recurrence_ratio": _recurrence_ratio(procedure_by_enc),
        "mean_condition_jaccard_consecutive": _mean_consecutive_jaccard(condition_by_enc, encounter_order),
        "mean_procedure_jaccard_consecutive": _mean_consecutive_jaccard(procedure_by_enc, encounter_order),
    }
    return row


def load_graph_data(data_dir: Path, include_observation_nodes: bool = False) -> pd.DataFrame:
    rows = []
    for file in sorted(data_dir.glob("*.json")):
        try:
            rows.append(extract_graph_features(file, include_observation_nodes=include_observation_nodes))
        except Exception as exc:
            print(f"⚠️ Error loading {file.name}: {exc}")
    return pd.DataFrame(rows)


def select_figure6_features(mode: str = "recurrence") -> List[str]:
    base = [
        "num_nodes",
        "num_edges",
        "avg_degree",
        "density",
        "encounter_count_last5",
        "mean_conditions_per_encounter",
        "mean_procedures_per_encounter",
    ]
    if mode == "jaccard":
        return base + ["mean_condition_jaccard_consecutive", "mean_procedure_jaccard_consecutive"]
    if mode == "both":
        return base + ["condition_recurrence_ratio", "mean_condition_jaccard_consecutive"]
    return base + ["condition_recurrence_ratio", "procedure_recurrence_ratio"]


def summarize_selected_features(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    y = _binary_readmission(df["readmission"])
    rows = []
    for feature in features:
        valid = df[feature].notna()
        row = {
            "feature": feature,
            "coverage": valid.mean(),
            "overall_mean": df.loc[valid, feature].mean(),
            "overall_std": df.loc[valid, feature].std(),
        }
        for cls in sorted(df["readmission"].dropna().unique()):
            vals = df.loc[df["readmission"] == cls, feature].dropna()
            row[f"{cls}_mean"] = vals.mean() if len(vals) else np.nan
            row[f"{cls}_std"] = vals.std() if len(vals) else np.nan
            row[f"{cls}_n"] = len(vals)
        corr_valid = valid & y.notna()
        if corr_valid.sum() >= 10 and y[corr_valid].nunique() == 2:
            try:
                r, p = pointbiserialr(y[corr_valid], df.loc[corr_valid, feature])
            except Exception:
                r, p = np.nan, np.nan
        else:
            r, p = np.nan, np.nan
        row["point_biserial_r"] = r
        row["point_biserial_p"] = p
        rows.append(row)
    return pd.DataFrame(rows)


def run_pointbiserial(df: pd.DataFrame, features: List[str], output_csv: Path) -> pd.DataFrame:
    y = _binary_readmission(df["readmission"])
    rows = []
    print("\n📊 Point biserial correlations with readmission:")
    for feature in features:
        valid = df[feature].notna() & y.notna()
        if valid.sum() >= 10 and y[valid].nunique() == 2:
            r, p = pointbiserialr(y[valid], df.loc[valid, feature])
            rows.append({"feature": feature, "r": r, "p_value": p, "n": int(valid.sum())})
            print(f"  {feature:38s} r={r: .3f}, p={p:.3g}, n={valid.sum()}")
        else:
            rows.append({"feature": feature, "r": np.nan, "p_value": np.nan, "n": int(valid.sum())})
            print(f"  {feature:38s} insufficient data")
    out = pd.DataFrame(rows)
    out.to_csv(output_csv, index=False)
    return out


def run_ks_tests(df: pd.DataFrame, features: List[str], output_csv: Path) -> pd.DataFrame:
    classes = sorted(df["readmission"].dropna().unique())
    rows = []
    if len(classes) != 2:
        print("❌ KS test requires exactly two readmission classes; found:", classes)
        return pd.DataFrame()
    class_a, class_b = classes
    print(f"\n🔬 KS tests comparing {class_a} vs {class_b}:")
    for feature in features:
        a = df.loc[df["readmission"] == class_a, feature].dropna()
        b = df.loc[df["readmission"] == class_b, feature].dropna()
        if len(a) and len(b):
            stat, p = ks_2samp(a, b)
            rows.append({"feature": feature, "ks_stat": stat, "p_value": p, f"n_{class_a}": len(a), f"n_{class_b}": len(b)})
            print(f"  {feature:38s} KS={stat:.3f}, p={p:.3g}")
        else:
            rows.append({"feature": feature, "ks_stat": np.nan, "p_value": np.nan, f"n_{class_a}": len(a), f"n_{class_b}": len(b)})
            print(f"  {feature:38s} insufficient data")
    out = pd.DataFrame(rows)
    out.to_csv(output_csv, index=False)
    return out


def _plot_feature(ax: plt.Axes, df: pd.DataFrame, feature: str, palette: Dict[str, Any], cats: List[str]) -> None:
    for cat in cats:
        vals = df.loc[df["readmission"] == cat, feature].dropna()
        if len(vals) < 2:
            continue
        if vals.nunique() <= 1:
            sns.histplot(vals, stat="density", alpha=0.45, color=palette[cat], ax=ax, label=str(cat))
        else:
            try:
                sns.kdeplot(vals, label=str(cat), color=palette[cat], fill=True, alpha=0.45, common_norm=False, ax=ax)
            except Exception:
                sns.histplot(vals, stat="density", alpha=0.45, color=palette[cat], ax=ax, label=str(cat))
    ax.set_title(feature, fontsize=18)
    ax.set_xlabel("")
    ax.set_ylabel("Density")
    ax.tick_params(axis="x", labelsize=11)
    ax.tick_params(axis="y", labelsize=11)
    ax.xaxis.set_major_formatter(ScalarFormatter(useMathText=True))


def plot_graph_distributions(df: pd.DataFrame, features: List[str], output_path: Path) -> None:
    df = df.copy()
    df["readmission"] = df["readmission"].map(_normalize_label)
    cats = sorted([c for c in df["readmission"].dropna().unique() if c != "Unknown"])
    if not cats:
        cats = sorted(df["readmission"].dropna().unique())

    n_cols, n_rows = 3, 3
    colors = sns.color_palette("Dark2", n_colors=max(len(cats), 2))[::-1]
    palette = dict(zip(cats, colors))

    plt.figure(figsize=(5.1 * n_cols, 4.1 * n_rows))
    for i, feature in enumerate(features[:9], 1):
        ax = plt.subplot(n_rows, n_cols, i)
        _plot_feature(ax, df, feature, palette, cats)
        if i == 1:
            ax.legend(title="Readmission", fontsize=12, title_fontsize=13)
        else:
            leg = ax.get_legend()
            if leg:
                leg.remove()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ Temporal graph plot saved to {output_path}")


def plot_correlation_heatmap(df: pd.DataFrame, features: List[str], output_path: Path) -> None:
    corr = df[features].corr()
    plt.figure(figsize=(11, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True, cbar_kws={"shrink": 0.8}, annot_kws={"size": 9})
    plt.xticks(rotation=45, ha="right", fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ Temporal graph correlation heatmap saved to {output_path}")


def main(params: dict | None = None) -> pd.DataFrame:
    params = dict(resolve_params(RUN_MODE) if params is None else params)

    data_dir = Path(params.get("data_dir", DATA_DIR))
    outdir = Path(params.get("outdir", "."))
    temporal_features = params.get("temporal_features", "recurrence")
    include_observation_nodes = bool(params.get("include_observation_nodes", False))

    if temporal_features not in {"recurrence", "jaccard", "both"}:
        raise ValueError("temporal_features must be one of: recurrence, jaccard, both")

    outdir.mkdir(parents=True, exist_ok=True)
    df = load_graph_data(data_dir, include_observation_nodes=include_observation_nodes)
    print(f"📊 Loaded temporal graph features for {len(df)} patients from {data_dir}")
    if df.empty:
        raise SystemExit("No JSON files loaded. Check PARAMS['data_dir'].")

    raw_path = outdir / params.get("raw_output", "figure6_temporal_graph_raw_features.csv")
    df.to_csv(raw_path, index=False)
    print(f"✅ Raw graph feature table saved to {raw_path}")

    selected = select_figure6_features(temporal_features)
    selected = [f for f in selected if f in df.columns]

    print("\n✅ Selected Figure 6 features:")
    for i, feature in enumerate(selected, 1):
        cov = float(df[feature].notna().mean()) if feature in df else 0.0
        print(f"  {i}. {feature} (coverage={cov:.2%})")

    plot_graph_distributions(df, selected, outdir / params.get("plot_output", "figure6_temporal_graph_distributions.pdf"))
    plot_correlation_heatmap(df, selected, outdir / params.get("correlation_output", "figure6_temporal_graph_correlation.pdf"))

    summary = summarize_selected_features(df, selected)
    summary_path = outdir / params.get("summary_output", "figure6_temporal_graph_feature_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"✅ Feature summary saved to {summary_path}")

    run_pointbiserial(df, selected, outdir / params.get("pointbiserial_output", "figure6_temporal_graph_pointbiserial.csv"))
    run_ks_tests(df, selected, outdir / params.get("ks_output", "figure6_temporal_graph_ks.csv"))
    return df


if __name__ == "__main__":
    main()
