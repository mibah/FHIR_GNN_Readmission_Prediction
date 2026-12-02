from __future__ import annotations

import importlib
import importlib.util
import math
import warnings
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
except Exception as exc:
    raise RuntimeError("This script requires matplotlib.") from exc

try:
    from scipy.stats import ks_2samp, pointbiserialr
except Exception as exc:
    raise RuntimeError("This script requires scipy.") from exc

try:
    from sklearn.metrics import roc_auc_score
except Exception as exc:
    raise RuntimeError("This script requires scikit-learn.") from exc


PARAMS: dict[str, Any] = {
    "data_dir": "data/temporal_primary_case_control",
    "outdir": "paper1_section_b_outputs",
    "label": "readmission",
    "positive_label": None,
    "n_boot": 1000,
    "seed": 42,
    "top_n_cliffs": 10,
    "clinical_plot_set": "final_panel",
    "graph_temporal_features": "recurrence",
    "include_observation_nodes_in_graph": False,
    "save_png": True,
}

CLINICAL_DISTRIBUTION_FEATURES: list[str] | None = [
    "Age",
    "encounter_count_last5",
    "trajectory_span_days",
    "lab_available_fraction_last5",
    "vital_available_fraction_last5",
    "routine_lab_panel_coverage_last5",
    "spo2_coverage_last5",
    "abnormal_lab_fraction_last5",
    "max_news2_vitals_only_last5",
]

GRAPH_DISTRIBUTION_FEATURES: list[str] | None = None

DEFAULT_EXCLUDE_COLUMNS = {
    "readmission", "label", "patient_reference", "patient_id", "id", "class",
    "Sex", "State", "sex", "state",
}


def _load_module(module_name: str, candidate_files: Sequence[str]) -> Any:
    try:
        return importlib.import_module(module_name)
    except Exception:
        pass

    script_dir = Path(__file__).resolve().parent
    for filename in candidate_files:
        candidate = script_dir / filename
        if candidate.exists():
            spec = importlib.util.spec_from_file_location(module_name, candidate)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module

    searched = ", ".join(candidate_files)
    raise FileNotFoundError(
        f"Could not import {module_name!r}. Put one of these files next to this script "
        f"or make the module importable: {searched}"
    )


def load_companion_modules() -> tuple[Any, Any]:
    clinical = _load_module(
        "descriptive_temporal_clinical_v5_config",
        [
            "descriptive_temporal_clinical_v5_config.py",
            "descriptive_temporal_clinical_v5_config(1).py",
        ],
    )
    graph = _load_module(
        "descriptive_temporal_graph_v3_config",
        [
            "descriptive_temporal_graph_v3_config.py",
            "descriptive_temporal_graph_v3_config(1).py",
        ],
    )
    return clinical, graph


def normalize_label(series: pd.Series, positive_label: str | None = None) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        vals = sorted(pd.unique(series.dropna()))
        if set(vals).issubset({0, 1}):
            return series.astype(float)

    sl = series.astype(str).str.strip().str.lower()
    mapping = {
        "yes": 1,
        "y": 1,
        "true": 1,
        "1": 1,
        "readmitted": 1,
        "readmission": 1,
        "case": 1,
        "no": 0,
        "n": 0,
        "false": 0,
        "0": 0,
        "not_readmitted": 0,
        "non-readmitted": 0,
        "control": 0,
    }
    if positive_label is not None:
        pos = positive_label.strip().lower()
        unique = set(sl.dropna().unique())
        return sl.map(lambda x: 1.0 if x == pos else (0.0 if x in unique else np.nan))
    return sl.map(mapping).astype(float)


def _iqr(values: np.ndarray) -> tuple[float, float]:
    if len(values) == 0:
        return np.nan, np.nan
    return float(np.nanpercentile(values, 25)), float(np.nanpercentile(values, 75))


def _safe_auc(y: np.ndarray, x: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return np.nan
    if np.nanstd(x) == 0:
        return 0.5
    try:
        return float(roc_auc_score(y, x))
    except Exception:
        return np.nan


def _smd(y: np.ndarray, x: np.ndarray) -> float:
    x_yes = x[y == 1]
    x_no = x[y == 0]
    if len(x_yes) < 2 or len(x_no) < 2:
        return np.nan
    v_yes = np.nanvar(x_yes, ddof=1)
    v_no = np.nanvar(x_no, ddof=1)
    pooled = math.sqrt((v_yes + v_no) / 2.0)
    if pooled == 0 or not np.isfinite(pooled):
        return np.nan
    return float((np.nanmean(x_yes) - np.nanmean(x_no)) / pooled)


def _point_biserial(y: np.ndarray, x: np.ndarray) -> float:
    if len(np.unique(y)) < 2 or np.nanstd(x) == 0:
        return np.nan
    try:
        return float(pointbiserialr(y, x).statistic)
    except Exception:
        return np.nan


def _ks_stat(y: np.ndarray, x: np.ndarray) -> float:
    x_yes = x[y == 1]
    x_no = x[y == 0]
    if len(x_yes) == 0 or len(x_no) == 0:
        return np.nan
    try:
        return float(ks_2samp(x_no, x_yes).statistic)
    except Exception:
        return np.nan


def compute_feature_metrics(y_raw: np.ndarray, x_raw: np.ndarray, total_n: int) -> dict[str, float]:
    mask = np.isfinite(y_raw) & np.isfinite(x_raw)
    y = y_raw[mask].astype(int)
    x = x_raw[mask].astype(float)

    out: dict[str, float] = {
        "n": int(len(x)),
        "n_no": int(np.sum(y == 0)),
        "n_yes": int(np.sum(y == 1)),
        "coverage": float(len(x) / total_n) if total_n else np.nan,
    }

    metric_names = [
        "mean_no", "mean_yes", "median_no", "median_yes", "iqr_no_low", "iqr_no_high",
        "iqr_yes_low", "iqr_yes_high", "mean_difference", "median_difference",
        "point_biserial_r", "smd", "signed_auc", "discrimination_auc", "cliffs_delta",
        "ks_stat",
    ]
    if len(x) == 0 or len(np.unique(y)) < 2:
        out.update({name: np.nan for name in metric_names})
        return out

    x_no = x[y == 0]
    x_yes = x[y == 1]
    no_iqr = _iqr(x_no)
    yes_iqr = _iqr(x_yes)
    auc = _safe_auc(y, x)

    out.update({
        "mean_no": float(np.nanmean(x_no)),
        "mean_yes": float(np.nanmean(x_yes)),
        "median_no": float(np.nanmedian(x_no)),
        "median_yes": float(np.nanmedian(x_yes)),
        "iqr_no_low": no_iqr[0],
        "iqr_no_high": no_iqr[1],
        "iqr_yes_low": yes_iqr[0],
        "iqr_yes_high": yes_iqr[1],
        "mean_difference": float(np.nanmean(x_yes) - np.nanmean(x_no)),
        "median_difference": float(np.nanmedian(x_yes) - np.nanmedian(x_no)),
        "point_biserial_r": _point_biserial(y, x),
        "smd": _smd(y, x),
        "signed_auc": auc,
        "discrimination_auc": float(max(auc, 1.0 - auc)) if np.isfinite(auc) else np.nan,
        "cliffs_delta": float(2.0 * auc - 1.0) if np.isfinite(auc) else np.nan,
        "ks_stat": _ks_stat(y, x),
    })
    return out


def bootstrap_ci(
    y_raw: np.ndarray,
    x_raw: np.ndarray,
    metrics: Sequence[str],
    n_boot: int,
    seed: int,
) -> dict[str, tuple[float, float]]:
    mask = np.isfinite(y_raw) & np.isfinite(x_raw)
    y = y_raw[mask].astype(int)
    x = x_raw[mask].astype(float)
    n = len(x)
    if n == 0 or len(np.unique(y)) < 2 or n_boot <= 0:
        return {metric: (np.nan, np.nan) for metric in metrics}

    idx = np.arange(n)
    idx_no = idx[y == 0]
    idx_yes = idx[y == 1]
    if len(idx_no) == 0 or len(idx_yes) == 0:
        return {metric: (np.nan, np.nan) for metric in metrics}

    rng = np.random.default_rng(seed)
    boot_values = {metric: [] for metric in metrics}
    for _ in range(n_boot):
        b_no = rng.choice(idx_no, size=len(idx_no), replace=True)
        b_yes = rng.choice(idx_yes, size=len(idx_yes), replace=True)
        b_idx = np.concatenate([b_no, b_yes])
        bm = compute_feature_metrics(y[b_idx].astype(float), x[b_idx].astype(float), total_n=len(b_idx))
        for metric in metrics:
            value = bm.get(metric, np.nan)
            if np.isfinite(value):
                boot_values[metric].append(float(value))

    out: dict[str, tuple[float, float]] = {}
    for metric, values in boot_values.items():
        if not values:
            out[metric] = (np.nan, np.nan)
        else:
            out[metric] = (
                float(np.percentile(values, 2.5)),
                float(np.percentile(values, 97.5)),
            )
    return out


def choose_numeric_features(df: pd.DataFrame, label_col: str, exclude: Iterable[str] = DEFAULT_EXCLUDE_COLUMNS) -> list[str]:
    excluded = set(exclude) | {label_col}
    return [
        col for col in df.columns
        if col not in excluded and pd.api.types.is_numeric_dtype(df[col])
    ]


def compute_effect_size_table(
    df: pd.DataFrame,
    label_col: str,
    positive_label: str | None,
    n_boot: int,
    seed: int,
    exclude: Iterable[str] = DEFAULT_EXCLUDE_COLUMNS,
) -> pd.DataFrame:
    if label_col not in df.columns:
        raise ValueError(f"Label column {label_col!r} not found.")

    y = normalize_label(df[label_col], positive_label=positive_label).to_numpy(dtype=float)
    total_n = int(np.isfinite(y).sum())
    features = choose_numeric_features(df, label_col, exclude=exclude)
    if not features:
        raise ValueError("No numeric features found for effect-size analysis.")

    ci_metrics = ["cliffs_delta", "discrimination_auc", "ks_stat", "point_biserial_r", "smd"]
    rows: list[dict[str, Any]] = []
    for i, feature in enumerate(features, 1):
        x = pd.to_numeric(df[feature], errors="coerce").to_numpy(dtype=float)
        row = {"feature": feature}
        row.update(compute_feature_metrics(y, x, total_n=total_n))
        ci = bootstrap_ci(y, x, metrics=ci_metrics, n_boot=n_boot, seed=seed + i)
        for metric, (lo, hi) in ci.items():
            row[f"{metric}_ci_low"] = lo
            row[f"{metric}_ci_high"] = hi
        row["abs_cliffs_delta"] = abs(row.get("cliffs_delta", np.nan))
        row["direction"] = (
            "higher_in_readmitted" if row.get("cliffs_delta", np.nan) > 0 else
            "lower_in_readmitted" if row.get("cliffs_delta", np.nan) < 0 else
            "no_direction"
        )
        rows.append(row)

    table = pd.DataFrame(rows)
    return table.sort_values("abs_cliffs_delta", ascending=False).reset_index(drop=True)


def _pretty_feature_name(feature: str) -> str:
    return feature.replace("_", " ")


def plot_top_cliffs_forest(
    table: pd.DataFrame,
    output_prefix: Path,
    title: str,
    top_n: int,
    highlight_features: Sequence[str] | None = None,
    save_png: bool = True,
) -> pd.DataFrame:
    required = {"feature", "cliffs_delta", "cliffs_delta_ci_low", "cliffs_delta_ci_high", "abs_cliffs_delta"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"Effect-size table is missing columns: {sorted(missing)}")

    highlight_set = set(highlight_features or [])
    plot_df = (
        table.dropna(subset=["cliffs_delta"])
        .sort_values("abs_cliffs_delta", ascending=False)
        .head(top_n)
        .iloc[::-1]
        .copy()
    )
    plot_df["is_panel_feature"] = plot_df["feature"].isin(highlight_set)

    y_pos = np.arange(len(plot_df))
    x = plot_df["cliffs_delta"].astype(float).to_numpy()
    lo = plot_df["cliffs_delta_ci_low"].astype(float).to_numpy()
    hi = plot_df["cliffs_delta_ci_high"].astype(float).to_numpy()
    xerr = np.vstack([x - lo, hi - x])
    xerr = np.where(np.isfinite(xerr), xerr, 0.0)

    fig_h = max(4.6, 0.42 * len(plot_df) + 1.6)
    plt.figure(figsize=(8.6, fig_h))
    plt.axvline(0, linestyle="--", linewidth=1.0, color="0.35")

    for i, (_, row) in enumerate(plot_df.iterrows()):
        is_panel = bool(row["is_panel_feature"])
        color = "tab:orange" if is_panel else "0.25"
        marker = "D" if is_panel else "o"
        markersize = 5.6 if is_panel else 4.8
        plt.errorbar(
            float(row["cliffs_delta"]),
            i,
            xerr=np.array([[xerr[0, i]], [xerr[1, i]]]),
            fmt=marker,
            color=color,
            ecolor=color,
            capsize=3,
            markersize=markersize,
            linewidth=1.2,
        )

    y_labels = [
        f"★ {_pretty_feature_name(feature)}" if is_panel else _pretty_feature_name(feature)
        for feature, is_panel in zip(plot_df["feature"], plot_df["is_panel_feature"])
    ]
    plt.yticks(y_pos, y_labels)
    plt.xlabel("Cliff's delta (positive = higher in readmitted patients)")
    plt.title(title)

    handles = [
        Line2D([0], [0], marker="o", color="0.25", linestyle="None", label="Top effect-size feature"),
        Line2D([0], [0], marker="D", color="tab:orange", linestyle="None", label="Also shown in distribution panel"),
    ]
    if any(plot_df["is_panel_feature"]):
        plt.legend(handles=handles, loc="lower left", frameon=True)

    plt.tight_layout()
    pdf_path = output_prefix.with_suffix(".pdf")
    plt.savefig(pdf_path, bbox_inches="tight")
    if save_png:
        png_path = output_prefix.with_suffix(".png")
        plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ Saved Cliff's-delta forest plot to {pdf_path}")
    return plot_df.iloc[::-1].copy()


def save_table_pair(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"✅ Saved {path}")


def plot_combined_cliffs_forest(
    clinical_table: pd.DataFrame,
    graph_table: pd.DataFrame,
    output_prefix: Path,
    clinical_highlight_features: Sequence[str] | None = None,
    graph_highlight_features: Sequence[str] | None = None,
    save_png: bool = True,
) -> pd.DataFrame:
    clinical_hl = set(clinical_highlight_features or [])
    graph_hl = set(graph_highlight_features or [])

    clinical_df = clinical_table.dropna(subset=["cliffs_delta"]).copy()
    clinical_df["domain"] = "Clinical / context"
    clinical_df["is_panel_feature"] = clinical_df["feature"].isin(clinical_hl)

    graph_df = graph_table.dropna(subset=["cliffs_delta"]).copy()
    graph_df["domain"] = "Graph / structural"
    graph_df["is_panel_feature"] = graph_df["feature"].isin(graph_hl)

    clinical_df = clinical_df.sort_values("abs_cliffs_delta", ascending=False).copy()
    graph_df = graph_df.sort_values("abs_cliffs_delta", ascending=False).copy()

    combined = pd.concat([clinical_df, graph_df], ignore_index=True)
    if combined.empty:
        raise ValueError("No features available for combined Cliff's-delta plot.")

    plot_df = combined.iloc[::-1].copy()
    y_pos = np.arange(len(plot_df))

    fig_h = max(10.0, 0.22 * len(plot_df) + 2.5)
    plt.figure(figsize=(11.5, fig_h))
    plt.axvline(0, linestyle='--', linewidth=1.0, color='0.35')

    for i, (_, row) in enumerate(plot_df.iterrows()):
        domain = row["domain"]
        is_panel = bool(row["is_panel_feature"])
        if domain == "Clinical / context":
            base_color = 'tab:blue'
            hi_color = 'tab:orange'
        else:
            base_color = 'tab:green'
            hi_color = 'tab:red'
        color = hi_color if is_panel else base_color
        marker = 'D' if is_panel else 'o'
        markersize = 5.2 if is_panel else 4.3
        x = float(row["cliffs_delta"])
        lo = float(row["cliffs_delta_ci_low"]) if pd.notna(row["cliffs_delta_ci_low"]) else x
        hi = float(row["cliffs_delta_ci_high"]) if pd.notna(row["cliffs_delta_ci_high"]) else x
        xerr = np.array([[max(0.0, x - lo)], [max(0.0, hi - x)]])
        plt.errorbar(x, i, xerr=xerr, fmt=marker, color=color, ecolor=color,
                     capsize=2.8, markersize=markersize, linewidth=1.0)

    y_labels = []
    for _, row in plot_df.iterrows():
        feat = _pretty_feature_name(row["feature"])
        y_labels.append(f"★ {feat}" if bool(row["is_panel_feature"]) else feat)
    plt.yticks(y_pos, y_labels)
    plt.xlabel("Cliff's delta (positive = higher in readmitted patients)")
    plt.title("All analyzed clinical/context and graph/structural features")

    n_graph = len(graph_df)
    split_y = len(plot_df) - n_graph - 0.5
    if len(clinical_df) > 0 and len(graph_df) > 0:
        plt.axhline(split_y, color='0.70', linewidth=1.2)
        ax = plt.gca()
        ax.text(0.99, 0.985, 'Clinical / context', transform=ax.transAxes,
                ha='right', va='top', color='tab:blue', fontsize=10)

        ax.text(0.99, 0.015, 'Graph / structural', transform=ax.transAxes,
                ha='right', va='bottom', color='tab:green', fontsize=10)

    handles = [
        Line2D([0], [0], marker='D', color='tab:orange', linestyle='None', label='Clinical panel feature'),
        Line2D([0], [0], marker='o', color='tab:blue', linestyle='None', label='Other clinical feature'),
        Line2D([0], [0], marker='D', color='tab:red', linestyle='None', label='Graph panel feature'),
        Line2D([0], [0], marker='o', color='tab:green', linestyle='None', label='Other graph feature'),
    ]
    plt.legend(handles=handles, loc='lower left', frameon=True)
    plt.tight_layout()

    pdf_path = output_prefix.with_suffix('.pdf')
    plt.savefig(pdf_path, bbox_inches='tight')
    if save_png:
        plt.savefig(output_prefix.with_suffix('.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved combined Cliff's-delta appendix plot to {pdf_path}")
    return combined.copy()


def resolve_clinical_features(clinical_module: Any, clinical_df: pd.DataFrame, plot_set: str) -> list[str]:
    if CLINICAL_DISTRIBUTION_FEATURES is not None:
        return [f for f in CLINICAL_DISTRIBUTION_FEATURES if f in clinical_df.columns]
    feature_sets = clinical_module.figure5_feature_sets()
    if plot_set not in feature_sets:
        raise ValueError(f"Unknown clinical_plot_set={plot_set!r}; available={list(feature_sets)}")
    return [f for f in feature_sets[plot_set] if f in clinical_df.columns]


def resolve_graph_features(graph_module: Any, graph_df: pd.DataFrame, temporal_features: str) -> list[str]:
    if GRAPH_DISTRIBUTION_FEATURES is not None:
        return [f for f in GRAPH_DISTRIBUTION_FEATURES if f in graph_df.columns]
    features = graph_module.select_figure6_features(temporal_features)
    return [f for f in features if f in graph_df.columns]


def main(params: dict[str, Any] | None = None) -> dict[str, pd.DataFrame]:
    params = dict(PARAMS if params is None else params)
    data_dir = Path(params["data_dir"])
    outdir = Path(params["outdir"])
    label = str(params.get("label", "readmission"))
    positive_label = params.get("positive_label")
    n_boot = int(params.get("n_boot", 1000))
    seed = int(params.get("seed", 42))
    top_n = int(params.get("top_n_cliffs", 10))
    save_png = bool(params.get("save_png", True))

    outdir.mkdir(parents=True, exist_ok=True)
    clinical_module, graph_module = load_companion_modules()

    print("\n" + "=" * 88)
    print("Section B descriptive analysis")
    print(f"data_dir={data_dir}")
    print(f"outdir={outdir}")
    print(f"n_boot={n_boot}, seed={seed}, top_n_cliffs={top_n}")

    print("\n" + "=" * 88)
    print("Clinical/context descriptors")
    clinical_df = clinical_module.load_all_patients(data_dir)
    if clinical_df.empty:
        raise SystemExit(f"No clinical rows loaded from {data_dir}")
    clinical_raw_path = outdir / "section_b_clinical_raw_features.csv"
    save_table_pair(clinical_df, clinical_raw_path)

    clinical_features = resolve_clinical_features(
        clinical_module,
        clinical_df,
        str(params.get("clinical_plot_set", "final_panel")),
    )
    if len(clinical_features) == 0:
        raise ValueError("No clinical distribution features found in dataframe.")

    print("\nSelected clinical distribution-panel features:")
    for i, feature in enumerate(clinical_features, 1):
        coverage = float(clinical_df[feature].notna().mean()) if feature in clinical_df else 0.0
        print(f"  {i:02d}. {feature:45s} coverage={coverage:.2%}")

    clinical_module.plot_distributions(
        clinical_df,
        clinical_features,
        outdir / "figure5_clinical_distribution_9features_section_b.pdf",
    )
    clinical_module.plot_corr(
        clinical_df,
        clinical_features,
        outdir / "figure5_clinical_correlation_9features_section_b.pdf",
    )
    clinical_ks = clinical_module.run_ks(
        clinical_df,
        clinical_features,
        outdir / "figure5_clinical_ks_9features_section_b.csv",
    )
    clinical_summary = clinical_module.summarize_features(clinical_df, clinical_features)
    save_table_pair(clinical_summary, outdir / "figure5_clinical_summary_9features_section_b.csv")

    print("\n" + "=" * 88)
    print("Graph/structural descriptors")
    graph_df = graph_module.load_graph_data(
        data_dir,
        include_observation_nodes=bool(params.get("include_observation_nodes_in_graph", False)),
    )
    if graph_df.empty:
        raise SystemExit(f"No graph rows loaded from {data_dir}")
    graph_raw_path = outdir / "section_b_graph_raw_features.csv"
    save_table_pair(graph_df, graph_raw_path)

    graph_features = resolve_graph_features(
        graph_module,
        graph_df,
        str(params.get("graph_temporal_features", "recurrence")),
    )
    if len(graph_features) == 0:
        raise ValueError("No graph distribution features found in dataframe.")

    print("\nSelected graph distribution-panel features:")
    for i, feature in enumerate(graph_features, 1):
        coverage = float(graph_df[feature].notna().mean()) if feature in graph_df else 0.0
        print(f"  {i:02d}. {feature:45s} coverage={coverage:.2%}")

    graph_module.plot_graph_distributions(
        graph_df,
        graph_features,
        outdir / "figure6_graph_distribution_9features_section_b.pdf",
    )
    graph_module.plot_correlation_heatmap(
        graph_df,
        graph_features,
        outdir / "figure6_graph_correlation_9features_section_b.pdf",
    )
    graph_ks = graph_module.run_ks_tests(
        graph_df,
        graph_features,
        outdir / "figure6_graph_ks_9features_section_b.csv",
    )
    graph_summary = graph_module.summarize_selected_features(graph_df, graph_features)
    save_table_pair(graph_summary, outdir / "figure6_graph_summary_9features_section_b.csv")

    print("\n" + "=" * 88)
    print("Clinical/context Cliff's-delta effect sizes")
    clinical_effects = compute_effect_size_table(
        clinical_df,
        label_col=label,
        positive_label=positive_label,
        n_boot=n_boot,
        seed=seed,
    )
    save_table_pair(clinical_effects, outdir / "figure5_clinical_cliffs_delta_all_features_section_b.csv")
    clinical_top10 = clinical_effects.head(top_n).copy()
    save_table_pair(clinical_top10, outdir / "figure5_clinical_cliffs_delta_top10_section_b.csv")
    clinical_plot_df = plot_top_cliffs_forest(
        clinical_effects,
        outdir / "figure5_clinical_cliffs_delta_top10_forest_section_b",
        title="Clinical/context descriptors: top Cliff's-delta effects",
        top_n=top_n,
        highlight_features=clinical_features,
        save_png=save_png,
    )

    print("\n" + "=" * 88)
    print("Graph/structural Cliff's-delta effect sizes")
    graph_effects = compute_effect_size_table(
        graph_df,
        label_col=label,
        positive_label=positive_label,
        n_boot=n_boot,
        seed=seed + 10_000,
    )
    save_table_pair(graph_effects, outdir / "figure6_graph_cliffs_delta_all_features_section_b.csv")
    graph_top10 = graph_effects.head(top_n).copy()
    save_table_pair(graph_top10, outdir / "figure6_graph_cliffs_delta_top10_section_b.csv")
    graph_plot_df = plot_top_cliffs_forest(
        graph_effects,
        outdir / "figure6_graph_cliffs_delta_top10_forest_section_b",
        title="Graph/structural descriptors: top Cliff's-delta effects",
        top_n=top_n,
        highlight_features=graph_features,
        save_png=save_png,
    )

    combined_plot_df = plot_combined_cliffs_forest(
        clinical_effects,
        graph_effects,
        outdir / "appendix_all_features_cliffs_delta_forest_section_b",
        clinical_highlight_features=clinical_features,
        graph_highlight_features=graph_features,
        save_png=save_png,
    )
    save_table_pair(combined_plot_df, outdir / "appendix_all_features_cliffs_delta_section_b.csv")

    manifest = pd.DataFrame([
        {"kind": "clinical_distribution", "path": "figure5_clinical_distribution_9features_section_b.pdf"},
        {"kind": "clinical_ks", "path": "figure5_clinical_ks_9features_section_b.csv"},
        {"kind": "clinical_cliffs_top10_plot", "path": "figure5_clinical_cliffs_delta_top10_forest_section_b.pdf"},
        {"kind": "clinical_cliffs_top10_table", "path": "figure5_clinical_cliffs_delta_top10_section_b.csv"},
        {"kind": "graph_distribution", "path": "figure6_graph_distribution_9features_section_b.pdf"},
        {"kind": "graph_ks", "path": "figure6_graph_ks_9features_section_b.csv"},
        {"kind": "graph_cliffs_top10_plot", "path": "figure6_graph_cliffs_delta_top10_forest_section_b.pdf"},
        {"kind": "graph_cliffs_top10_table", "path": "figure6_graph_cliffs_delta_top10_section_b.csv"},
        {"kind": "appendix_all_features_cliffs_plot", "path": "appendix_all_features_cliffs_delta_forest_section_b.pdf"},
        {"kind": "appendix_all_features_cliffs_table", "path": "appendix_all_features_cliffs_delta_section_b.csv"},
    ])
    save_table_pair(manifest, outdir / "section_b_output_manifest.csv")

    print("\n" + "=" * 88)
    print("Top clinical/context Cliff's-delta effects:")
    print(clinical_top10[["feature", "cliffs_delta", "cliffs_delta_ci_low", "cliffs_delta_ci_high", "ks_stat", "n"]].to_string(index=False))
    print("\nTop graph/structural Cliff's-delta effects:")
    print(graph_top10[["feature", "cliffs_delta", "cliffs_delta_ci_low", "cliffs_delta_ci_high", "ks_stat", "n"]].to_string(index=False))
    print(f"\n✅ Done. Outputs written to: {outdir.resolve()}")

    return {
        "clinical_raw": clinical_df,
        "graph_raw": graph_df,
        "clinical_ks": clinical_ks,
        "graph_ks": graph_ks,
        "clinical_effects": clinical_effects,
        "graph_effects": graph_effects,
        "clinical_top10_plot_rows": clinical_plot_df,
        "graph_top10_plot_rows": graph_plot_df,
        "combined_appendix_plot_rows": combined_plot_df,
    }


if __name__ == "__main__":
    main()
