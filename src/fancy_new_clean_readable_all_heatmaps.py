from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception as exc:
    raise RuntimeError("This script requires matplotlib.") from exc

try:
    import seaborn as sns
except Exception as exc:
    raise RuntimeError("This script requires seaborn.") from exc

try:
    from scipy.stats import ks_2samp, pointbiserialr
except Exception as exc:
    raise RuntimeError("This script requires scipy.") from exc

try:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
except Exception as exc:
    raise RuntimeError("This script requires scikit-learn.") from exc


PARAMS = {
    "input_dir": "paper1_section_b_outputs",
    "output_dir": "paper1_section_b_outputs/fancy_new_feature_space",

    "missing_strategy": "median_impute",

    "n_factors": None,
    "max_factors": 5,

    "label_col": "readmission",
    "id_col": "patient_reference",
}

CLINICAL_FEATURES = [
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

GRAPH_FEATURES = [
    "num_nodes",
    "num_edges",
    "avg_degree",
    "density",
    "encounter_count_last5",
    "mean_conditions_per_encounter",
    "mean_procedures_per_encounter",
    "condition_recurrence_ratio",
    "procedure_recurrence_ratio",
]


def normalize_readmission(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        vals = set(pd.Series(series).dropna().astype(int).unique())
        if vals.issubset({0, 1}):
            return series.astype(float)

    s = series.astype(str).str.strip().str.lower()
    mapping = {
        "yes": 1.0,
        "y": 1.0,
        "true": 1.0,
        "1": 1.0,
        "readmitted": 1.0,
        "readmission": 1.0,
        "case": 1.0,
        "no": 0.0,
        "n": 0.0,
        "false": 0.0,
        "0": 0.0,
        "not_readmitted": 0.0,
        "non-readmitted": 0.0,
        "control": 0.0,
    }
    return s.map(mapping).astype(float)


def pretty_feature(feature: str) -> str:
    mapping = {
        "Age": "Age",
        "encounter_count_last5": "Encounter count",
        "trajectory_span_days": "Trajectory span",
        "lab_available_fraction_last5": "Lab availability fraction",
        "vital_available_fraction_last5": "Vital availability fraction",
        "routine_lab_panel_coverage_last5": "Routine lab panel coverage",
        "spo2_coverage_last5": "SpO2 coverage",
        "abnormal_lab_fraction_last5": "Abnormal lab fraction",
        "max_news2_vitals_only_last5": "Max vitals-only NEWS2",
        "num_nodes": "Number of nodes",
        "num_edges": "Number of edges",
        "avg_degree": "Average degree",
        "density": "Density",
        "mean_conditions_per_encounter": "Mean conditions per encounter",
        "mean_procedures_per_encounter": "Mean procedures per encounter",
        "condition_recurrence_ratio": "Condition recurrence ratio",
        "procedure_recurrence_ratio": "Procedure recurrence ratio",
    }
    return mapping.get(feature, feature.replace("_", " "))

def set_heatmap_annotation_contrast(ax, values: np.ndarray, threshold: float = 0.45) -> None:
    flat_values = np.asarray(values).flatten()
    for text_obj, value in zip(ax.texts, flat_values):
        if np.isfinite(value) and abs(value) >= threshold:
            text_obj.set_color("white")
        else:
            text_obj.set_color("black")


def varimax(phi: np.ndarray, gamma: float = 1.0, q: int = 100, tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    p, k = phi.shape
    rotation = np.eye(k)
    d_old = 0.0

    for _ in range(q):
        rotated = phi @ rotation
        u, s, vh = np.linalg.svd(
            phi.T @ (rotated ** 3 - (gamma / p) * rotated @ np.diag(np.diag(rotated.T @ rotated)))
        )
        rotation = u @ vh
        d_new = float(np.sum(s))
        if d_old != 0 and d_new / d_old < 1 + tol:
            break
        d_old = d_new

    return phi @ rotation, rotation


def load_combined_features(input_dir: Path, id_col: str, label_col: str) -> pd.DataFrame:
    clinical_path = input_dir / "section_b_clinical_raw_features.csv"
    graph_path = input_dir / "section_b_graph_raw_features.csv"

    if not clinical_path.exists():
        raise FileNotFoundError(f"Missing {clinical_path}")
    if not graph_path.exists():
        raise FileNotFoundError(f"Missing {graph_path}")

    clinical = pd.read_csv(clinical_path)
    graph = pd.read_csv(graph_path)

    clinical_required = [id_col, label_col] + CLINICAL_FEATURES
    graph_required = [id_col, label_col] + GRAPH_FEATURES

    missing_clinical = [c for c in clinical_required if c not in clinical.columns]
    missing_graph = [c for c in graph_required if c not in graph.columns]
    if missing_clinical:
        raise ValueError(f"Missing clinical columns: {missing_clinical}")
    if missing_graph:
        raise ValueError(f"Missing graph columns: {missing_graph}")

    clinical = clinical[clinical_required].copy()
    graph = graph[graph_required].copy()

    graph = graph.drop(columns=["encounter_count_last5"])

    merged = clinical.merge(
        graph,
        on=[id_col, label_col],
        how="inner",
        validate="one_to_one",
    )

    merged[label_col] = normalize_readmission(merged[label_col])
    merged = merged.dropna(subset=[label_col]).copy()
    merged[label_col] = merged[label_col].astype(int)

    return merged


def summarize_by_readmission(df: pd.DataFrame, features: list[str], label_col: str) -> pd.DataFrame:
    rows = []
    for feature in features:
        x0 = pd.to_numeric(df.loc[df[label_col] == 0, feature], errors="coerce").dropna()
        x1 = pd.to_numeric(df.loc[df[label_col] == 1, feature], errors="coerce").dropna()
        rows.append({
            "feature": feature,
            "feature_label": pretty_feature(feature),
            "n_no": int(x0.shape[0]),
            "n_yes": int(x1.shape[0]),
            "mean_no": float(x0.mean()) if len(x0) else np.nan,
            "sd_no": float(x0.std()) if len(x0) else np.nan,
            "median_no": float(x0.median()) if len(x0) else np.nan,
            "mean_yes": float(x1.mean()) if len(x1) else np.nan,
            "sd_yes": float(x1.std()) if len(x1) else np.nan,
            "median_yes": float(x1.median()) if len(x1) else np.nan,
            "coverage": float(df[feature].notna().mean()),
        })
    return pd.DataFrame(rows)


def compute_point_biserial(df: pd.DataFrame, features: list[str], label_col: str) -> pd.DataFrame:
    y = df[label_col].to_numpy(dtype=float)
    rows = []
    for feature in features:
        x = pd.to_numeric(df[feature], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() < 3 or np.nanstd(x[mask]) == 0:
            r, p = np.nan, np.nan
        else:
            r, p = pointbiserialr(y[mask], x[mask])
        rows.append({
            "feature": feature,
            "feature_label": pretty_feature(feature),
            "n": int(mask.sum()),
            "point_biserial_r": float(r) if np.isfinite(r) else np.nan,
            "p_value": float(p) if np.isfinite(p) else np.nan,
            "abs_point_biserial_r": abs(float(r)) if np.isfinite(r) else np.nan,
        })
    return pd.DataFrame(rows).sort_values("abs_point_biserial_r", ascending=False)


def compute_ks(df: pd.DataFrame, features: list[str], label_col: str) -> pd.DataFrame:
    rows = []
    for feature in features:
        x0 = pd.to_numeric(df.loc[df[label_col] == 0, feature], errors="coerce").dropna()
        x1 = pd.to_numeric(df.loc[df[label_col] == 1, feature], errors="coerce").dropna()
        if len(x0) == 0 or len(x1) == 0:
            stat, p = np.nan, np.nan
        else:
            stat, p = ks_2samp(x0, x1)
        rows.append({
            "feature": feature,
            "feature_label": pretty_feature(feature),
            "ks_stat": float(stat) if np.isfinite(stat) else np.nan,
            "p_value": float(p) if np.isfinite(p) else np.nan,
            "n_no": int(len(x0)),
            "n_yes": int(len(x1)),
        })
    return pd.DataFrame(rows).sort_values("ks_stat", ascending=False)


def prepare_matrix(
    df: pd.DataFrame,
    features: list[str],
    missing_strategy: str,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    X_raw = df[features].apply(pd.to_numeric, errors="coerce")

    dropped_zero_variance = []
    stds = X_raw.std(skipna=True)
    dropped_zero_variance = stds[stds == 0].index.tolist()
    X_raw = X_raw.drop(columns=dropped_zero_variance)
    kept_features = X_raw.columns.tolist()

    if missing_strategy == "complete_case":
        X_model = X_raw.dropna(axis=0).copy()
        imputation_report = pd.DataFrame({
            "feature": kept_features,
            "missing_fraction": [float(X_raw[c].isna().mean()) for c in kept_features],
            "imputed_value": [np.nan for _ in kept_features],
        })
    elif missing_strategy == "median_impute":
        imputer = SimpleImputer(strategy="median")
        X_imp = imputer.fit_transform(X_raw)
        X_model = pd.DataFrame(X_imp, columns=kept_features, index=X_raw.index)
        imputation_report = pd.DataFrame({
            "feature": kept_features,
            "missing_fraction": [float(X_raw[c].isna().mean()) for c in kept_features],
            "imputed_value": [float(v) for v in imputer.statistics_],
        })
    else:
        raise ValueError("missing_strategy must be 'median_impute' or 'complete_case'")

    if dropped_zero_variance:
        print(f"⚠️ Dropped zero-variance columns: {dropped_zero_variance}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_model)

    scaling_report = pd.DataFrame({
        "feature": kept_features,
        "mean_before_scaling": scaler.mean_,
        "scale_before_scaling": scaler.scale_,
    }).merge(imputation_report, on="feature", how="left")

    return X_scaled, X_model, scaling_report


def run_pca_varimax(
    X_scaled: np.ndarray,
    features: list[str],
    n_factors: int | None,
    max_factors: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    pca_full = PCA()
    pca_full.fit(X_scaled)
    eigenvalues = pca_full.explained_variance_
    explained_ratio = pca_full.explained_variance_ratio_

    eigen_df = pd.DataFrame({
        "component": [f"PC{i+1}" for i in range(len(eigenvalues))],
        "eigenvalue": eigenvalues,
        "explained_variance_ratio": explained_ratio,
        "cumulative_explained_variance_ratio": np.cumsum(explained_ratio),
    })

    if n_factors is None:
        suggested = int(np.sum(eigenvalues > 1.0))
        n_factors = max(1, min(suggested, max_factors, X_scaled.shape[1]))
        print(f"📌 Suggested factors by eigenvalue > 1: {suggested}; using n_factors={n_factors}")
    else:
        n_factors = int(n_factors)

    pca = PCA(n_components=n_factors)
    pca.fit(X_scaled)

    loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
    rotated_loadings, rotation = varimax(loadings)

    loading_cols = [f"Factor{i+1}" for i in range(n_factors)]
    loadings_df = pd.DataFrame(rotated_loadings, index=features, columns=loading_cols)
    loadings_df.insert(0, "feature_label", [pretty_feature(f) for f in features])
    loadings_df.insert(0, "feature", features)

    ss_loadings = np.sum(rotated_loadings ** 2, axis=0)
    rot_var = ss_loadings / X_scaled.shape[1]
    factor_df = pd.DataFrame({
        "factor": loading_cols,
        "ss_loadings": ss_loadings,
        "proportion_variance": rot_var,
        "cumulative_variance": np.cumsum(rot_var),
    })

    scores = X_scaled @ rotated_loadings
    scores_df = pd.DataFrame(scores, columns=[f"{c}_score" for c in loading_cols])

    return eigen_df, factor_df, loadings_df, scores_df


def plot_correlation_heatmap(df: pd.DataFrame, features: list[str], out_pdf: Path) -> None:
    corr = df[features].apply(pd.to_numeric, errors="coerce").corr(method="spearman")
    labels = [pretty_feature(f) for f in corr.columns]

    plt.figure(figsize=(11, 9))
    ax = sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 5.5},
        linewidths=0.25,
        linecolor="white",
        xticklabels=labels,
        yticklabels=labels,
        square=False,
        cbar_kws={"label": "Spearman correlation"},
    )
    set_heatmap_annotation_contrast(ax, corr.to_numpy(), threshold=0.45)
    plt.title("Correlation structure of selected clinical and graph descriptors")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.savefig(out_pdf.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_scree(eigen_df: pd.DataFrame, out_pdf: Path) -> None:
    plt.figure(figsize=(7.5, 4.5))
    x = np.arange(1, len(eigen_df) + 1)
    plt.plot(x, eigen_df["eigenvalue"].to_numpy(), marker="o")
    plt.axhline(1.0, linestyle="--", color="0.35", linewidth=1)
    plt.xlabel("Component")
    plt.ylabel("Eigenvalue")
    plt.title("Scree plot of selected clinical and graph descriptors")
    plt.tight_layout()
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.savefig(out_pdf.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_loading_heatmap(loadings_df: pd.DataFrame, out_pdf: Path) -> None:
    factor_cols = [c for c in loadings_df.columns if c.startswith("Factor")]
    mat = loadings_df.set_index("feature_label")[factor_cols]

    plt.figure(figsize=(8.5, max(5.5, 0.38 * len(mat))))
    ax = sns.heatmap(
        mat,
        annot=True,
        cmap="coolwarm",
        center=0,
        fmt=".2f",
        annot_kws={"size": 7},
        linewidths=0.25,
        linecolor="white",
        cbar_kws={"label": "Rotated loading"},
    )

    set_heatmap_annotation_contrast(ax, mat.to_numpy(), threshold=0.45)

    plt.title("Varimax-rotated loadings of selected clinical and graph descriptors")
    plt.xlabel("Factor")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.savefig(out_pdf.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close()


def main(params: dict | None = None) -> dict[str, pd.DataFrame]:
    params = dict(PARAMS if params is None else params)

    input_dir = Path(params["input_dir"])
    output_dir = Path(params["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    label_col = params["label_col"]
    id_col = params["id_col"]
    missing_strategy = params["missing_strategy"]

    df = load_combined_features(input_dir, id_col=id_col, label_col=label_col)
    features = CLINICAL_FEATURES + [
        f for f in GRAPH_FEATURES if f != "encounter_count_last5"
    ]

    print(f"📊 Loaded selected clinical and graph descriptors for {len(df)} patients.")
    print(f"Mapped readmission counts:\n{df[label_col].value_counts().sort_index()}")
    print("\nUsing features:")
    for i, f in enumerate(features, 1):
        print(f"  {i:02d}. {f}")

    df[[id_col, label_col] + features].to_csv(output_dir / "fancy_new_combined_features.csv", index=False)

    summary = summarize_by_readmission(df, features, label_col)
    summary.to_csv(output_dir / "fancy_new_summary_by_readmission.csv", index=False)

    rpb = compute_point_biserial(df, features, label_col)
    rpb.to_csv(output_dir / "fancy_new_point_biserial.csv", index=False)

    ks = compute_ks(df, features, label_col)
    ks.to_csv(output_dir / "fancy_new_ks_tests.csv", index=False)

    plot_correlation_heatmap(df, features, output_dir / "fancy_new_correlation_heatmap.pdf")

    X_scaled, X_model, scaling_report = prepare_matrix(df, features, missing_strategy=missing_strategy)
    kept_features = X_model.columns.tolist()
    scaling_report.to_csv(output_dir / "fancy_new_scaling_imputation_report.csv", index=False)

    print(f"\n🔍 Running PCA/varimax on {X_scaled.shape[0]} patients and {X_scaled.shape[1]} features.")
    print(f"Missing strategy: {missing_strategy}")

    eigen_df, factor_df, loadings_df, scores_df = run_pca_varimax(
        X_scaled,
        kept_features,
        n_factors=params.get("n_factors"),
        max_factors=int(params.get("max_factors", 5)),
    )

    eigen_df.to_csv(output_dir / "fancy_new_pca_eigenvalues.csv", index=False)
    factor_df.to_csv(output_dir / "fancy_new_factor_variance.csv", index=False)
    loadings_df.to_csv(output_dir / "fancy_new_rotated_loadings.csv", index=False)
    scores_df.to_csv(output_dir / "fancy_new_factor_scores.csv", index=False)

    plot_scree(eigen_df, output_dir / "fancy_new_scree_plot.pdf")
    plot_loading_heatmap(loadings_df, output_dir / "fancy_new_factor_loadings_heatmap.pdf")

    print("\n📊 Point-biserial correlations, ranked by |r_pb|:")
    print(rpb[["feature", "point_biserial_r", "p_value", "n"]].head(20).to_string(index=False))

    print("\n🔬 KS tests, ranked by KS statistic:")
    print(ks[["feature", "ks_stat", "p_value", "n_no", "n_yes"]].head(20).to_string(index=False))

    print("\n📈 Eigenvalues:")
    print(eigen_df[["component", "eigenvalue", "explained_variance_ratio"]].to_string(index=False))

    print("\n🧮 Varimax-rotated loadings:")
    factor_cols = [c for c in loadings_df.columns if c.startswith("Factor")]
    print(loadings_df[["feature"] + factor_cols].round(2).to_string(index=False))

    print(f"\n✅ Done. Outputs written to: {output_dir.resolve()}")

    return {
        "combined": df,
        "summary": summary,
        "point_biserial": rpb,
        "ks": ks,
        "eigenvalues": eigen_df,
        "factor_variance": factor_df,
        "loadings": loadings_df,
        "scores": scores_df,
    }


if __name__ == "__main__":
    main()
