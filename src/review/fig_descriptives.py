import importlib
import re
import sys
from pathlib import Path

import pandas as pd

K = 5
OUT = Path("review_outputs/figures_section_b")
SCRIPT = "descripte_temporal_paper1_section_b_no_hr_lower_left_appendix"


def _start(node):
    at = node.get("attributes") or {}
    ts = pd.to_datetime(at.get("encounter_start"), utc=True, errors="coerce")
    return None if pd.isna(ts) else ts


def _wrap(mod):
    orig = mod._flatten_nodes

    def pruned(data):
        nodes = orig(data)
        enc = []
        for n in nodes:
            key = str(n.get("_key", ""))
            if key.startswith("Encounter:"):
                enc.append((_start(n) is None, _start(n) or pd.Timestamp.min.tz_localize("UTC"), key))
        enc.sort()
        keep_enc = {e[2] for e in enc[-K:]}
        keep_ids = {k.split(":", 1)[1] for k in keep_enc}
        links = {}
        for e in data.get("edges", []):
            s, t = str(e.get("source")), str(e.get("target"))
            if t.startswith("Encounter:"):
                links.setdefault(s, set()).add(t)
            if s.startswith("Encounter:"):
                links.setdefault(t, set()).add(s)
        out = []
        for n in nodes:
            key = str(n.get("_key", ""))
            if key.startswith("Encounter:"):
                if key in keep_enc:
                    out.append(n)
            elif re.match(r"^Observation(Vitals|Labor):", key):
                if key.split(":", 1)[1] in keep_ids:
                    out.append(n)
            elif key in links:
                if links[key] & keep_enc:
                    out.append(n)
            else:
                out.append(n)
        return out

    mod._flatten_nodes = pruned
    return mod


BOUNDED = {"encounter_count_last5", "lab_available_fraction_last5", "vital_available_fraction_last5",
           "routine_lab_panel_coverage_last5", "spo2_coverage_last5", "abnormal_lab_fraction_last5"}


def _encounter_panel_as_density(clinical):
    import seaborn as sns
    from matplotlib.ticker import ScalarFormatter
    orig = clinical._plot_panel

    def panel(ax, df, feature, cats, palette):
        if feature not in BOUNDED:
            return orig(ax, df, feature, cats, palette)
        for cat in cats:
            vals = df.loc[df["readmission"] == cat, feature].dropna()
            sns.kdeplot(x=vals, fill=True, alpha=0.45, common_norm=False, color=palette[cat], label=cat, ax=ax, cut=0)
        ax.set_title(clinical._pretty_label(feature), fontsize=18)
        ax.set_xlabel("")
        ax.set_ylabel("Density")
        ax.tick_params(axis="x", labelsize=11)
        ax.tick_params(axis="y", labelsize=11)
        ax.xaxis.set_major_formatter(ScalarFormatter(useMathText=True))

    clinical._plot_panel = panel


def _graph_panels_cut0(graph):
    import seaborn as sns
    from matplotlib.ticker import ScalarFormatter

    def feature_panel(ax, df, feature, palette, cats):
        for cat in cats:
            vals = df.loc[df["readmission"] == cat, feature].dropna()
            if len(vals) < 2:
                continue
            if vals.nunique() <= 1:
                sns.histplot(vals, stat="density", alpha=0.45, color=palette[cat], ax=ax, label=str(cat))
            else:
                sns.kdeplot(vals, label=str(cat), color=palette[cat], fill=True, alpha=0.45, common_norm=False, ax=ax, cut=0)
        ax.set_title(feature, fontsize=18)
        ax.set_xlabel("")
        ax.set_ylabel("Density")
        ax.tick_params(axis="x", labelsize=11)
        ax.tick_params(axis="y", labelsize=11)
        ax.xaxis.set_major_formatter(ScalarFormatter(useMathText=True))

    graph._plot_feature = feature_panel


def run(ctx=None):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    clinical = _wrap(importlib.import_module("descriptive_temporal_clinical_v5_config"))
    graph = _wrap(importlib.import_module("descriptive_temporal_graph_v3_config"))
    _encounter_panel_as_density(clinical)
    _graph_panels_cut0(graph)
    sec = importlib.import_module(SCRIPT)
    params = dict(sec.PARAMS)
    params["outdir"] = str(OUT)
    sec.main(params)


if __name__ == "__main__":
    run()
