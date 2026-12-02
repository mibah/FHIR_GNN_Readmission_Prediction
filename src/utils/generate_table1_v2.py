from __future__ import annotations

import os
import re
import sys
import json
import math
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Any, Optional

DIAGNOSIS_ORDER = ["C34", "C43", "C50"]
MAX_ENCOUNTERS = 5


def patient_id_from_filename(path: Path) -> str:
    m = re.match(r"([A-Za-z0-9]+)_(\d+)_", path.name)
    if m:
        return f"{m.group(1)}_{m.group(2)}"
    return path.stem


def read_encounter_file(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with open(path, "r") as f:
            data = json.load(f)
    except Exception as e:
        print(f"Warning: could not read {path.name}: {e}")
        return None

    attributes = data.get("attributes", {})
    nodes = data.get("nodes", [])

    n_encounters = 0
    n_conditions = 0
    latest_start = None
    for node in nodes:
        na = node.get("attributes", {})
        label = na.get("label", "")
        if label.startswith("Encounter:"):
            n_encounters += 1
            start = na.get("encounter_start")
            if start and (latest_start is None or start > latest_start):
                latest_start = start
        elif label.startswith("Condition:"):
            n_conditions += 1

    return {
        "patient_ref": str(attributes.get("patient_reference", patient_id_from_filename(path))),
        "readmission": attributes.get("readmission", None),
        "diagnosis": attributes.get("class", None),
        "demographics": attributes.get("demographics", {}) or {},
        "prior": attributes.get("prior_utilization", {}) or {},
        "stay": attributes.get("stay", {}) or {},
        "n_encounters_in_file": n_encounters,
        "n_conditions_in_file": n_conditions,
        "latest_start": latest_start or "",
    }


def aggregate_patients(data_folder: str) -> List[Dict[str, Any]]:
    data_path = Path(data_folder)
    files = sorted(data_path.glob("*.json"))
    if not files:
        raise ValueError(f"No JSON files found in {data_folder}")
    print(f"Found {len(files)} patient files")

    patients = []
    for path in files:
        rec = read_encounter_file(path)
        if rec is None:
            continue
        patients.append({
            "patient_id": rec["patient_ref"],
            "readmission": rec["readmission"],
            "diagnosis": rec["diagnosis"],
            "age": rec["demographics"].get("Age"),
            "sex": rec["demographics"].get("Sex"),
            "state": rec["demographics"].get("State"),
            "prior": rec["prior"],
            "stay": rec["stay"],
            "n_encounters_seq": min(rec["n_encounters_in_file"], MAX_ENCOUNTERS),
            "n_conditions": rec["n_conditions_in_file"],
        })

    print(f"Aggregated into {len(patients)} patients")
    return patients


def _mean_sd(values: List[float]):
    vals = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return None, None
    m = sum(vals) / len(vals)
    if len(vals) < 2:
        return m, 0.0
    var = sum((x - m) ** 2 for x in vals) / (len(vals) - 1)
    return m, math.sqrt(var)


def _count_pct(patients, key, value):
    n = sum(1 for p in patients if p.get(key) == value)
    pct = 100.0 * n / len(patients) if patients else 0.0
    return n, pct


def _norm_readmit(v) -> Optional[str]:
    if v is None:
        return None
    s = str(v).strip().lower()
    if s in {"yes", "1", "true", "readmitted"}:
        return "readmitted"
    if s in {"no", "0", "false"}:
        return "not_readmitted"
    return None


def split_groups(patients):
    overall = patients
    not_re = [p for p in patients if _norm_readmit(p["readmission"]) == "not_readmitted"]
    re_ = [p for p in patients if _norm_readmit(p["readmission"]) == "readmitted"]
    return {"Overall": overall, "Not Readmitted": not_re, "Readmitted": re_}


def _median_iqr(values):
    vals = sorted(float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v)))
    if not vals:
        return None, None, None

    def q(p):
        if len(vals) == 1:
            return vals[0]
        pos = p * (len(vals) - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return vals[lo]
        return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)

    return q(0.5), q(0.25), q(0.75)


def cont_cell(patients, accessor):
    m, sd = _mean_sd([accessor(p) for p in patients])
    if m is None:
        return "--"
    return f"{m:.2f} ({sd:.2f})"


def median_cell(patients, accessor):
    med, q1, q3 = _median_iqr([accessor(p) for p in patients])
    if med is None:
        return "--"
    return f"{med:.1f} ({q1:.1f}--{q3:.1f})"


def cat_cell(patients, key, value):
    n, pct = _count_pct(patients, key, value)
    return f"{n} ({pct:.1f}\\%)"


def sex_other_cell(patients):
    n = sum(1 for p in patients if str(p.get("sex", "")).strip().lower() not in {"female", "male"})
    pct = 100.0 * n / len(patients) if patients else 0.0
    return f"{n} ({pct:.1f}\\%)"


def prior_get(p, field):
    v = p["prior"].get(field) if isinstance(p["prior"], dict) else None
    return v


def build_latex(groups) -> str:
    ov, nr, rd = groups["Overall"], groups["Not Readmitted"], groups["Readmitted"]
    n_ov, n_nr, n_rd = len(ov), len(nr), len(rd)

    def row3(label, desc, c_ov, c_nr, c_rd):
        return (f"{label} & {desc} & \\parbox[t]{{\\hsize}}{{{c_ov}}} "
                f"& \\parbox[t]{{\\hsize}}{{{c_nr}}} & \\parbox[t]{{\\hsize}}{{{c_rd}}} \\\\\n\\hline")

    L = []
    L.append(r"\begin{table*}[!ht]")
    L.append(rf"\caption{{Baseline cohort characteristics stratified by 30-day readmission status. "
             rf"Categorical values show counts (\%); symmetric quantitative values show mean (SD) and "
             rf"skewed count variables show median (IQR). "
             rf"Overall n={n_ov}, Not Readmitted n={n_nr}, Readmitted n={n_rd}.}}")
    L.append(r"\label{tab:features_stats}")
    L.append(r"\setlength{\tabcolsep}{3pt}")
    L.append(r"\begin{tabular}{|p{70pt}|p{95pt}|p{70pt}|p{70pt}|p{70pt}|}")
    L.append(r"\hline")
    L.append(r"\textbf{Feature} & \textbf{Description / Data Type} & \textbf{Overall} "
             r"& \textbf{Not Readmitted} & \textbf{Readmitted} \\")
    L.append(r"\hline")

    L.append(r"\multicolumn{5}{|l|}{\textbf{Personal Data}} \\")
    L.append(r"\hline")
    L.append(row3("Age", r"Patient's age at admission \par (Quantitative)",
                  cont_cell(ov, lambda p: p["age"]), cont_cell(nr, lambda p: p["age"]), cont_cell(rd, lambda p: p["age"])))
    L.append(row3("Sex=Female", r"Female patient counts \par (Categorical)",
                  cat_cell(ov, "sex", "female"), cat_cell(nr, "sex", "female"), cat_cell(rd, "sex", "female")))
    L.append(row3("Sex=Male", r"Male patient counts \par (Categorical)",
                  cat_cell(ov, "sex", "male"), cat_cell(nr, "sex", "male"), cat_cell(rd, "sex", "male")))
    L.append(row3("Sex=Other", r"Other/unknown sex counts \par (Categorical)",
                  sex_other_cell(ov), sex_other_cell(nr), sex_other_cell(rd)))
    L.append(row3("State=DE-NW", r"Patients from DE-NW region (Categorical)",
                  cat_cell(ov, "state", "DE-NW"), cat_cell(nr, "state", "DE-NW"), cat_cell(rd, "state", "DE-NW")))

    def others_cell(g):
        n = sum(1 for p in g if p.get("state") not in (None, "DE-NW"))
        pct = 100.0 * n / len(g) if g else 0.0
        return f"{n} ({pct:.1f}\\%)"
    L.append(row3("State=Others", r"Patients from other regions (Categorical)",
                  others_cell(ov), others_cell(nr), others_cell(rd)))

    L.append(r"\multicolumn{5}{|l|}{\textbf{Primary Diagnosis}} \\")
    L.append(r"\hline")
    for dx in DIAGNOSIS_ORDER:
        L.append(row3(f"Diagnosis={dx}", r"Primary tumor site (Categorical)",
                      cat_cell(ov, "diagnosis", dx), cat_cell(nr, "diagnosis", dx), cat_cell(rd, "diagnosis", dx)))

    L.append(r"\multicolumn{5}{|l|}{\textbf{Healthcare Utilization Records}} \\")
    L.append(r"\hline")
    L.append(row3("Number of Prior Hospitalizations", r"Count of previous inpatient stays \par Median (IQR)",
                  median_cell(ov, lambda p: prior_get(p, "count_prev_stays")),
                  median_cell(nr, lambda p: prior_get(p, "count_prev_stays")),
                  median_cell(rd, lambda p: prior_get(p, "count_prev_stays"))))
    L.append(row3("Length of Previous Hospital Stays", r"Duration in days of past admissions \par Median (IQR)",
                  median_cell(ov, lambda p: prior_get(p, "avg_length_prev_stays")),
                  median_cell(nr, lambda p: prior_get(p, "avg_length_prev_stays")),
                  median_cell(rd, lambda p: prior_get(p, "avg_length_prev_stays"))))
    L.append(row3("Avg. Days Between Visits", r"Avg. interval between prior interactions \par Median (IQR)",
                  median_cell(ov, lambda p: prior_get(p, "avg_day_between_visits")),
                  median_cell(nr, lambda p: prior_get(p, "avg_day_between_visits")),
                  median_cell(rd, lambda p: prior_get(p, "avg_day_between_visits"))))
    L.append(row3("Total Procedures Performed", r"Sum of all documented procedures \par Median (IQR)",
                  median_cell(ov, lambda p: prior_get(p, "total_procedures_performed")),
                  median_cell(nr, lambda p: prior_get(p, "total_procedures_performed")),
                  median_cell(rd, lambda p: prior_get(p, "total_procedures_performed"))))
    L.append(row3("Length of Stay", r"Stay length in current admission \par Median (IQR)",
                  median_cell(ov, lambda p: p["stay"].get("duration_stay") if isinstance(p["stay"], dict) else None),
                  median_cell(nr, lambda p: p["stay"].get("duration_stay") if isinstance(p["stay"], dict) else None),
                  median_cell(rd, lambda p: p["stay"].get("duration_stay") if isinstance(p["stay"], dict) else None)))

    L.append(r"\multicolumn{5}{|l|}{\textbf{Cohort Characteristics}} \\")
    L.append(r"\hline")
    L.append(row3("Encounters in Sequence", r"Retained encounters per patient \par Mean (SD)",
                  cont_cell(ov, lambda p: p["n_encounters_seq"]),
                  cont_cell(nr, lambda p: p["n_encounters_seq"]),
                  cont_cell(rd, lambda p: p["n_encounters_seq"])))
    L.append(row3("Conditions per Patient", r"Documented conditions across sequence \par Median (IQR)",
                  median_cell(ov, lambda p: p["n_conditions"]),
                  median_cell(nr, lambda p: p["n_conditions"]),
                  median_cell(rd, lambda p: p["n_conditions"])))
    L.append(row3("Emergency Department Visits", r"Number of emergency encounters \par Median (IQR)",
                  median_cell(ov, lambda p: prior_get(p, "EMER_visits")),
                  median_cell(nr, lambda p: prior_get(p, "EMER_visits")),
                  median_cell(rd, lambda p: prior_get(p, "EMER_visits"))))

    L.append(r"\end{tabular}")
    L.append(r"\end{table*}")
    return "\n".join(L)


def build_text(groups) -> str:
    ov, nr, rd = groups["Overall"], groups["Not Readmitted"], groups["Readmitted"]
    out = []
    out.append("=" * 78)
    out.append(f"Table 1 preview  (Overall n={len(ov)} | Not Readmitted n={len(nr)} | Readmitted n={len(rd)})")
    out.append("=" * 78)
    hdr = f"{'Feature':<34}{'Overall':<15}{'NotReadmit':<15}{'Readmit':<15}"
    out.append(hdr)
    out.append("-" * 78)

    def line(label, c_ov, c_nr, c_rd):
        c = lambda s: s.replace("\\%", "%").replace("\\", "")
        out.append(f"{label:<34}{c(c_ov):<15}{c(c_nr):<15}{c(c_rd):<15}")

    line("Age", cont_cell(ov, lambda p: p["age"]), cont_cell(nr, lambda p: p["age"]), cont_cell(rd, lambda p: p["age"]))
    line("Sex=Female", cat_cell(ov, "sex", "female"), cat_cell(nr, "sex", "female"), cat_cell(rd, "sex", "female"))
    line("Sex=Male", cat_cell(ov, "sex", "male"), cat_cell(nr, "sex", "male"), cat_cell(rd, "sex", "male"))
    line("Sex=Other", sex_other_cell(ov), sex_other_cell(nr), sex_other_cell(rd))
    line("State=DE-NW", cat_cell(ov, "state", "DE-NW"), cat_cell(nr, "state", "DE-NW"), cat_cell(rd, "state", "DE-NW"))
    out.append("- Primary Diagnosis -")
    for dx in DIAGNOSIS_ORDER:
        line(f"  {dx}", cat_cell(ov, "diagnosis", dx), cat_cell(nr, "diagnosis", dx), cat_cell(rd, "diagnosis", dx))
    out.append("- Healthcare Utilization (Median, IQR) -")
    line("Prior Hospitalizations", median_cell(ov, lambda p: prior_get(p, "count_prev_stays")),
         median_cell(nr, lambda p: prior_get(p, "count_prev_stays")), median_cell(rd, lambda p: prior_get(p, "count_prev_stays")))
    line("Length of Previous Stays", median_cell(ov, lambda p: prior_get(p, "avg_length_prev_stays")),
         median_cell(nr, lambda p: prior_get(p, "avg_length_prev_stays")), median_cell(rd, lambda p: prior_get(p, "avg_length_prev_stays")))
    line("Avg. Days Between Visits", median_cell(ov, lambda p: prior_get(p, "avg_day_between_visits")),
         median_cell(nr, lambda p: prior_get(p, "avg_day_between_visits")), median_cell(rd, lambda p: prior_get(p, "avg_day_between_visits")))
    line("Total Procedures", median_cell(ov, lambda p: prior_get(p, "total_procedures_performed")),
         median_cell(nr, lambda p: prior_get(p, "total_procedures_performed")), median_cell(rd, lambda p: prior_get(p, "total_procedures_performed")))
    line("Length of Stay", median_cell(ov, lambda p: p["stay"].get("duration_stay") if isinstance(p["stay"], dict) else None),
         median_cell(nr, lambda p: p["stay"].get("duration_stay") if isinstance(p["stay"], dict) else None),
         median_cell(rd, lambda p: p["stay"].get("duration_stay") if isinstance(p["stay"], dict) else None))
    out.append("- Cohort Characteristics -")
    line("Encounters in Seq (mean,SD)", cont_cell(ov, lambda p: p["n_encounters_seq"]),
         cont_cell(nr, lambda p: p["n_encounters_seq"]), cont_cell(rd, lambda p: p["n_encounters_seq"]))
    line("Conditions/Patient (med,IQR)", median_cell(ov, lambda p: p["n_conditions"]),
         median_cell(nr, lambda p: p["n_conditions"]), median_cell(rd, lambda p: p["n_conditions"]))
    line("ED Visits (med,IQR)", median_cell(ov, lambda p: prior_get(p, "EMER_visits")),
         median_cell(nr, lambda p: prior_get(p, "EMER_visits")), median_cell(rd, lambda p: prior_get(p, "EMER_visits")))
    out.append("=" * 78)
    return "\n".join(out)


def main(data_folder, output_folder=None):
    patients = aggregate_patients(data_folder)
    groups = split_groups(patients)

    out_dir = Path(output_folder or data_folder)
    out_dir.mkdir(parents=True, exist_ok=True)

    latex = build_latex(groups)
    text = build_text(groups)

    (out_dir / "Table1.tex").write_text(latex, encoding="utf-8")
    (out_dir / "Table1_preview.txt").write_text(text, encoding="utf-8")

    print("\n" + text)
    print(f"\nLaTeX written to: {out_dir / 'Table1.tex'}")
    print(f"Preview written to: {out_dir / 'Table1_preview.txt'}")
    return latex, text


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_FOLDER = PROJECT_ROOT / "src" / "data" / "temporal_primary_case_control"
DEFAULT_OUTPUT_FOLDER = PROJECT_ROOT / "src" / "utils"


if __name__ == "__main__":
    if len(sys.argv) >= 2:
        data_folder = sys.argv[1]
        output_folder = sys.argv[2] if len(sys.argv) > 2 else None
    else:
        data_folder = str(DEFAULT_DATA_FOLDER)
        output_folder = str(DEFAULT_OUTPUT_FOLDER)
        print(f"[IDE mode] Using default data folder: {data_folder}")

    main(data_folder, output_folder)
