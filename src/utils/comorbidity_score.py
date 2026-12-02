import pandas as pd
from comorbidipy import comorbidity
import re


def extract_comorbid_codes(json_obj):
    main_class = json_obj["attributes"]["class"]
    nodes = json_obj.get("nodes", [])

    icd_codes = []
    for node in nodes:
        if "Condition:" in node["key"]:
            code = node["attributes"]["code"]

            if not (code == main_class or code.startswith(main_class + ".")):
                icd_codes.append(code)

    return icd_codes


def compute_score_for_patient(json_obj):
    patient_id = json_obj["attributes"]["patient_reference"]
    age = json_obj["attributes"]["demographics"]["Age"]
    codes = extract_comorbid_codes(json_obj)

    data = {"code": codes, "id": [0] * len(codes), "age": [age] * len(codes)}
    df = pd.DataFrame(data)

    if df.empty:
        return patient_id, 0

    df_out = comorbidity(df,
                         id="id",
                         code="code",
                         age="age",
                         score="charlson",
                         icd="icd10",
                         variant="shmi",
                         weighting="shmi",
                         assign0=True)

    score = df_out.loc[df_out["id"] == 0, "age_adj_comorbidity_score"].values[0]
    return patient_id, score


def compute_lace_score(patient_data: dict, charlson_score: int) -> tuple:
    attr = patient_data.get("attributes", {})
    stay = attr.get("stay", {})
    prior_util = attr.get("prior_utilization", {})

    patient_id = attr.get("patient_reference")
    length_stay = stay.get("duration_stay", 0)
    encounter_type = (stay.get("encounter_type") or "").upper()
    emer_visits = prior_util.get("EMER_visits", 0)

    if length_stay == 1:
        L = 1
    elif length_stay == 2:
        L = 2
    elif length_stay == 3:
        L = 3
    elif length_stay == 4:
        L = 4
    elif 5 <= length_stay <= 6:
        L = 5
    elif 7 <= length_stay <= 13:
        L = 6
    elif length_stay >= 14:
        L = 7
    else:
        L = 0

    A = 3 if encounter_type == "IMP" or encounter_type == "EMER" or encounter_type.startswith("EM") else 0

    if charlson_score == 0:
        C = 0
    elif charlson_score == 1:
        C = 1
    elif charlson_score == 2:
        C = 2
    elif charlson_score == 3:
        C = 3
    else:
        C = 5

    if emer_visits == 0:
        E = 0
    elif emer_visits == 1:
        E = 1
    elif emer_visits == 2:
        E = 2
    elif emer_visits == 3:
        E = 3
    else:
        E = 4

    lace_score = L + A + C + E
    return patient_id, lace_score
