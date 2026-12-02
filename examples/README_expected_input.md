# Expected input

The patient data cannot be shared. This section describes the input format in enough detail to build a small mock data set and run the code on it.

Two example files show the format. They contain made up values and are not derived from patient data.

- `example_graph.json` is the bare structure, two nodes and one edge.
- `example_graph_full.json` contains every field described below, with two encounters, codes, observation nodes and all patient level groups.

## Folder and file names

One JSON file per patient, all in one folder (`data/temporal_primary_case_control/`, set in `review/common.py`, `PARAMS["data_set_name"]`).

File name pattern: `<cancer group>_<patient id>_feature_graph.json`, for example `C34_1000001_feature_graph.json`. The cancer group is C34, C43 or C50. Patient and resource ids are pseudonymous numbers.

## File structure

Each file is a JSON object with three keys, `attributes`, `nodes` and `edges`.

### attributes (patient level)

| field | type | meaning |
|---|---|---|
| `class` | text | cancer group, `C34`, `C43` or `C50` |
| `patient_reference` | text | pseudonymous patient id |
| `readmission` | text | outcome label, `Yes` or `No` |
| `mortality` | text | status flag, `alive` for all patients in the data |
| `drg` | text | constant placeholder, `1fg` for all patients in the data |
| `demographics` | object | `Age` (integer), `Sex` (text, for example `female`), `State` (text, for example `DE-NW`) |
| `prior_utilization` | object | `total_procedures_performed`, `total_medication_count`, `avg_day_between_visits`, `EMER_visits`, `avg_length_prev_stays`, `count_prev_stays`, `count_diagnostic_report`, `organizations_involved` (all numbers, counts or averages over all contacts of the patient) |
| `stay` | object | `encounter_type` (text, an encounter class code as below, can be missing), `duration_stay` (days), `medication_count`, `servicerequest_count`, `observation_count` (integers), `readmission` (`Yes` or `No`) |

The loader (`utils/data_loader.py`) reads `class`, `patient_reference`, `readmission`, `demographics`, `prior_utilization` and `stay` into a patient level context vector. `review/zoo.py` (`CONTEXT_MASK`) keeps only the primary diagnosis (`class`), age, sex, state and the encounter class of the index stay, the same patient level variables as the tabular baselines, and sets all other columns, including all `prior_utilization` fields, to zero. The tabular baselines drop the same fields (`strict_drop` in `review/exp_models.py`). Categorical fields (`Sex`, `State`, `encounter_type`, `class`) are encoded by the loader, numeric fields are scaled by it.

### nodes

Each node is an object with a `key` and an `attributes` object. The key has the form `<Type>:<id>`.

| node type | key | attributes |
|---|---|---|
| Encounter | `Encounter:<id>` | `code` (FHIR encounter class, `AMB`, `IMP`, `EMER`, `PRENC` or `HH`), `encounter_start`, `encounter_end` (ISO 8601 with time zone offset), `mortality_status` (text, `alive` in the example), `time` (date), `label` (same as key) |
| Condition | `Condition:<id>` | `code` (ICD-10-GM), `time` (date), `label` |
| Procedure | `Procedure:<id>` | `code` (OPS), `time` (date), `label` |
| ObservationVitals | `ObservationVitals:<encounter id>` | `vector` (6 numbers), `slots`, `units`, `missing_value` (-1.0 marks a missing slot), `node_type`, `label` |
| ObservationLabor | `ObservationLabor:<encounter id>` | `vector` (10 numbers), `slots`, `units`, `missing_value`, `node_type`, `label` |

Observation slots, in vector order.

- Vitals: `heart_rate`, `respiratory_rate`, `temperature`, `spo2`, `bp_systolic`, `bp_diastolic`.
- Laboratory: `creatinine`, `urea`, `sodium`, `potassium`, `hemoglobin`, `leukocytes`, `thrombocytes`, `albumin`, `crp`, `egfr`.

The observation nodes carry the id of the encounter they belong to. A patient has up to five encounters in the model input (the latest five by start time, see `review/gin_core.py`). Older encounters can be present in the file and are ignored by the models. An encounter without observation nodes is allowed.

### edges

Each edge is an object with `source`, `target`, `key`, `undirected` (false) and an `attributes` object with a `label`. Source and target hold node keys.

| source | target | label |
|---|---|---|
| Condition | Encounter | `encounter` |
| Procedure | Encounter | `encounter` |
| Encounter | ObservationVitals | `has_observation` |
| Encounter | ObservationLabor | `has_observation` |

## Code embeddings

The node features of Condition and Procedure nodes are initialised from code embeddings. They are not part of this package and are not needed to run the code.

The runner loads one pickle per code type (paths in the runner, parameter `embedding_path`, keys `Condition`, `Procedure`, `ATC`). Each pickle is a Python dict that maps a code (text) to a float vector.

| type | key | vector |
|---|---|---|
| Condition | ICD-10-GM code, for example `C34.9` | numpy float32 array, up to 50 values |
| Procedure | OPS code, for example `8-542.11` | numpy float32 array, up to 50 values |
| ATC | ATC code | numpy float32 array, up to 50 values |

The node feature size is 50 (`default_feature_size`). All node features start as random Xavier uniform values. A code found in the dict overwrites the first values of its vector, a code that is not found keeps the random vector. A vector shorter than 50 values overwrites only its first positions.

To run the code with random initialisation, write an empty dict for each type.

```python
import pickle
for name in ("icd_embeddings_50.pkl", "ops2023_embeddings_50.pkl", "atc_embeddings_50.pkl"):
    pickle.dump({}, open(name, "wb"))
```

The embedding files used for the reported results hold one vector per ICD-10-GM, OPS and ATC code and hold no patient identifiers. They can be replaced by any vectors of the same format. Results will differ from the reported ones.

## What is not provided

- Patient files, derived batch files (`*.pkl`), model checkpoints and prediction files.
- The code that queries the hospital FHIR database and writes these files. The cohort and the graph content are described in the manuscript (Methods).

## Running on mock data

1. Build a folder with mock files in the format above and point `PARAMS["data_set_name"]` in `review/common.py` to it.
2. Set the embedding paths of the runner (`embedding_path`) to the files described above.
3. Run steps explicitly with `python review_experiments.py --steps <step names>` (see `README.md`). Without `--steps` the default runs all steps, including model training, and overwrites stored outputs.

A mock set needs both classes (`Yes` and `No`) and enough patients for the train, validation and test split. The split uses blocks of 100 patients (`review/common.py`).
