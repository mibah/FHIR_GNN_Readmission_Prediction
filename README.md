# Graph Neural Networks on Temporal FHIR Encounter Graphs for 30-Day Readmission Prediction

[![Paper](https://img.shields.io/badge/JMIR%20AI-10.2196%2F107694-16326b)](https://doi.org/10.2196/107694)
[![Project page](https://img.shields.io/badge/project-page-2ea44f)](https://mibah.github.io/FHIR_GNN_Readmission_Prediction/)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

Code for **"Graph Neural Networks on Temporal FHIR Encounter Graphs for All-Cause 30-Day Readmission Prediction in Patients With Solid Tumors"** (Bahn et al., JMIR AI, 2026).

Each patient is represented as a sequence of FHIR encounter graphs (Encounter, Condition and Procedure nodes plus observation embeddings). A graph encoder embeds each encounter, a GRU runs over the encounters in time order, and a classifier predicts all-cause readmission within 30 days. Eight graph encoders (GCN, GAT, GIN, GraphSAGE, RGCN, HGT, HGCN and an MLP without message passing) are compared with tabular baselines (gradient boosting, random forest, AdaBoost, logistic regression) and the LACE score.

**Project page:** https://mibah.github.io/FHIR_GNN_Readmission_Prediction/

## Data

The clinical data (University Hospital Essen) are not public and **not part of this repository**. No patient data, derived files, checkpoints or result files are included. [`examples/README_expected_input.md`](examples/README_expected_input.md) describes the input format in detail. [`examples/example_graph.json`](examples/example_graph.json) shows the bare structure and [`examples/example_graph_full.json`](examples/example_graph_full.json) a complete example with made-up values, so you can build a mock data set and run the code on it.

## Quick start

```bash
pip install -r src/requirements.txt
cd src
python review_experiments.py --steps models gnn_tuning search downstream stats
```

| step | what it does |
|---|---|
| `models` | LACE score |
| `gnn_tuning`, `search` | hyperparameter search and final models (tree-based and graph-based) |
| `downstream` | structural controls and context length for GCN-GRU |
| `stats` | confidence intervals, paired comparisons, predictive values |
| `late_codes`, `split_tests`, `inserts`, `extra`, `fig_descriptives`, `pca` | further analyses, tables and figures |

Without `--steps` the first five steps run, including model training, and stored outputs are overwritten. Paths and settings are in `src/review/common.py` (`PARAMS`). The runners log to Weights & Biases by default; set `use_wandb` to `False` to run without it.

## Repository layout

```
docs/index.html             project page (GitHub Pages, served from /docs)
examples/                   input format + example patient graphs (made-up values)
src/
  review_experiments.py     entry point
  review/                   experiments, statistics, tables and figures
  nn_models/                the eight graph encoders + GRU
  tree_models/              tabular baselines
  utils/                    data loading, code mappers, LACE / Charlson, Table 1
  configurations/           training settings
```

## Code overview

### Entry point and shared code

| file | what it does | in the manuscript |
|---|---|---|
| `review_experiments.py` | Runs the steps listed above. | all computed results |
| `review/common.py` | Paths and settings, loading of the patient files, the patient level split into blocks of 100 patients for five split seeds, the store for predictions, metric functions and bootstrap helpers. | Model Training and Evaluation |
| `review/features.py` | Tabular feature sets for the baselines, built from the same window of up to five encounters as the graph models. | Models and Baselines; Table 2 baselines |
| `review/zoo.py` | Training loop shared by the eight graph models on the same split, and the alterations of the graph input (edges removed, shuffled, random, added between encounters, encounter order shuffled). | Model Training and Evaluation; Structural Control Experiments |
| `review/gin_core.py` | Builds the per-encounter graphs (Encounter, Condition and Procedure nodes with their edges) from the batches and caches them as tensors. | Patient FHIR Graphs |

### Graph models

| file | what it does | in the manuscript |
|---|---|---|
| `nn_models/GAT_temporal_eval.py` | GAT encoder over the nodes of each encounter, mean pooling to one embedding per encounter, concatenation with the observation embedding and the time interval, GRU over the encounters, classifier. | Models and Baselines; Table 2 (GAT-GRU) |
| `nn_models/GCN_temporal_eval.py` | GCN encoder over the nodes of each encounter, mean pooling to one embedding per encounter, concatenation with the observation embedding and the time interval, GRU over the encounters, classifier. | Models and Baselines; Table 2 (GCN-GRU) |
| `nn_models/GIN_temporal_eval.py` | GIN encoder over the nodes of each encounter, mean pooling to one embedding per encounter, concatenation with the observation embedding and the time interval, GRU over the encounters, classifier. | Models and Baselines; Table 2 (GIN-GRU) |
| `nn_models/SAGE_temporal_eval.py` | GraphSAGE encoder over the nodes of each encounter, mean pooling to one embedding per encounter, concatenation with the observation embedding and the time interval, GRU over the encounters, classifier. | Models and Baselines; Table 2 (SAGE-GRU) |
| `nn_models/MLP_temporal_eval.py` | MLP without message passing encoder over the nodes of each encounter, mean pooling to one embedding per encounter, concatenation with the observation embedding and the time interval, GRU over the encounters, classifier. | Models and Baselines; Table 2 (MLP-GRU) |
| `nn_models/RGCN_temporal_eval.py` | RGCN encoder over the nodes of each encounter, mean pooling to one embedding per encounter, concatenation with the observation embedding and the time interval, GRU over the encounters, classifier. | Models and Baselines; Table 2 (RGCN-GRU) |
| `nn_models/HGT_temporal_eval.py` | HGT encoder over the nodes of each encounter, mean pooling to one embedding per encounter, concatenation with the observation embedding and the time interval, GRU over the encounters, classifier. | Models and Baselines; Table 2 (HGT-GRU) |
| `nn_models/DynamicHGCN_temporal_eval.py` | HGCN encoder over the nodes of each encounter, mean pooling to one embedding per encounter, concatenation with the observation embedding and the time interval, GRU over the encounters, classifier. | Models and Baselines; Table 2 (HGCN-GRU) |

| runner | what it does | in the manuscript |
|---|---|---|
| `sup_graph_gat_temporal_runner_eval.py` | Builds the per-encounter inputs of the GAT model and defines its training and evaluation loop. | Table 2 (GAT-GRU), Appendices 1 and 2 |
| `sup_graph_gcn_temporal_runner_eval.py` | Builds the per-encounter inputs of the GCN model and defines its training and evaluation loop. | Table 2 (GCN-GRU), Appendices 1 and 2 |
| `sup_graph_gin_temporal_runner_v5_real_split_eval.py` | Builds the per-encounter inputs of the GIN model and defines its training and evaluation loop. | Table 2 (GIN-GRU), Appendices 1 and 2 |
| `sup_graph_sage_temporal_runner_eval.py` | Builds the per-encounter inputs of the GraphSAGE model and defines its training and evaluation loop. | Table 2 (SAGE-GRU), Appendices 1 and 2 |
| `sup_graph_mlp_temporal_runner_eval.py` | Builds the per-encounter inputs of the MLP without message passing model and defines its training and evaluation loop. | Table 2 (MLP-GRU), Appendices 1 and 2 |
| `sup_graph_rgcn_temporal_runner_eval.py` | Builds the per-encounter inputs of the RGCN model and defines its training and evaluation loop. | Table 2 (RGCN-GRU), Appendices 1 and 2 |
| `sup_graph_hgt_temporal_runner_eval.py` | Builds the per-encounter inputs of the HGT model and defines its training and evaluation loop. | Table 2 (HGT-GRU), Appendices 1 and 2 |
| `sup_graph_hgcn_temporal_runner_eval.py` | Builds the per-encounter inputs of the HGCN model and defines its training and evaluation loop. | Table 2 (HGCN-GRU), Appendices 1 and 2 |

### Baselines

| file | what it does | in the manuscript |
|---|---|---|
| `tree_models/TemporalTree_v4_strict_gnn_comparable_eval.py` | Turns one patient file into one table row (observation values per encounter position, time offsets, patient and stay fields) for the tabular baselines. | Models and Baselines; Table 2 |
| `review/exp_models.py` | Defines the tabular models (GradientBoost, RandomForest, AdaBoost, logistic regression) and computes the LACE score predictions, with the emergency component counted over the 6 months before the end of the index encounter among the encounters in the patient file and capped at 4. Step `models`. | Table 2 and Multimedia Appendices 1 and 4 (LACE row), Models and Baselines |
| `utils/comorbidity_score.py` | Age adjusted Charlson index and the LACE score from the patient graph. The emergency component is replaced by the 6 month count in `review/exp_models.py`. | Models and Baselines (LACE) |

### Training, search and final models

| file | what it does | in the manuscript |
|---|---|---|
| `review/exp_gnn_tuning.py` | Step `gnn_tuning`. For each graph model the default and four neighboring configurations (learning rate divided and multiplied by 3, 32 and 128 hidden channels) on the primary split. | Multimedia Appendix 2 |
| `review/exp_search.py` | Step `search`. Tabular and regression models: default and five neighboring configurations, selection on validation AUC, final models on five splits. Graph models: sixth configuration (dropout 0.3), selection on validation AUC, final models on five splits. | Model Training and Evaluation; Table 2; Multimedia Appendix 2 |
| `review/exp_downstream.py` | Step `downstream`. GCN-GRU with altered graph input on five splits, with the number of input encounters limited to 1 to 5, and five random initializations on the primary split. | Table 4, Figure 5, Table 6, Paired Comparison and Repeated Splits (variation between initializations) |
| `review/exp_late_codes.py` | Step `late_codes`. Removes Condition nodes dated after the end of the index encounter and retrains GCN-GRU. | Structural Control Experiments (input timing) |
| `review/exp_split_tests.py` | Step `split_tests`. DeLong test of the difference in AUC between GCN-GRU and GradientBoost without and with codes on each of the five splits. | Paired Comparison and Repeated Splits |

### Statistics and tables

| file | what it does | in the manuscript |
|---|---|---|
| `review/exp_stats.py` | Step `stats`. Bootstrap intervals on the primary split, metrics per split, mean and SD over five splits, paired AUC differences (DeLong and bootstrap), SD between initializations, predictive values at assumed prevalences. | Table 2, Table 3, Paired Comparison and Repeated Splits, Prevalence, Multimedia Appendices 1 and 4 |
| `review/make_inserts.py` | Step `inserts`. Builds the tables and figures from the stored predictions and results, including the subgroup analysis. | Tables 2, 3, 4, 5 and 6, Figures 4 and 5, Multimedia Appendix 1 |
| `review/extra_analyses.py` | Step `extra`. LACE, GCN-GRU and GradientBoost on inpatient index encounters, model selection on mean validation AUC, test AUC without patients from the validation set of the primary split, AUC by number of input encounters, count of nodes dated after the end of the index encounter, encounter classes in the input window and as index encounter, sensitivity analysis by type of the readmitting contact, change in test AUC by the hyperparameter search and the range of the SD between splits. | Model Training and Evaluation; Results (inpatient index, strata, planned readmissions); Multimedia Appendix 3 |
| `utils/generate_table1_v2.py` | Table 1 from the patient files. | Table 1 |

### Descriptive analyses

| file | what it does | in the manuscript |
|---|---|---|
| `descripte_temporal_paper1_section_b_no_hr_lower_left_appendix.py` | Distribution panels and the top-10 Cliff's delta forest plots of the clinical and the graph descriptors. | Figures 6 to 9 |
| `descriptive_temporal_clinical_v5_config.py` | Computes the clinical and contextual descriptors per patient. | Figures 6 and 8 |
| `descriptive_temporal_graph_v3_config.py` | Computes the graph descriptors per patient. | Figures 7 and 9 |
| `review/fig_descriptives.py` | Step `fig_descriptives`. Runs the three scripts above on the window of the five most recent encounters. | Figures 6 to 9 |
| `fancy_new_clean_readable_all_heatmaps.py` | Kolmogorov-Smirnov tests, point-biserial correlations and principal component analysis with varimax rotation of the descriptors. | Multimedia Appendix 5 |
| `review/exp_pca.py` | Step `pca`. Runs the script above on the five-encounter descriptors. | Multimedia Appendix 5 |

### Data loading and support

| file | what it does |
|---|---|
| `utils/data_loader.py` | Reads the patient files and builds the homogeneous and heterogeneous graph batches, node features from the code embeddings, and the patient level inputs. |
| `utils/graph_utils.py` | Helper functions for mapping patients to graphs and reading out the embeddings. |
| `utils/icd_mapper.py`, `utils/ops_mapper.py` | Map ICD-10-GM and OPS codes to categories. |
| `utils/batch_result_set.py` | Collects the outputs of a batch. |
| `utils/model_checkpoint_manager.py` | Keeps the checkpoint with the lowest validation loss. |
| `configurations/configurator.py`, `training_config.py`, `hetero_graph_config.py` and the `.yaml` files | Reading of the training settings used by the runners. |
| `requirements.txt` | Packages. |

## Citation

```bibtex
@article{bahn2026fhirgnn,
  title   = {Graph Neural Networks on Native FHIR Encounter Graphs
             for 30-Day Readmission Prediction},
  author  = {Bahn, Mikel and Eryilmaz, Bahadir and Schafer, Henning and
             Li, Meiji and Arzideh, Kamyar and Idrissi-Yaghir, Ahmad and
             Borys, Katarzyna and Hosch, Rene and Lodde, Georg and
             Friedrich, Christoph M. and Nensa, Felix},
  journal = {JMIR AI},
  year    = {2026},
  month   = dec,
  doi     = {10.2196/107694}
}
```

Access requests for the clinical data: Data-Governance@uk-essen.de. Ethics approval 2024Q354, University Hospital Essen.
