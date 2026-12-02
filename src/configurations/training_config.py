import argparse
import dataclasses
import yaml
from typing import Dict, Any
from typing import Optional, List

def str2bool(self, v: str):
    return v.lower() == "true"

@dataclasses.dataclass
class TrainingConfig():
    seed: Optional[int] = None
    runseed: Optional[int] = None
    device: Optional[int] = None
    no_cuda: Optional[bool] = None
    dataset: Optional[str] = None
    model: Optional[str] = None
    pretrainer: Optional[str] = None
    model: Optional[str] = None
    pretrainer: Optional[str] = None

    log_filepath: Optional[str] = None
    log_to_wandb: Optional[bool] = None
    log_interval: Optional[int] = None
    project_name: Optional[str] = None
    run_name: Optional[str] = None
    val_interval: Optional[int] = None
    verbose: Optional[bool] = None

    eval_train: Optional[bool] = None
    input_data_dir: Optional[str] = None
    save_model: Optional[bool] = None
    input_model_file: Optional[str] = None
    output_model_dir: Optional[str] = None
    num_workers: Optional[str] = None
    optimizer_name: Optional[str] = None
    split: Optional[str] = None
    batch_size: Optional[int] = None
    epochs: Optional[int] = None
    epochs_save: Optional[int] = None
    lr: Optional[float] = None
    weight_decay: Optional[float] = None
    gnn_type: Optional[str] = None
    num_layer: Optional[int] = None
    emb_dim: Optional[int] = None
    dropout_ratio: Optional[float] = None
    graph_pooling: Optional[str] = None
    JK: Optional[str] = None
    aggr: str = "add"
    context_drop: Optional[List[str]] = None
    task: str = "graph"
    test_percentage: float = 0.15

    num_epoch: Optional[int] = 50
    hidden_channels: Optional[int] = 64
    default_feature_size: Optional[int] = 50
    refresh_graph: Optional[bool] = True
    with_features: Optional[bool] = True
    super_node: Optional[bool] = True
    num_class: Optional[int] = 2
    heads: Optional[int] = 2
    data_split: Optional[str] = "kfold"
    k_folds: Optional[int] = 3
    embedding_type: Optional[str] = "bfarm"


    embedding_path_name: str = "./embeddings/100_patient_classification/embeddings_dict.pkl"
    data_set_name: str = "100_patient_classification"
    embedding_out_path: str = "./embeddings"
    config_file: Optional[str] = None


def parse_config(config_path) -> TrainingConfig:
    parser = argparse.ArgumentParser()

    parser.add_argument("--config_file", type=str, default=config_path, help="Path to YAML config file")

    parser.add_argument("--num_epoch", type=int, default=50)
    parser.add_argument("--hidden_channels", type=int, default=64)
    parser.add_argument("--default_feature_size", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument("--refresh_graph", type=str2bool, default=True)
    parser.add_argument("--with_features", type=str2bool, default=True)
    parser.add_argument("--super_node", type=str2bool, default=True)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--runseed", type=int, default=0)
    parser.add_argument("--no_cuda", type=str2bool, default=False, help="Disable CUDA")
    parser.add_argument(
        "--pretrainer",
        type=str,
        default="Pretrainer_1",
        choices=["Pretrainer_1", "Pretrainer_2"],
    )

    parser.add_argument("--log_filepath", type=str, default="./log/")
    parser.add_argument("--log_to_wandb", type=str2bool, default=True)
    parser.add_argument("--log_interval", default=10, type=int, help="Log every n steps")
    parser.add_argument("--val_interval", default=1, type=int, help="Validation frequency")
    parser.add_argument("--project_name", default="FHIR", type=str, help="Project name in wandb")
    parser.add_argument("--run_name", type=str, help="Run name in wandb")
    parser.add_argument("--verbose", type=str2bool, default=False)

    parser.add_argument("--save_model", type=str2bool, default=True)
    parser.add_argument("--input_model_file", type=str, default="")
    parser.add_argument("--output_model_dir", type=str, default="./saved_models/")

    parser.add_argument("--embedding_path_name", type=str,
                        default="./embeddings/100_patient_classification/embeddings_dict.pkl")
    parser.add_argument("--data_set_name", type=str, default="100_patient_classification")
    parser.add_argument("--dataset", type=str, default="bace")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--num_class", type=int, default=2)

    parser.add_argument("--optimizer_name", type=str, default="adam")
    parser.add_argument("--split", type=str, default="scaffold")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--epochs_save", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0)

    parser.add_argument("--gnn_type", type=str, default="gin")
    parser.add_argument("--num_layer", type=int, default=5)
    parser.add_argument("--heads", type=int, default=10)
    parser.add_argument("--emb_dim", type=int, default=300)
    parser.add_argument("--dropout_ratio", type=float, default=0.5)
    parser.add_argument("--test_percentage", type=float, default=0.15)
    parser.add_argument("--graph_pooling", type=str, default="mean")
    parser.add_argument("--task", type=str, default="graph")
    parser.add_argument("--data_split", type=str, default="kfold")
    parser.add_argument("--k_folds", type=int, default=5)
    parser.add_argument(
        "--JK",
        type=str,
        default="last",
        choices=["last", "sum", "max", "concat"],
        help="How node features across layers are combined.",
    )
    parser.add_argument("--aggr", type=str, default="add")
    parser.add_argument("--context_drop", nargs="+", default=[], help="List of context drop values")
    parser.add_argument("--embedding_type", type=str, default="bfarm")
    args = parser.parse_args()

    config_from_yaml = {}
    if args.config_file:
        with open(args.config_file, "r") as file:
            config_from_yaml = yaml.safe_load(file)

    combined_config = vars(args)
    if args.config_file:
        for key, value in config_from_yaml.items():
            combined_config[key] = value
    else:
        for key, value in vars(args).items():
            if key not in combined_config or combined_config[key] is None:
                combined_config[key] = value


    return TrainingConfig(**combined_config)
