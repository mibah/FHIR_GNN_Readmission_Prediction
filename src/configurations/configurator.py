from pathlib import Path

from src.configurations.training_config import parse_config


class Configurator:
    def __init__(self):
        print("init")

    def get_config(self, config_path, optional_path=None):
        if optional_path is not None:
            base_path = Path(__file__).resolve().parent
            relative_config_path = base_path / optional_path
            return parse_config(str(relative_config_path))
        else:
            return parse_config(config_path)
