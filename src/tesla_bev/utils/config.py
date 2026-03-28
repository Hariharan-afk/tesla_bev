from pathlib import Path
import yaml


def load_yaml_config(config_path: str | Path):
    config_path = Path(config_path)
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config