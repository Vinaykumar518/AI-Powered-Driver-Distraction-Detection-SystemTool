from pathlib import Path
import yaml

def load_config(path="config/config.yaml"):
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)

def get_class_names(data_dir):
    return sorted([
        p.name for p in Path(data_dir).iterdir()
        if p.is_dir()
    ])
