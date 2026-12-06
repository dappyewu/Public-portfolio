"""Small helpers for finding and reading the files in config/."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"


def load_yaml(name):
    with open(CONFIG_DIR / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_settings():
    return load_yaml("settings.yaml")


def path_from_root(relative):
    """Settings store paths relative to the repo root so the project can live anywhere."""
    return ROOT / relative
