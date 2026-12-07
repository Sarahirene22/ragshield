"""Configuration loading, path resolution and seeding.

Every other module gets its settings from here, so behaviour is controlled
from one place (configs/default.yaml).
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import yaml

# src/ragshield/config.py -> parents[2] is the repository root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"
RESULTS_ENV_VAR = "RAGSHIELD_RESULTS_DIR"
DB_ENV_VAR = "RAGSHIELD_DB_PATH"


def in_colab() -> bool:
    """True when running inside Google Colab."""
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def load_config(path: str | Path | None = None) -> dict:
    """Load the YAML config and turn its relative paths into absolute ones.

    If the environment variable RAGSHIELD_RESULTS_DIR is set (the Colab
    notebook sets it to a Google Drive folder), it replaces paths.results_dir
    so results survive Colab disconnects.
    """
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    paths = cfg["paths"]
    override = os.environ.get(RESULTS_ENV_VAR)
    if override:
        paths["results_dir"] = override

    db_override = os.environ.get(DB_ENV_VAR)
    if db_override:
        paths["db_path"] = db_override

    for key, value in paths.items():
        p = Path(value)
        paths[key] = str(p if p.is_absolute() else PROJECT_ROOT / p)
    return cfg


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (when installed) for reproducibility."""
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
