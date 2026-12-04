import os
import random
from pathlib import Path

from ragshield.config import PROJECT_ROOT, RESULTS_ENV_VAR, load_config, set_seed


def test_config_has_expected_sections():
    cfg = load_config()
    for key in ("seed", "paths", "retrieval", "generation"):
        assert key in cfg
    assert cfg["generation"]["temperature"] == 0.0


def test_paths_are_absolute_and_inside_project():
    cfg = load_config()
    assert Path(cfg["paths"]["kb_pdfs_dir"]).is_absolute()
    assert Path(cfg["paths"]["kb_pdfs_dir"]).is_relative_to(PROJECT_ROOT)


def test_results_dir_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv(RESULTS_ENV_VAR, str(tmp_path))
    assert load_config()["paths"]["results_dir"] == str(tmp_path)


def test_results_dir_default_without_env(monkeypatch):
    monkeypatch.delenv(RESULTS_ENV_VAR, raising=False)
    assert load_config()["paths"]["results_dir"].endswith("results")


def test_set_seed_is_reproducible():
    set_seed(123)
    a = [random.random() for _ in range(3)]
    set_seed(123)
    b = [random.random() for _ in range(3)]
    assert a == b
