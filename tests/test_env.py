"""Smoke tests for environment and configuration."""

from pathlib import Path
from src.utils.config import load_config, resolve_device, set_global_seed


def test_required_packages_importable() -> None:
    import joblib  # noqa: F401
    import matplotlib  # noqa: F401
    import numpy  # noqa: F401
    import pandas  # noqa: F401
    import plotly  # noqa: F401
    import seaborn  # noqa: F401
    import sklearn  # noqa: F401
    import streamlit  # noqa: F401
    import torch  # noqa: F401
    import yaml  # noqa: F401


def test_config_loads_and_paths_exist() -> None:
    cfg = load_config("config.yaml")
    assert cfg["project"]["random_seed"] == 42
    assert cfg["experiment"]["methodology"] == "normal_only_train_curated"
    assert Path("src").is_dir()
    assert Path("dashboard").is_dir()
    assert Path("tests").is_dir()


def test_seed_and_device_resolution() -> None:
    set_global_seed(42)
    device = resolve_device("auto")
    assert device.type in {"cpu", "cuda"}
