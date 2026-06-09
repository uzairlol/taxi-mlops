"""
config_loader.py — Central configuration loader with Pydantic validation.

Reads config.yaml from the project root and exposes typed, validated
settings objects for use across all pipeline modules.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator

# ─────────────────────────────────────────────────────────────────────────────
# Sub-models
# ─────────────────────────────────────────────────────────────────────────────

class DataConfig(BaseModel):
    raw_file: str
    processed_file: str
    monitoring_log: str
    feature_store_db: str
    start_date: str
    end_date: str
    split_date: str
    min_zone_id: int = Field(ge=1)
    max_zone_id: int = Field(ge=1)
    feature_store_ttl_hours: int = Field(ge=1)

    @field_validator("max_zone_id")
    @classmethod
    def max_must_exceed_min(cls, v: int, info: object) -> int:
        data = getattr(info, "data", {})
        if "min_zone_id" in data and v <= data["min_zone_id"]:
            raise ValueError("max_zone_id must be greater than min_zone_id")
        return v


class OptunaSearchSpace(BaseModel):
    n_estimators: tuple[int, int]
    max_depth: tuple[int, int]
    learning_rate: tuple[float, float]
    subsample: tuple[float, float]
    colsample_bytree: tuple[float, float]


class OptunaConfig(BaseModel):
    enabled: bool = True
    n_trials: int = Field(ge=1)
    timeout_seconds: int | None = None
    search_space: OptunaSearchSpace


class ModelDefaults(BaseModel):
    n_estimators: int
    max_depth: int
    learning_rate: float
    subsample: float
    colsample_bytree: float


class ModelConfig(BaseModel):
    output_path: str
    mlflow_experiment: str
    mlflow_registered_model: str
    random_state: int
    defaults: ModelDefaults
    optuna: OptunaConfig


class FeaturesConfig(BaseModel):
    target: str
    columns: list[str]
    lag_hours: list[int]
    rolling_windows: list[int]


class ApiConfig(BaseModel):
    host: str
    port: int


class SimulationConfig(BaseModel):
    api_url: str
    default_delay_seconds: float


class AppConfig(BaseModel):
    data: DataConfig
    model: ModelConfig
    features: FeaturesConfig
    api: ApiConfig
    simulation: SimulationConfig


# ─────────────────────────────────────────────────────────────────────────────
# Loader
# ─────────────────────────────────────────────────────────────────────────────

_CONFIG_FILE_NAME = "config.yaml"
_cached_config: AppConfig | None = None


def _find_project_root() -> Path:
    """Walk up the directory tree until we find config.yaml."""
    current = Path(os.getcwd()).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / _CONFIG_FILE_NAME).exists():
            return candidate
    raise FileNotFoundError(
        f"Could not locate '{_CONFIG_FILE_NAME}' in '{current}' or any parent directory."
    )


def load_config(config_path: str | None = None, force_reload: bool = False) -> AppConfig:
    """
    Load and validate the application configuration from YAML.

    Args:
        config_path: Explicit path to config.yaml. If None, auto-discovers
                     by walking up from the current working directory.
        force_reload: If True, bypasses the in-process cache.

    Returns:
        Validated AppConfig instance.
    """
    global _cached_config

    if _cached_config is not None and not force_reload:
        return _cached_config

    if config_path:
        path = Path(config_path)
    else:
        root = _find_project_root()
        path = root / _CONFIG_FILE_NAME

    if not path.exists():
        raise FileNotFoundError(f"Config file not found at: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw: dict = yaml.safe_load(fh)

    _cached_config = AppConfig.model_validate(raw)
    return _cached_config


def get_config() -> AppConfig:
    """Convenience alias for load_config() — returns cached config."""
    return load_config()
