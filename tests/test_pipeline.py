"""
test_pipeline.py — Unit tests for the data processing and feature engineering pipeline.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from src.config_loader import load_config
from src.process_data import engineer_features


@pytest.fixture(scope="module")
def cfg():
    """Load config once for all tests in this module."""
    return load_config()


@pytest.fixture()
def sample_df() -> pd.DataFrame:
    """
    Synthetic single-zone demand DataFrame with 180 consecutive hourly records.
    Demand pattern: demand = hour_of_day (0..23 repeating).
    180 hours ensures lag_168 values are available.
    """
    start = datetime(2026, 1, 1, 0, 0, 0)
    hours = [start + timedelta(hours=i) for i in range(180)]
    return pd.DataFrame({
        "pickup_hour": hours,
        "PULocationID": [1] * 180,
        "demand": [h.hour for h in hours],
    })


def test_engineer_features_columns(sample_df, cfg):
    """All expected output columns must be present."""
    result = engineer_features(sample_df, cfg)
    expected = [
        "pickup_hour", "PULocationID", "demand",
        "hour", "day_of_week", "is_weekend", "month",
        "demand_lag_1", "demand_lag_24", "demand_lag_168",
        "rolling_mean_3h", "rolling_mean_24h",
    ]
    for col in expected:
        assert col in result.columns, f"Missing expected column: {col}"


def test_engineer_features_time_values(sample_df, cfg):
    """Time feature values must match the source datetime."""
    result = engineer_features(sample_df, cfg)
    start = datetime(2026, 1, 1, 0, 0, 0)
    assert result.loc[0, "hour"] == start.hour
    assert result.loc[0, "day_of_week"] == start.weekday()
    assert result.loc[0, "month"] == start.month


def test_engineer_features_is_weekend(sample_df, cfg):
    """is_weekend must be 1 for Saturday/Sunday rows and 0 otherwise."""
    result = engineer_features(sample_df, cfg)
    weekends = result[result["day_of_week"].isin([5, 6])]["is_weekend"]
    weekdays = result[result["day_of_week"].isin(range(5))]["is_weekend"]
    assert (weekends == 1).all()
    assert (weekdays == 0).all()


def test_engineer_features_lag_values(sample_df, cfg):
    """Lag features must reference the correct historical row demands."""
    result = engineer_features(sample_df, cfg)
    # lag_1 at row 1 should equal the demand at row 0
    assert result.loc[1, "demand_lag_1"] == result.loc[0, "demand"]
    # lag_24 at row 24 should equal the demand at row 0
    assert result.loc[24, "demand_lag_24"] == result.loc[0, "demand"]
    # lag_168 at row 168 should equal the demand at row 0
    assert result.loc[168, "demand_lag_168"] == result.loc[0, "demand"]


def test_engineer_features_rolling_mean(sample_df, cfg):
    """Rolling 3h mean at row 3 must equal mean of rows 0, 1, 2 (shift-1 applied)."""
    result = engineer_features(sample_df, cfg)
    expected = np.mean([result.loc[0, "demand"], result.loc[1, "demand"], result.loc[2, "demand"]])
    assert pytest.approx(result.loc[3, "rolling_mean_3h"]) == expected


def test_engineer_features_nans_at_warmup(sample_df, cfg):
    """Initial rows must be NaN before enough history is available."""
    result = engineer_features(sample_df, cfg)
    assert pd.isna(result.loc[0, "demand_lag_1"])
    assert pd.isna(result.loc[23, "demand_lag_24"])
    assert pd.isna(result.loc[167, "demand_lag_168"])
    assert pd.isna(result.loc[2, "rolling_mean_3h"])


def test_engineer_features_no_cross_zone_bleed(cfg):
    """Lag features must not bleed across different PULocationIDs."""
    start = datetime(2026, 1, 1, 0, 0, 0)
    hours = [start + timedelta(hours=i) for i in range(50)]

    df = pd.DataFrame({
        "pickup_hour": hours * 2,
        "PULocationID": [1] * 50 + [2] * 50,
        "demand": list(range(50)) + list(range(100, 150)),
    })
    result = engineer_features(df, cfg)

    zone1 = result[result["PULocationID"] == 1].reset_index(drop=True)
    zone2 = result[result["PULocationID"] == 2].reset_index(drop=True)

    # At row index 1 within zone2, lag_1 must come from zone2's row 0 (demand=100), not zone1
    assert zone2.loc[1, "demand_lag_1"] == 100.0
    assert zone1.loc[1, "demand_lag_1"] == 0.0
