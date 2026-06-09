"""
process_data.py — Data pipeline: clean raw taxi trips, aggregate demand,
engineer lag/rolling features, and persist the feature matrix.
"""
from __future__ import annotations

import itertools
import logging
import os

import pandas as pd

from src.config_loader import AppConfig, get_config

logger = logging.getLogger(__name__)


def clean_and_aggregate_data(raw_path: str, cfg: AppConfig) -> pd.DataFrame:
    """
    Load raw taxi parquet, filter to valid date/zone range, aggregate to
    zone-hour demand counts, and zero-fill the complete grid.

    Args:
        raw_path: Path to the raw Parquet trip data file.
        cfg:      Validated application configuration.

    Returns:
        DataFrame with columns [pickup_hour, PULocationID, demand].
    """
    logger.info("Loading raw data from %s ...", raw_path)
    df: pd.DataFrame = pd.read_parquet(raw_path)

    logger.info("Cleaning raw data ...")
    df["tpep_pickup_datetime"] = pd.to_datetime(df["tpep_pickup_datetime"])

    start_date = pd.to_datetime(cfg.data.start_date)
    end_date = pd.to_datetime(cfg.data.end_date)

    initial_len: int = len(df)
    df = df[
        (df["tpep_pickup_datetime"] >= start_date)
        & (df["tpep_pickup_datetime"] <= end_date)
        & (df["PULocationID"] >= cfg.data.min_zone_id)
        & (df["PULocationID"] <= cfg.data.max_zone_id)
        & (df["trip_distance"] >= 0)
    ]
    logger.info(
        "Filtered %d invalid/out-of-bounds rows.  Remaining: %d",
        initial_len - len(df),
        len(df),
    )

    df["pickup_hour"] = df["tpep_pickup_datetime"].dt.floor("h")

    logger.info("Aggregating pickup counts per (hour, zone) ...")
    demand: pd.DataFrame = (
        df.groupby(["pickup_hour", "PULocationID"]).size().reset_index(name="demand")
    )

    logger.info("Constructing full zone-hour grid ...")
    unique_zones: list[int] = sorted(df["PULocationID"].unique().tolist())
    end_date_hourly = pd.to_datetime(cfg.data.end_date).floor("h")
    full_hours = pd.date_range(start=cfg.data.start_date, end=end_date_hourly, freq="h")

    grid = pd.DataFrame(
        list(itertools.product(full_hours, unique_zones)),
        columns=["pickup_hour", "PULocationID"],
    )

    merged: pd.DataFrame = pd.merge(grid, demand, on=["pickup_hour", "PULocationID"], how="left")
    merged["demand"] = merged["demand"].fillna(0).astype(int)
    logger.info("Total records in zero-filled grid: %d", len(merged))
    return merged


def engineer_features(df: pd.DataFrame, cfg: AppConfig) -> pd.DataFrame:
    """
    Engineer time-based, lag, and rolling features on the aggregated grid.
    Rolling statistics are shifted by 1 to prevent target leakage.

    Args:
        df:  Aggregated demand DataFrame from ``clean_and_aggregate_data``.
        cfg: Validated application configuration.

    Returns:
        DataFrame with all engineered feature columns appended.
    """
    logger.info("Engineering features ...")
    df = df.sort_values(by=["PULocationID", "pickup_hour"]).reset_index(drop=True)

    # Time features
    df["hour"] = df["pickup_hour"].dt.hour
    df["day_of_week"] = df["pickup_hour"].dt.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["month"] = df["pickup_hour"].dt.month

    # Lag features (grouped by zone to prevent cross-zone bleeding)
    logger.info("Creating lag features: %s hours", cfg.features.lag_hours)
    for lag in cfg.features.lag_hours:
        df[f"demand_lag_{lag}"] = df.groupby("PULocationID")["demand"].shift(lag)

    # Rolling statistics (shift-1 applied inside transform to prevent leakage)
    logger.info("Creating rolling features (windows: %s hours)", cfg.features.rolling_windows)
    for window in cfg.features.rolling_windows:
        df[f"rolling_mean_{window}h"] = df.groupby("PULocationID")["demand"].transform(
            lambda x, w=window: x.shift(1).rolling(window=w).mean()
        )

    return df


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s"
    )
    cfg = get_config()

    raw_file: str = cfg.data.raw_file
    processed_file: str = cfg.data.processed_file

    if not os.path.exists(raw_file):
        raise FileNotFoundError(f"Raw data file not found at: {raw_file}")

    os.makedirs(os.path.dirname(processed_file), exist_ok=True)

    aggregated = clean_and_aggregate_data(raw_file, cfg)
    featured_df = engineer_features(aggregated, cfg)

    logger.info("Saving processed feature matrix to %s ...", processed_file)
    featured_df.to_parquet(processed_file, index=False)
    logger.info("Data processing pipeline complete!")


if __name__ == "__main__":
    main()
