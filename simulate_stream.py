"""
simulate_stream.py — Real-time streaming simulator.

Replays validation-period hourly records against the live FastAPI service:
  1. Queries batch predictions for all active zones in the hour
  2. Pushes actual demands to /update_state (feeds future lag features)
  3. Logs MAE, RMSE, and KS-test drift metrics via DriftMonitor

Usage:
    python simulate_stream.py [--delay SECONDS]

The API URL and processed-data path are read from config.yaml so there is
nothing to hardcode here.
"""
from __future__ import annotations

import argparse
import logging
import time
from typing import Any

import pandas as pd
import requests

from src.config_loader import get_config
from src.monitoring import DriftMonitor

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s"
)
logger = logging.getLogger(__name__)


def _check_api_health(api_url: str) -> bool:
    """Return True if the API responds healthy, False otherwise."""
    try:
        resp = requests.get(f"{api_url}/health", timeout=3)
        if resp.status_code == 200:
            logger.info("Connected to inference API at %s", api_url)
            return True
        logger.error("API health returned %d — is FastAPI running?", resp.status_code)
        return False
    except requests.exceptions.ConnectionError:
        logger.error("Could not connect to %s — start the FastAPI server first.", api_url)
        return False


def run_simulation(speed_delay: float = 0.05) -> None:
    """
    Replay validation data hour-by-hour against the live API.

    Args:
        speed_delay: Seconds to sleep between simulated hours (0 = max speed).
    """
    cfg = get_config()
    api_url: str = cfg.simulation.api_url
    processed_path: str = cfg.data.processed_file

    # ── Load data ─────────────────────────────────────────────────────────────
    logger.info("Loading processed data from %s ...", processed_path)
    df = pd.read_parquet(processed_path)
    df["pickup_hour"] = pd.to_datetime(df["pickup_hour"])

    # ── Train / val split ──────────────────────────────────────────────────────
    split_date = pd.to_datetime(cfg.data.split_date)
    train_demands: list[float] = df[df["pickup_hour"] < split_date]["demand"].tolist()
    val_df = df[df["pickup_hour"] >= split_date].copy()
    sim_hours = sorted(val_df["pickup_hour"].unique())

    logger.info("Baseline demand records: %d", len(train_demands))
    logger.info(
        "Simulating %d hours  (%s → %s)", len(sim_hours), sim_hours[0], sim_hours[-1]
    )

    # ── Drift monitor ─────────────────────────────────────────────────────────
    monitor = DriftMonitor(
        reference_demands=train_demands,
        log_path=cfg.data.monitoring_log,
    )

    if not _check_api_health(api_url):
        return

    logger.info("Starting simulation...")
    print("=" * 80)

    for current_ts in sim_hours:
        hour_data = val_df[val_df["pickup_hour"] == current_ts]
        zones: list[int] = hour_data["PULocationID"].astype(int).tolist()
        actual_demands: dict[int, int] = dict(
            zip(
                hour_data["PULocationID"].astype(int),
                hour_data["demand"].astype(int),
                strict=False,
            )
        )

        hour_val = int(current_ts.hour)
        day_of_week = int(current_ts.dayofweek)
        ts_str = current_ts.strftime("%Y-%m-%d %H:%M:00")

        # ── Step A: Predict ───────────────────────────────────────────────────
        t0 = time.time()
        try:
            pred_resp = requests.post(
                f"{api_url}/batch_predict",
                json={
                    "zones": zones, "hour": hour_val,
                    "day_of_week": day_of_week, "timestamp": ts_str,
                },
                timeout=5,
            )
            latency_ms = (time.time() - t0) * 1000
            if pred_resp.status_code != 200:
                logger.error("Predict error at %s: %s", ts_str, pred_resp.text)
                continue
            predictions: dict[int, float] = {
                int(k): float(v) for k, v in pred_resp.json()["predictions"].items()
            }
        except Exception:
            logger.exception("Failed calling /batch_predict at %s", ts_str)
            continue

        # ── Step B: Update state ──────────────────────────────────────────────
        try:
            update_resp = requests.post(
                f"{api_url}/update_state",
                json={
                    "timestamp": ts_str,
                    "demands": {str(k): int(v) for k, v in actual_demands.items()},
                },
                timeout=5,
            )
            if update_resp.status_code != 200:
                logger.error("Update error at %s: %s", ts_str, update_resp.text)
        except Exception:
            logger.exception("Failed calling /update_state at %s", ts_str)

        # ── Step C: Log drift ─────────────────────────────────────────────────
        metrics: dict[str, Any] = monitor.log_metrics(
            current_ts.to_pydatetime(), actual_demands, predictions
        )

        if metrics:
            drift_flag = "⚠️ DRIFT" if metrics["drift_detected"] else "✅ STABLE"
            print(
                f"[{ts_str}]  latency={latency_ms:.1f}ms"
                f"  demand={metrics['mean_actual']:.1f}"
                f"  MAE={metrics['mae']:.2f}"
                f"  {drift_flag}"
            )

        if speed_delay > 0:
            time.sleep(speed_delay)

    print("=" * 80)
    logger.info("Simulation complete!  Monitoring logs → %s", cfg.data.monitoring_log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Simulate real-time streaming data ingestion."
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.05,
        help="Delay in seconds between simulated hours (default: 0.05).",
    )
    args = parser.parse_args()
    run_simulation(speed_delay=args.delay)
