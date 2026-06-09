"""
monitoring.py — Per-hour performance logging and KS-test drift detection.

Compares the distribution of actual demand in the current hour against a
reference (training) baseline.  A p-value < 0.05 flags significant drift.
"""
from __future__ import annotations

import csv
import logging
import os
from datetime import datetime

import numpy as np
from scipy.stats import ks_2samp

logger = logging.getLogger(__name__)


class DriftMonitor:
    """
    Logs per-hour MAE, RMSE, and KS-test drift metrics to a CSV file.

    Usage::

        monitor = DriftMonitor(reference_demands=train_demands, log_path="data/monitoring_logs.csv")
        metrics = monitor.log_metrics(timestamp=ts, actuals=actual_dict, predictions=pred_dict)
    """

    def __init__(
        self,
        reference_demands: list[float],
        log_path: str = "data/monitoring_logs.csv",
    ) -> None:
        """
        Args:
            reference_demands: Baseline demand values from the training period.
            log_path:          Path to the CSV file where metrics are appended.
        """
        self.reference_demands: np.ndarray = np.asarray(reference_demands, dtype=float)
        self.log_path: str = log_path

        log_dir = os.path.dirname(self.log_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

        if not os.path.exists(self.log_path):
            with open(self.log_path, mode="w", newline="") as fh:
                csv.writer(fh).writerow([
                    "timestamp",
                    "mean_actual_demand",
                    "mean_predicted_demand",
                    "mae",
                    "rmse",
                    "ks_statistic",
                    "p_value",
                    "drift_detected",
                ])
            logger.info("Monitoring log created at %s", self.log_path)

    def log_metrics(
        self,
        timestamp: datetime,
        actuals: dict[int, int],
        predictions: dict[int, float],
    ) -> dict[str, object]:
        """
        Compute performance and drift metrics for one hour and append to CSV.

        Args:
            timestamp:   Datetime of the hour being evaluated.
            actuals:     Mapping of PULocationID → actual demand count.
            predictions: Mapping of PULocationID → predicted demand.

        Returns:
            Dict containing all computed metrics, or empty dict if no overlap.
        """
        common_zones = set(actuals.keys()) & set(predictions.keys())
        if not common_zones:
            logger.warning("No overlapping zones at %s — skipping metric log.", timestamp)
            return {}

        y_true: np.ndarray = np.array([actuals[z] for z in common_zones], dtype=float)
        y_pred: np.ndarray = np.array([predictions[z] for z in common_zones], dtype=float)

        mae: float = float(np.mean(np.abs(y_true - y_pred)))
        rmse: float = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        mean_actual: float = float(np.mean(y_true))
        mean_pred: float = float(np.mean(y_pred))

        ks_stat: float
        p_value: float
        ks_stat, p_value = ks_2samp(y_true, self.reference_demands)
        drift_detected: bool = bool(p_value < 0.05)

        with open(self.log_path, mode="a", newline="") as fh:
            csv.writer(fh).writerow([
                timestamp.isoformat(),
                f"{mean_actual:.4f}",
                f"{mean_pred:.4f}",
                f"{mae:.4f}",
                f"{rmse:.4f}",
                f"{ks_stat:.4f}",
                f"{p_value:.4f}",
                1 if drift_detected else 0,
            ])

        result: dict[str, object] = {
            "timestamp": timestamp,
            "mean_actual": mean_actual,
            "mean_pred": mean_pred,
            "mae": mae,
            "rmse": rmse,
            "ks_stat": ks_stat,
            "p_value": p_value,
            "drift_detected": drift_detected,
        }
        return result
