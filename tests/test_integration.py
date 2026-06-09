"""
test_integration.py — End-to-end integration tests for the full MLOps pipeline.

These tests exercise the complete API lifecycle without depending on real
trained model files, verifying that all components wire together correctly:

  1. Config loading and validation
  2. Feature engineering consistency
  3. API: update_state → batch_predict → health cycle
  4. Feature store persistence: records survive across calls
  5. Feature store TTL pruning
  6. Monitoring: drift metrics computed and logged
  7. Baseline fallback when cache is missing
"""
from __future__ import annotations

import csv
import os
import sqlite3
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from api.main import _count_records, _prune_old_records, _upsert_demands, app
from src.config_loader import load_config
from src.monitoring import DriftMonitor
from src.process_data import engineer_features

client = TestClient(app)

FEATURES: list[str] = [
    "PULocationID", "hour", "day_of_week", "is_weekend", "month",
    "demand_lag_1", "demand_lag_24", "demand_lag_168",
    "rolling_mean_3h", "rolling_mean_24h",
]


# ─────────────────────────────────────────────────────────────────────────────
# Shared fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture()
def db_conn():
    """Provide a fresh in-memory SQLite feature store for each test."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS demand (
            zone INTEGER NOT NULL, timestamp TEXT NOT NULL, demand INTEGER NOT NULL,
            PRIMARY KEY (zone, timestamp)
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_zone_ts ON demand (zone, timestamp);")
    conn.commit()

    api_main._db_conn = conn
    api_main.model = None
    api_main.features = FEATURES
    api_main.baseline_averages = {}
    api_main.current_simulated_time = None

    yield conn

    conn.close()
    api_main._db_conn = None


class _ConstantModel:
    """Test stub that returns a constant prediction for any input."""
    def __init__(self, value: float = 42.0) -> None:
        self._value = value

    def predict(self, df: Any) -> list[float]:
        return [self._value] * len(df)


def _fill_cache(conn: sqlite3.Connection, zone: int, anchor: datetime, n_hours: int = 169) -> None:
    """Insert `n_hours` hours of demand=10 ending at anchor-1h."""
    for offset in range(1, n_hours):
        _upsert_demands(conn, anchor - timedelta(hours=offset), {zone: 10})


# ─────────────────────────────────────────────────────────────────────────────
# 1. Config validation
# ─────────────────────────────────────────────────────────────────────────────

class TestConfigLoading:
    def test_config_loads_without_error(self, cfg):
        assert cfg is not None

    def test_feature_columns_non_empty(self, cfg):
        assert len(cfg.features.columns) > 0

    def test_lag_hours_contains_168(self, cfg):
        assert 168 in cfg.features.lag_hours

    def test_split_date_after_start_date(self, cfg):
        assert cfg.data.split_date > cfg.data.start_date

    def test_optuna_trials_positive(self, cfg):
        assert cfg.model.optuna.n_trials > 0


# ─────────────────────────────────────────────────────────────────────────────
# 2. Feature engineering consistency (cross-component)
# ─────────────────────────────────────────────────────────────────────────────

class TestFeatureEngineeringIntegration:
    def test_lag_columns_match_config(self, cfg):
        """Columns produced by engineer_features must match config.features.lag_hours."""
        from datetime import datetime, timedelta

        import pandas as pd

        start = datetime(2026, 1, 1)
        hours = [start + timedelta(hours=i) for i in range(180)]
        df = pd.DataFrame({
            "pickup_hour": hours,
            "PULocationID": [1] * 180,
            "demand": [i % 24 for i in range(180)],
        })
        result = engineer_features(df, cfg)
        for lag in cfg.features.lag_hours:
            assert f"demand_lag_{lag}" in result.columns

    def test_rolling_columns_match_config(self, cfg):
        from datetime import datetime, timedelta

        import pandas as pd

        start = datetime(2026, 1, 1)
        hours = [start + timedelta(hours=i) for i in range(180)]
        df = pd.DataFrame({
            "pickup_hour": hours,
            "PULocationID": [1] * 180,
            "demand": [5] * 180,
        })
        result = engineer_features(df, cfg)
        for w in cfg.features.rolling_windows:
            assert f"rolling_mean_{w}h" in result.columns


# ─────────────────────────────────────────────────────────────────────────────
# 3. API lifecycle: update_state → batch_predict → health
# ─────────────────────────────────────────────────────────────────────────────

class TestApiLifecycle:
    def test_health_initial_state(self, db_conn):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["model_loaded"] is False
        assert resp.json()["feature_store_records"] == 0

    def test_update_then_health_shows_records(self, db_conn):
        client.post("/update_state", json={
            "timestamp": "2026-01-25 08:00:00",
            "demands": {"1": 5, "2": 12, "3": 7},
        })
        resp = client.get("/health")
        assert resp.json()["feature_store_records"] == 3

    def test_full_predict_cycle(self, db_conn):
        """update_state → batch_predict → verify prediction returned."""
        api_main.model = _ConstantModel(55.0)
        anchor = datetime(2026, 1, 25, 12, 0, 0)

        # Pre-populate cache so lag/rolling features are available
        _fill_cache(db_conn, zone=10, anchor=anchor)

        resp = client.post("/batch_predict", json={
            "zones": [10],
            "hour": 12, "day_of_week": 5,
            "timestamp": "2026-01-25 12:00:00",
        })
        assert resp.status_code == 200
        preds = resp.json()["predictions"]
        assert preds["10"] == 55.0

    def test_simulated_time_advances_with_update(self, db_conn):
        client.post("/update_state", json={
            "timestamp": "2026-01-25 09:00:00",
            "demands": {"42": 20},
        })
        assert api_main.current_simulated_time == datetime(2026, 1, 25, 9, 0, 0)

        client.post("/update_state", json={
            "timestamp": "2026-01-25 10:00:00",
            "demands": {"42": 25},
        })
        assert api_main.current_simulated_time == datetime(2026, 1, 25, 10, 0, 0)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Feature store persistence across multiple calls
# ─────────────────────────────────────────────────────────────────────────────

class TestFeatureStorePersistence:
    def test_records_accumulate_across_updates(self, db_conn):
        for hour in range(5):
            ts = f"2026-01-25 {hour:02d}:00:00"
            client.post("/update_state", json={
                "timestamp": ts, "demands": {"7": hour * 2},
            })
        count = _count_records(db_conn)
        assert count == 5

    def test_upsert_replaces_existing_record(self, db_conn):
        ts = datetime(2026, 1, 25, 5, 0, 0)
        _upsert_demands(db_conn, ts, {7: 100})
        _upsert_demands(db_conn, ts, {7: 200})  # overwrite
        row = db_conn.execute(
            "SELECT demand FROM demand WHERE zone=7 AND timestamp=?",
            (ts.isoformat(),),
        ).fetchone()
        assert row is not None
        assert row[0] == 200


# ─────────────────────────────────────────────────────────────────────────────
# 5. TTL pruning
# ─────────────────────────────────────────────────────────────────────────────

class TestFeatureStoreTTL:
    def test_pruning_removes_old_records(self, db_conn):
        now = datetime(2026, 1, 25, 12, 0, 0)
        old = now - timedelta(hours=300)  # well beyond 200h TTL

        _upsert_demands(db_conn, old, {1: 5})
        _upsert_demands(db_conn, now, {1: 10})
        assert _count_records(db_conn) == 2

        _prune_old_records(db_conn, now, ttl_hours=200)
        assert _count_records(db_conn) == 1  # old record removed

        row = db_conn.execute(
            "SELECT timestamp FROM demand WHERE zone=1"
        ).fetchone()
        assert row[0] == now.isoformat()

    def test_pruning_retains_records_within_ttl(self, db_conn):
        now = datetime(2026, 1, 25, 12, 0, 0)
        recent = now - timedelta(hours=100)  # within 200h TTL

        _upsert_demands(db_conn, recent, {2: 8})
        _upsert_demands(db_conn, now, {2: 15})
        _prune_old_records(db_conn, now, ttl_hours=200)

        assert _count_records(db_conn) == 2


# ─────────────────────────────────────────────────────────────────────────────
# 6. Monitoring integration
# ─────────────────────────────────────────────────────────────────────────────

class TestMonitoringIntegration:
    def test_drift_monitor_creates_csv_and_logs(self, tmp_path):
        log_file = str(tmp_path / "monitoring_test.csv")
        reference = list(range(100))
        monitor = DriftMonitor(reference_demands=reference, log_path=log_file)

        actuals = {i: i % 10 for i in range(1, 21)}
        predictions = {i: float(i % 10) + 0.5 for i in range(1, 21)}
        ts = datetime(2026, 1, 25, 10, 0, 0)

        result = monitor.log_metrics(ts, actuals, predictions)

        assert result != {}
        assert "mae" in result
        assert "drift_detected" in result
        assert os.path.exists(log_file)

        with open(log_file) as fh:
            rows = list(csv.reader(fh))
        assert len(rows) == 2  # header + one data row
        assert rows[0][0] == "timestamp"

    def test_drift_monitor_detects_clear_drift(self, tmp_path):
        log_file = str(tmp_path / "drift_test.csv")
        # Training reference: low demand (0-10)
        reference = list(range(0, 11)) * 50
        monitor = DriftMonitor(reference_demands=reference, log_path=log_file)

        # Current actuals: very high demand (1000-1100) -- clear distributional shift
        actuals = {i: 1000 + i for i in range(1, 51)}
        predictions = {i: float(1000 + i) for i in range(1, 51)}

        result = monitor.log_metrics(datetime(2026, 1, 26, 0, 0, 0), actuals, predictions)
        assert result["drift_detected"] is True

    def test_drift_monitor_stable_distribution(self, tmp_path):
        log_file = str(tmp_path / "stable_test.csv")
        rng = np.random.default_rng(42)
        reference = rng.integers(0, 50, size=5000).tolist()
        monitor = DriftMonitor(reference_demands=reference, log_path=log_file)

        # Actuals drawn from same distribution
        actuals = {i: int(rng.integers(0, 50)) for i in range(1, 201)}
        predictions = {i: float(actuals[i]) for i in actuals}

        result = monitor.log_metrics(datetime(2026, 1, 26, 1, 0, 0), actuals, predictions)
        # With matched distributions, drift should not be detected
        assert result["drift_detected"] is False


# ─────────────────────────────────────────────────────────────────────────────
# 7. Baseline fallback
# ─────────────────────────────────────────────────────────────────────────────

class TestBaselineFallback:
    def test_predict_uses_baseline_when_zone_has_no_cache(self, db_conn):
        api_main.model = _ConstantModel(99.0)
        api_main.baseline_averages = {(77, 8): 33.0}

        # No cache data for zone 77 → must return baseline
        resp = client.post("/predict", json={
            "zone": 77, "hour": 8, "day_of_week": 1,
            "timestamp": "2026-01-25 08:00:00",
        })
        assert resp.status_code == 200
        assert resp.json()["predicted_demand"] == 33.0

    def test_predict_returns_zero_when_no_baseline_and_no_cache(self, db_conn):
        api_main.model = _ConstantModel(99.0)
        # Zone 88 has no cache AND no baseline entry
        resp = client.post("/predict", json={
            "zone": 88, "hour": 3, "day_of_week": 0,
            "timestamp": "2026-01-25 03:00:00",
        })
        assert resp.status_code == 200
        assert resp.json()["predicted_demand"] == 0.0
