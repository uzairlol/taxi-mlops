"""
test_api.py — Unit tests for FastAPI endpoints using an in-memory SQLite
feature store (no disk I/O, no model files required).
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from api.main import _upsert_demands, app

client = TestClient(app)

# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

FEATURES: list[str] = [
    "PULocationID", "hour", "day_of_week", "is_weekend", "month",
    "demand_lag_1", "demand_lag_24", "demand_lag_168",
    "rolling_mean_3h", "rolling_mean_24h",
]


@pytest.fixture(autouse=True)
def reset_state():
    """
    Before each test: wire an in-memory SQLite DB as the feature store
    and reset all other module-level state to a known baseline.
    After each test: tear down the in-memory DB.
    """
    # Build an in-memory SQLite feature store
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS demand (
            zone      INTEGER NOT NULL,
            timestamp TEXT    NOT NULL,
            demand    INTEGER NOT NULL,
            PRIMARY KEY (zone, timestamp)
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_zone_ts ON demand (zone, timestamp);")
    conn.commit()

    # Inject into module state
    api_main._db_conn = conn
    api_main.model = None
    api_main.features = FEATURES
    api_main.baseline_averages = {}
    api_main.current_simulated_time = None

    yield

    conn.close()
    api_main._db_conn = None


# ─────────────────────────────────────────────────────────────────────────────
# Health endpoint
# ─────────────────────────────────────────────────────────────────────────────

def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is False
    assert data["feature_store_records"] == 0


# ─────────────────────────────────────────────────────────────────────────────
# update_state endpoint
# ─────────────────────────────────────────────────────────────────────────────

def test_update_state_stores_records():
    payload = {
        "timestamp": "2026-01-25 10:00:00",
        "demands": {"42": 87, "100": 12},
    }
    resp = client.post("/update_state", json=payload)
    assert resp.status_code == 200
    assert resp.json()["message"] == "State updated successfully"
    assert resp.json()["current_simulated_time"] == "2026-01-25 10:00:00"

    # Verify records persisted in SQLite
    conn = api_main._db_conn
    count = conn.execute("SELECT COUNT(*) FROM demand").fetchone()[0]
    assert count == 2


def test_update_state_updates_simulated_time():
    client.post("/update_state", json={
        "timestamp": "2026-01-25 10:00:00",
        "demands": {"1": 5},
    })
    assert api_main.current_simulated_time == datetime(2026, 1, 25, 10, 0, 0)


# ─────────────────────────────────────────────────────────────────────────────
# predict endpoint — no model
# ─────────────────────────────────────────────────────────────────────────────

def test_predict_returns_503_when_no_model():
    resp = client.post("/predict", json={
        "zone": 42, "hour": 10, "day_of_week": 2,
        "timestamp": "2026-01-25 11:00:00",
    })
    assert resp.status_code == 503


# ─────────────────────────────────────────────────────────────────────────────
# predict endpoint — with mock model + full cache
# ─────────────────────────────────────────────────────────────────────────────

class _MockModel:
    """Stub that always returns a fixed prediction."""
    def predict(self, df: Any) -> list[float]:
        return [99.0] * len(df)


def _populate_cache_for_zone(zone: int, target_dt: datetime, demand_val: int = 10) -> None:
    """Insert demand for all hours required by lags and rolling windows."""
    conn = api_main._db_conn
    for offset in range(1, 169):  # covers lag_168 and rolling_24h
        ts = target_dt - timedelta(hours=offset)
        _upsert_demands(conn, ts, {zone: demand_val})


def test_predict_with_model_and_full_cache():
    api_main.model = _MockModel()
    target_dt = datetime(2026, 1, 25, 11, 0, 0)
    _populate_cache_for_zone(42, target_dt, demand_val=10)

    resp = client.post("/predict", json={
        "zone": 42, "hour": 11, "day_of_week": 6,
        "timestamp": "2026-01-25 11:00:00",
    })
    assert resp.status_code == 200
    assert resp.json()["predicted_demand"] == 99.0


def test_predict_falls_back_to_baseline_when_cache_missing():
    api_main.model = _MockModel()
    api_main.baseline_averages = {(42, 11): 15.5}

    # Cache is empty — should fall back to baseline
    resp = client.post("/predict", json={
        "zone": 42, "hour": 11, "day_of_week": 6,
        "timestamp": "2026-01-25 11:00:00",
    })
    assert resp.status_code == 200
    assert resp.json()["predicted_demand"] == 15.5


def test_predict_clamps_negative_to_zero():
    class _NegativeModel:
        def predict(self, df: Any) -> list[float]:
            return [-50.0]

    api_main.model = _NegativeModel()
    target_dt = datetime(2026, 1, 25, 11, 0, 0)
    _populate_cache_for_zone(42, target_dt)

    resp = client.post("/predict", json={
        "zone": 42, "hour": 11, "day_of_week": 6,
        "timestamp": "2026-01-25 11:00:00",
    })
    assert resp.status_code == 200
    assert resp.json()["predicted_demand"] == 0.0


# ─────────────────────────────────────────────────────────────────────────────
# batch_predict endpoint
# ─────────────────────────────────────────────────────────────────────────────

def test_batch_predict_returns_503_when_no_model():
    resp = client.post("/batch_predict", json={
        "zones": [1, 2], "hour": 10, "day_of_week": 2,
        "timestamp": "2026-01-25 11:00:00",
    })
    assert resp.status_code == 503


def test_batch_predict_mixed_cache_and_fallback():
    api_main.model = _MockModel()
    api_main.baseline_averages = {(99, 10): 7.7}
    target_dt = datetime(2026, 1, 25, 11, 0, 0)

    # Populate cache only for zone 42, not for zone 99
    _populate_cache_for_zone(42, target_dt)

    resp = client.post("/batch_predict", json={
        "zones": [42, 99],
        "hour": 10, "day_of_week": 3,
        "timestamp": "2026-01-25 11:00:00",
    })
    assert resp.status_code == 200
    preds = resp.json()["predictions"]
    assert preds["42"] == 99.0   # model prediction
    assert preds["99"] == 7.7    # baseline fallback
