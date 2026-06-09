"""
api/main.py — FastAPI service: SQLite-backed persistent Feature Store,
XGBoost demand forecasting, and stateful feature ingestion endpoints.

Key improvements over v1:
  • SQLite replaces the unbounded in-memory dict → persistent + pruned
  • Lifespan context manager replaces deprecated @app.on_event
  • Full type annotations throughout
  • Structured logging replaces print statements
  • Config-driven (no hardcoded paths or constants)
"""
from __future__ import annotations

import logging
import os
import pickle
import sqlite3
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.config_loader import get_config

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s"
)

# ─────────────────────────────────────────────────────────────────────────────
# Application-wide state (module-level for testability)
# ─────────────────────────────────────────────────────────────────────────────
model_payload: dict[str, Any] | None = None
model: Any | None = None
features: list[str] = []
baseline_averages: dict[tuple[int, int], float] = {}
current_simulated_time: datetime | None = None
_db_conn: sqlite3.Connection | None = None


# ─────────────────────────────────────────────────────────────────────────────
# SQLite Feature Store helpers
# ─────────────────────────────────────────────────────────────────────────────

def _get_db() -> sqlite3.Connection:
    """Return the active DB connection, raising if not yet initialized."""
    if _db_conn is None:
        raise RuntimeError("Feature store is not initialized.")
    return _db_conn


def _init_db(db_path: str) -> sqlite3.Connection:
    """
    Open (or create) the SQLite feature store with WAL mode for concurrent
    reads and initialize the demand table + index.
    """
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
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
    return conn


def _upsert_demands(conn: sqlite3.Connection, ts: datetime, demands: dict[int, int]) -> None:
    """Bulk-upsert zone demand records for a single timestamp."""
    rows = [(zone, ts.isoformat(), val) for zone, val in demands.items()]
    conn.executemany(
        "INSERT OR REPLACE INTO demand (zone, timestamp, demand) VALUES (?, ?, ?)",
        rows,
    )
    conn.commit()


def _prune_old_records(conn: sqlite3.Connection, current_ts: datetime, ttl_hours: int) -> None:
    """Delete records older than *ttl_hours* relative to *current_ts*."""
    cutoff = (current_ts - timedelta(hours=ttl_hours)).isoformat()
    cur = conn.execute("DELETE FROM demand WHERE timestamp < ?", (cutoff,))
    conn.commit()
    if cur.rowcount:
        logger.info("Feature store: pruned %d stale records (cutoff=%s).", cur.rowcount, cutoff)


def _count_records(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT COUNT(*) FROM demand").fetchone()
    return int(row[0]) if row else 0


def _query_zone_window(
    conn: sqlite3.Connection, zone: int, from_ts: datetime, to_ts: datetime
) -> dict[str, int]:
    """Return {iso_timestamp: demand} for a zone within [from_ts, to_ts]."""
    rows = conn.execute(
        "SELECT timestamp, demand FROM demand "
        "WHERE zone = ? AND timestamp >= ? AND timestamp <= ?",
        (zone, from_ts.isoformat(), to_ts.isoformat()),
    ).fetchall()
    return {r[0]: r[1] for r in rows}


# ─────────────────────────────────────────────────────────────────────────────
# Lifespan (replaces deprecated @app.on_event)
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    global model_payload, model, features, baseline_averages, current_simulated_time, _db_conn

    cfg = get_config()

    # ── Load ML model ─────────────────────────────────────────────────────────
    model_path = cfg.model.output_path
    if not os.path.exists(model_path):
        logger.warning("Model not found at %s.  Prediction endpoints will fail.", model_path)
    else:
        with open(model_path, "rb") as fh:
            model_payload = pickle.load(fh)
        model = model_payload["model"]
        features = model_payload["features"]
        logger.info("Model loaded.  Features: %s", features)
        logger.info("Val metrics at training: %s", model_payload.get("val_metrics"))

    # ── Initialize SQLite Feature Store ───────────────────────────────────────
    _db_conn = _init_db(cfg.data.feature_store_db)
    logger.info("SQLite feature store ready at %s", cfg.data.feature_store_db)

    # ── Pre-populate from processed parquet ───────────────────────────────────
    processed_path = cfg.data.processed_file
    if os.path.exists(processed_path):
        logger.info("Pre-populating feature store from %s ...", processed_path)
        df = pd.read_parquet(processed_path)
        df["pickup_hour"] = pd.to_datetime(df["pickup_hour"])

        hour_groups = list(df.groupby("pickup_hour"))
        for i, (ts, grp) in enumerate(hour_groups):
            hour_demands: dict[int, int] = dict(
                zip(grp["PULocationID"].astype(int), grp["demand"].astype(int), strict=False)
            )
            _upsert_demands(_db_conn, pd.Timestamp(ts).to_pydatetime(), hour_demands)
            if i > 0 and i % 200 == 0:
                logger.info("  Inserted %d / %d hours ...", i, len(hour_groups))

        # Compute zone+hour baseline averages (kept in memory — tiny, static)
        agg = df.groupby(["PULocationID", "hour"])["demand"].mean().reset_index()
        for _, row in agg.iterrows():
            baseline_averages[(int(row["PULocationID"]), int(row["hour"]))] = float(row["demand"])

        current_simulated_time = df["pickup_hour"].max().to_pydatetime()
        logger.info(
            "Feature store populated: %d records.  Simulated time: %s",
            _count_records(_db_conn),
            current_simulated_time,
        )
    else:
        logger.warning("Processed data not found at %s.  Feature store is empty.", processed_path)

    yield  # ── Application is running ─────────────────────────────────────────

    # ── Shutdown ──────────────────────────────────────────────────────────────
    if _db_conn:
        _db_conn.close()
        logger.info("Feature store connection closed.")


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI app
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Real-Time Taxi Demand Forecasting API",
    description=(
        "FastAPI service with SQLite-backed Feature Store, "
        "Optuna-tuned XGBoost model, and KS-test drift monitoring."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


# ─────────────────────────────────────────────────────────────────────────────
# Pydantic schemas
# ─────────────────────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    zone: int = Field(..., description="PULocationID (1-265)")
    hour: int = Field(..., ge=0, le=23, description="Hour of day (0-23)")
    day_of_week: int = Field(..., ge=0, le=6, description="Weekday (0=Mon to 6=Sun)")
    timestamp: str | None = Field(None, description="ISO datetime YYYY-MM-DD HH:MM:00")


class PredictResponse(BaseModel):
    predicted_demand: float


class BatchPredictRequest(BaseModel):
    zones: list[int] = Field(..., description="List of PULocationIDs")
    hour: int = Field(..., ge=0, le=23)
    day_of_week: int = Field(..., ge=0, le=6)
    timestamp: str | None = None


class BatchPredictResponse(BaseModel):
    predictions: dict[int, float]


class UpdateStateRequest(BaseModel):
    timestamp: str = Field(..., description="ISO datetime YYYY-MM-DD HH:MM:00")
    demands: dict[int, int] = Field(..., description="zone_id → actual pickup count")


# ─────────────────────────────────────────────────────────────────────────────
# Feature retrieval
# ─────────────────────────────────────────────────────────────────────────────

def _get_features_for_zone_time(
    zone: int, dt: datetime, hour: int, day_of_week: int
) -> dict[str, float] | None:
    """
    Build a model-ready feature dict by querying the SQLite feature store
    for all required lags and rolling window values in a **single** SQL query.

    Args:
        zone:         PULocationID.
        dt:           Prediction datetime.
        hour:         Hour of day (0-23).
        day_of_week:  Weekday integer (0=Monday).

    Returns:
        Feature dict ready for model.predict(), or None if cache is incomplete.
    """
    cfg = get_config()
    max_lag = max(cfg.features.lag_hours)  # 168 — covers all lags and rolling windows

    # One SQL query covers all lags (up to 168h) and rolling windows (up to 24h)
    from_ts = dt - timedelta(hours=max_lag)
    to_ts = dt - timedelta(hours=1)  # shift-1 prevents leakage

    conn = _get_db()
    window: dict[str, int] = _query_zone_window(conn, zone, from_ts, to_ts)

    def _get(offset_h: int) -> int | None:
        return window.get((dt - timedelta(hours=offset_h)).isoformat())

    # Validate required lag features
    lag_feats: dict[str, float] = {}
    for lag in cfg.features.lag_hours:
        val = _get(lag)
        if val is None:
            return None
        lag_feats[f"demand_lag_{lag}"] = float(val)

    # Compute rolling means
    rolling_feats: dict[str, float] = {}
    for w in cfg.features.rolling_windows:
        vals = [_get(i) for i in range(1, w + 1)]
        if any(v is None for v in vals):
            return None
        rolling_feats[f"rolling_mean_{w}h"] = float(np.mean(vals))  # type: ignore[arg-type]

    return {
        "PULocationID": float(zone),
        "hour": float(hour),
        "day_of_week": float(day_of_week),
        "is_weekend": 1.0 if day_of_week in {5, 6} else 0.0,
        "month": float(dt.month),
        **lag_feats,
        **rolling_feats,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _parse_or_default_ts(ts_str: str | None) -> datetime:
    """Parse an ISO timestamp or fall back to current_simulated_time + 1 hour."""
    if ts_str:
        try:
            return datetime.fromisoformat(ts_str.replace("Z", ""))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid timestamp format.") from exc
    if current_simulated_time is None:
        raise HTTPException(
            status_code=400,
            detail="No simulation state exists.  Provide a timestamp.",
        )
    return current_simulated_time + timedelta(hours=1)


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def index() -> str:
    model_status = "LOADED" if model is not None else "NOT LOADED"
    model_color = "#3fb950" if model is not None else "#d29922"
    db_records = _count_records(_get_db()) if _db_conn else 0
    sim_time = str(current_simulated_time) if current_simulated_time else "N/A"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Taxi Demand Forecasting API</title>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap" rel="stylesheet">
    <style>
        :root{{--bg:#0d0f14;--card:rgba(22,28,45,.45);--border:rgba(255,255,255,.08);
              --txt:#fff;--muted:#8e9bb2;--accent:#58a6ff;--ok:#3fb950;--warn:#d29922;}}
        *{{margin:0;padding:0;box-sizing:border-box;}}
        body{{background:var(--bg);color:var(--txt);font-family:'Outfit',sans-serif;min-height:100vh;
              display:flex;flex-direction:column;justify-content:center;align-items:center;padding:2rem;
              background-image:radial-gradient(circle at 10% 20%,rgba(88,166,255,.08),transparent 40%),
                               radial-gradient(circle at 90% 80%,rgba(139,92,246,.08),transparent 40%);}}
        .box{{width:100%;max-width:900px;backdrop-filter:blur(16px);background:var(--card);
              border:1px solid var(--border);border-radius:24px;padding:3rem;
              box-shadow:0 20px 40px rgba(0,0,0,.5);text-align:center;animation:up .8s ease-out;}}
        @keyframes up{{from{{opacity:0;transform:translateY(20px)}}to{{opacity:1;transform:none}}}}
        h1{{font-size:2.8rem;font-weight:800;background:linear-gradient(135deg,#58a6ff,#a78bfa);
            -webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-bottom:.5rem;}}
        .sub{{color:var(--muted);font-size:1.1rem;margin-bottom:2.5rem;}}
        .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:1.5rem;margin-bottom:3rem;}}
        .card{{background:rgba(255,255,255,.02);border:1px solid var(--border);border-radius:16px;
               padding:1.5rem;transition:all .3s;}}
        .card:hover{{transform:translateY(-5px);border-color:rgba(88,166,255,.3);}}
        .lbl{{font-size:.85rem;color:var(--muted);text-transform:uppercase;letter-spacing:1px;margin-bottom:.5rem;}}
        .val{{font-size:1.5rem;font-weight:600;}}
        .badge{{display:inline-flex;align-items:center;gap:.5rem;padding:.25rem .75rem;border-radius:9999px;
                font-size:.9rem;font-weight:600;background:rgba(63,185,80,.15);color:var(--ok);}}
        .dot{{width:8px;height:8px;border-radius:50%;background:var(--ok);box-shadow:0 0 8px var(--ok);}}
        .btns{{display:flex;justify-content:center;gap:1.5rem;flex-wrap:wrap;}}
        .btn{{padding:.8rem 2rem;font-size:1rem;font-weight:600;border-radius:12px;text-decoration:none;
              transition:all .3s;display:inline-flex;align-items:center;justify-content:center;}}
        .p{{background:linear-gradient(135deg,#3b82f6,#1d4ed8);color:#fff;box-shadow:0 4px 14px rgba(59,130,246,.3);}}
        .p:hover{{transform:translateY(-2px);filter:brightness(1.1);}}
        .s{{background:rgba(255,255,255,.05);color:var(--txt);border:1px solid var(--border);}}
        .s:hover{{background:rgba(255,255,255,.1);transform:translateY(-2px);}}
        footer{{margin-top:3rem;color:var(--muted);font-size:.85rem;}}
    </style>
</head>
<body>
    <div class="box">
        <h1>🚕 Taxi Demand Forecasting API</h1>
        <p class="sub">SQLite Feature Store &middot; Optuna-tuned XGBoost &middot; MLflow Registry &middot; KS Drift Monitor</p>
        <div class="grid">
            <div class="card"><div class="lbl">API Status</div>
                <div style="margin-top:.5rem"><span class="badge"><span class="dot"></span>ONLINE</span></div></div>
            <div class="card"><div class="lbl">Forecasting Model</div>
                <div class="val" style="color:{model_color}">{model_status}</div></div>
            <div class="card"><div class="lbl">Feature Store Records</div>
                <div class="val">{db_records:,}</div></div>
            <div class="card"><div class="lbl">Simulated Time</div>
                <div class="val" style="font-size:1rem;word-break:break-all">{sim_time}</div></div>
        </div>
        <div class="btns">
            <a href="/docs" class="btn p">📖 Open Swagger Docs</a>
            <a href="/health" class="btn s">🔍 View Health JSON</a>
        </div>
        <footer>Real-Time Taxi Demand Forecasting System &copy; 2026 &middot; XGBoost &amp; FastAPI</footer>
    </div>
</body>
</html>"""


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "feature_store_records": _count_records(_get_db()) if _db_conn else 0,
        "current_simulated_time": str(current_simulated_time) if current_simulated_time else None,
    }


@app.post("/update_state")
def update_state(req: UpdateStateRequest) -> dict[str, str]:
    global current_simulated_time
    cfg = get_config()

    try:
        ts = datetime.fromisoformat(req.timestamp.replace("Z", ""))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid timestamp format.") from exc

    conn = _get_db()
    _upsert_demands(conn, ts, req.demands)
    _prune_old_records(conn, ts, cfg.data.feature_store_ttl_hours)

    current_simulated_time = ts
    logger.info("State updated: ts=%s  zones=%d", ts, len(req.demands))
    return {"message": "State updated successfully", "current_simulated_time": str(ts)}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> dict[str, float]:
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    dt = _parse_or_default_ts(req.timestamp)
    feats = _get_features_for_zone_time(req.zone, dt, req.hour, req.day_of_week)

    if feats is None:
        fallback = baseline_averages.get((req.zone, req.hour), 0.0)
        logger.info(
            "Missing features for zone=%d at %s.  Using baseline fallback: %.2f",
            req.zone, dt, fallback,
        )
        return {"predicted_demand": fallback}

    feat_df = pd.DataFrame([feats])[features]
    return {"predicted_demand": float(max(0.0, model.predict(feat_df)[0]))}


@app.post("/batch_predict", response_model=BatchPredictResponse)
def batch_predict(req: BatchPredictRequest) -> dict[str, dict[int, float]]:
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    dt = _parse_or_default_ts(req.timestamp)
    result: dict[int, float] = {}
    model_rows: list[dict[str, float]] = []
    model_zones: list[int] = []
    fallback_zones: list[int] = []

    for zone in req.zones:
        feats = _get_features_for_zone_time(zone, dt, req.hour, req.day_of_week)
        if feats is None:
            fallback_zones.append(zone)
        else:
            model_rows.append(feats)
            model_zones.append(zone)

    if model_rows:
        feat_df = pd.DataFrame(model_rows)[features]
        preds = model.predict(feat_df)
        for zone, pred in zip(model_zones, preds, strict=False):
            result[zone] = float(max(0.0, pred))

    for zone in fallback_zones:
        result[zone] = baseline_averages.get((zone, req.hour), 0.0)

    if fallback_zones:
        logger.info(
            "Batch: %d model preds, %d baseline fallbacks.",
            len(model_zones), len(fallback_zones),
        )

    return {"predictions": result}
