# Real-Time Taxi Demand Forecasting System

A production-style MLOps system that ingests raw NYC taxi trip data, engineers
real-time lag/rolling features, trains an Optuna-tuned XGBoost model with full
MLflow experiment tracking & Model Registry, and serves predictions via a
stateful FastAPI application backed by a persistent SQLite feature store.

---

## System Architecture

```mermaid
graph TD
    A[Raw NYC Parquet Data] --> B[Data Pipeline: Aggregate & Zero-Fill]
    B --> C[Feature Engineering: Lags & Rolling Means]
    C --> D[Optuna HPO: XGBoost Regressor]
    D --> E[MLflow Experiment Tracking + Model Registry]
    D --> F[Saved Model: taxi_demand_model.pkl]
    F --> G[FastAPI + SQLite Feature Store]
    H[Streaming Simulator] -- /batch_predict --> G
    H -- /update_state --> G
    G --> I[KS-Test Drift Monitor: monitoring_logs.csv]
    J[config.yaml] -.-> B & D & G & H
```

---

## Project Structure

```
taxi-mlops/
│
├── config.yaml                          # Central config (paths, HPO, features, API)
├── pyproject.toml                       # ruff + mypy lint/type-check config
├── requirements.txt                     # Python dependencies
│
├── src/
│   ├── config_loader.py                 # Pydantic AppConfig loader (cached singleton)
│   ├── process_data.py                  # Data pipeline: aggregate → feature engineer
│   ├── train.py                         # Optuna HPO + MLflow Registry training
│   └── monitoring.py                    # MAE/RMSE & KS-test drift logger
│
├── api/
│   └── main.py                          # FastAPI: SQLite feature store + endpoints
│
├── tests/
│   ├── test_pipeline.py                 # 7 unit tests (feature engineering)
│   ├── test_api.py                      # 9 unit tests (API endpoints, in-memory SQLite)
│   └── test_integration.py             # 20 integration tests (E2E pipeline)
│
├── simulate_stream.py                   # Replay validation hours against live API
│
├── data/
│   ├── raw/                             # Raw NYC trip parquet files
│   ├── processed/                       # Engineered feature parquet
│   └── feature_store.db                # SQLite feature store (auto-created)
│
├── models/
│   └── taxi_demand_model.pkl            # Serialized model + feature list + val metrics
│
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
│
└── mlruns/                              # MLflow tracking artifacts
```

---

## Quality Gates

| Check | Command | Status |
|---|---|---|
| Lint | `ruff check src/ api/ tests/ simulate_stream.py` | ✅ 0 errors |
| Types | `mypy src/ api/` | ✅ 0 errors |
| Tests | `pytest tests/ -v` | ✅ 36 / 36 passed |

---

## Installation & Setup

### Prerequisites
- Python 3.11+
- Conda (Miniconda/Anaconda) or a Python virtual environment

### Install Dependencies
```bash
pip install -r requirements.txt
```

---

## Step-by-Step Execution Guide

### 1. Configure
All parameters live in [`config.yaml`](config.yaml). Review and adjust paths,
date ranges, and Optuna search space before running.

### 2. Run Data Pipeline
Aggregate raw trip records to hourly zone demand and engineer lag/rolling features:
```bash
python src/process_data.py
```
*Output: `data/processed/processed_demand.parquet`*

### 3. Train Model (with Optuna HPO)
Chronological train/val split → Optuna hyperparameter search (logged as nested
MLflow child runs) → final model → MLflow Model Registry (aliases: `staging`, `latest`):
```bash
python src/train.py
```
*Output: `models/taxi_demand_model.pkl` + MLflow run logged to `mlruns/`*

View the MLflow UI:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 4. Launch FastAPI Server
On startup the server loads the model and pre-populates the SQLite feature store
from the processed parquet:
```bash
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```
Open [http://localhost:8000](http://localhost:8000) for the dashboard or
[http://localhost:8000/docs](http://localhost:8000/docs) for Swagger UI.

### 5. Run Streaming Simulation
Replays validation hours, queries predictions, pushes actuals back to update the
feature store, and logs drift metrics:
```bash
python simulate_stream.py --delay 0.05
```
*Output: `data/monitoring_logs.csv`*

### 6. Run Tests
```bash
pytest tests/ -v
```

---

## Running with Docker

```bash
# Build
docker build -t taxi-mlops -f docker/Dockerfile .

# Run (mounts data + models for persistence)
docker-compose -f docker/docker-compose.yml up
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Dashboard (model status, feature store record count) |
| `GET` | `/health` | JSON health check |
| `POST` | `/predict` | Single-zone demand forecast |
| `POST` | `/batch_predict` | Multi-zone demand forecast |
| `POST` | `/update_state` | Ingest actuals + prune stale records (TTL) |

---

## Key Design Decisions

1. **SQLite Feature Store** — Replaces the original unbounded in-memory dict.
   Survives restarts, supports TTL pruning on every `/update_state` call, and uses
   WAL mode for concurrent reads during batch prediction.

2. **Single-Query Feature Window** — `_get_features_for_zone_time()` issues one
   SQL range query covering all required lags (up to 168 h) and rolling windows
   (up to 24 h), avoiding N+1 query patterns.

3. **Optuna HPO** — Each trial is a nested MLflow child run, making the full
   search history visible in the MLflow UI tree. Disabled via `optuna.enabled:
   false` in `config.yaml` to use default params instead.

4. **MLflow Model Registry** — Uses the v3.x alias API (`staging` / `latest`)
   instead of deprecated stage transitions, making the production promotion
   workflow forward-compatible.

5. **Target Leakage Prevention** — All rolling averages are computed on a
   shift-1 window so that the current hour's demand never bleeds into its own
   features.

6. **Chronological Split** — Train/val split is strictly temporal to faithfully
   evaluate real-world forecasting performance.

7. **KS-Test Drift Detection** — Non-parametric two-sample test comparing the
   current hour's actual demand distribution against the training baseline.
   p-value < 0.05 flags a statistically significant distributional shift.
