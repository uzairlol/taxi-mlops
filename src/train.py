"""
train.py — XGBoost training pipeline with Optuna HPO, MLflow experiment
tracking, and MLflow Model Registry integration.
"""
from __future__ import annotations

import logging
import os
import pickle
from typing import Any

import mlflow
import mlflow.xgboost
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config_loader import AppConfig, get_config

logger = logging.getLogger(__name__)

# Suppress Optuna's verbose per-trial output — summary logged at study end
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Convenient type alias
Metrics = dict[str, float]


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_and_split_data(
    processed_path: str,
    cfg: AppConfig,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, list[str]]:
    """
    Load the processed feature parquet, drop NaN warm-up rows from lag
    features, and perform a chronological train/validation split.

    Args:
        processed_path: Path to the processed demand Parquet.
        cfg:            Validated application configuration.

    Returns:
        (X_train, y_train, X_val, y_val, val_df, feature_columns)
    """
    logger.info("Loading processed data from %s ...", processed_path)
    df: pd.DataFrame = pd.read_parquet(processed_path)

    initial_count: int = len(df)
    df = df.dropna().reset_index(drop=True)
    logger.info(
        "Dropped %d NaN rows (lag warm-up).  Remaining: %d",
        initial_count - len(df),
        len(df),
    )

    split_date = pd.to_datetime(cfg.data.split_date)
    train_df = df[df["pickup_hour"] < split_date].copy()
    val_df = df[df["pickup_hour"] >= split_date].copy()

    logger.info(
        "Train: %d rows  (%s → %s)",
        len(train_df),
        train_df["pickup_hour"].min(),
        train_df["pickup_hour"].max(),
    )
    logger.info(
        "Val:   %d rows  (%s → %s)",
        len(val_df),
        val_df["pickup_hour"].min(),
        val_df["pickup_hour"].max(),
    )

    feature_cols: list[str] = cfg.features.columns
    target: str = cfg.features.target

    return (
        train_df[feature_cols],
        train_df[target],
        val_df[feature_cols],
        val_df[target],
        val_df,
        feature_cols,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(y_true: pd.Series, y_pred: np.ndarray, prefix: str) -> Metrics:
    """Compute MAE, RMSE, and R² and return as a prefixed metrics dict."""
    return {
        f"{prefix}_mae": float(mean_absolute_error(y_true, y_pred)),
        f"{prefix}_rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        f"{prefix}_r2": float(r2_score(y_true, y_pred)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Optuna hyperparameter search
# ─────────────────────────────────────────────────────────────────────────────

def run_optuna_study(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    cfg: AppConfig,
) -> dict[str, Any]:
    """
    Run an Optuna study to minimise validation MAE.
    Each trial is logged as a nested MLflow child run.

    Args:
        X_train, y_train: Training data.
        X_val, y_val:     Validation data.
        cfg:              Validated application configuration.

    Returns:
        Best hyperparameter dict found by the study.
    """
    ss = cfg.model.optuna.search_space

    def objective(trial: optuna.Trial) -> float:
        params: dict[str, Any] = {
            "n_estimators": trial.suggest_int("n_estimators", *ss.n_estimators),
            "max_depth": trial.suggest_int("max_depth", *ss.max_depth),
            "learning_rate": trial.suggest_float(
                "learning_rate", *ss.learning_rate, log=True
            ),
            "subsample": trial.suggest_float("subsample", *ss.subsample),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", *ss.colsample_bytree
            ),
            "random_state": cfg.model.random_state,
            "n_jobs": -1,
        }

        with mlflow.start_run(run_name=f"optuna_trial_{trial.number}", nested=True):
            mlflow.log_params(params)
            m = xgb.XGBRegressor(**params)
            m.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            val_mae = float(mean_absolute_error(y_val, m.predict(X_val)))
            mlflow.log_metric("val_mae", val_mae)

        return val_mae

    logger.info(
        "Starting Optuna HPO study: %d trials, timeout=%ss ...",
        cfg.model.optuna.n_trials,
        cfg.model.optuna.timeout_seconds,
    )
    study = optuna.create_study(direction="minimize", study_name="xgb_demand_hpo")
    study.optimize(
        objective,
        n_trials=cfg.model.optuna.n_trials,
        timeout=cfg.model.optuna.timeout_seconds,
        show_progress_bar=False,
    )

    best: dict[str, Any] = {
        **study.best_params, "random_state": cfg.model.random_state, "n_jobs": -1
    }
    logger.info(
        "HPO complete.  Best val_mae=%.4f  |  Params: %s",
        study.best_value,
        best,
    )
    return best


# ─────────────────────────────────────────────────────────────────────────────
# MLflow Model Registry
# ─────────────────────────────────────────────────────────────────────────────

def register_model(run_id: str, cfg: AppConfig) -> str | None:
    """
    Register the model artifact from a completed MLflow run into the
    Model Registry and assign it the 'staging' alias (MLflow 3.x style).

    Args:
        run_id: MLflow run ID that produced the model artifact.
        cfg:    Validated application configuration.

    Returns:
        The registered model version string, or None on failure.
    """
    client = MlflowClient()
    model_uri = f"runs:/{run_id}/model"
    registered_name = cfg.model.mlflow_registered_model

    logger.info(
        "Registering model '%s' from run %s ...", registered_name, run_id
    )
    result = mlflow.register_model(model_uri=model_uri, name=registered_name)
    version: str = str(result.version)

    # Use MLflow 3.x aliases instead of deprecated Stage transitions
    client.set_registered_model_alias(
        name=registered_name, alias="staging", version=version
    )
    client.set_registered_model_alias(
        name=registered_name, alias="latest", version=version
    )
    logger.info(
        "Model '%s' v%s registered with aliases [staging, latest].",
        registered_name,
        version,
    )
    return version


# ─────────────────────────────────────────────────────────────────────────────
# Main training pipeline
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s"
    )
    cfg = get_config()

    processed_file: str = cfg.data.processed_file
    model_output_path: str = cfg.model.output_path
    os.makedirs(os.path.dirname(model_output_path), exist_ok=True)

    X_train, y_train, X_val, y_val, _val_df, features = load_and_split_data(
        processed_file, cfg
    )

    mlflow.set_experiment(cfg.model.mlflow_experiment)

    with mlflow.start_run(run_name="xgb_train") as run:

        # ── Hyperparameter search ─────────────────────────────────────────────
        if cfg.model.optuna.enabled:
            best_params = run_optuna_study(X_train, y_train, X_val, y_val, cfg)
        else:
            d = cfg.model.defaults
            best_params = {
                "n_estimators": d.n_estimators,
                "max_depth": d.max_depth,
                "learning_rate": d.learning_rate,
                "subsample": d.subsample,
                "colsample_bytree": d.colsample_bytree,
                "random_state": cfg.model.random_state,
                "n_jobs": -1,
            }
            logger.info("Optuna disabled. Using default params: %s", best_params)

        # ── Final model ───────────────────────────────────────────────────────
        logger.info("Training final XGBoost model with best params ...")
        model = xgb.XGBRegressor(**best_params)
        model.fit(X_train, y_train)

        train_metrics = evaluate(y_train, model.predict(X_train), "train")
        val_metrics = evaluate(y_val, model.predict(X_val), "val")
        all_metrics: Metrics = {**train_metrics, **val_metrics}

        logger.info(
            "\n--- Evaluation ---\n"
            "  Train  MAE: %.4f  |  Val  MAE: %.4f\n"
            "  Train RMSE: %.4f  |  Val RMSE: %.4f\n"
            "  Train   R²: %.4f  |  Val   R²: %.4f",
            train_metrics["train_mae"], val_metrics["val_mae"],
            train_metrics["train_rmse"], val_metrics["val_rmse"],
            train_metrics["train_r2"], val_metrics["val_r2"],
        )

        # ── Log to MLflow ─────────────────────────────────────────────────────
        mlflow.log_params(best_params)
        mlflow.log_params({"optuna_enabled": cfg.model.optuna.enabled})
        mlflow.log_metrics(all_metrics)
        mlflow.xgboost.log_model(model, "model")

        # ── Persist pickle ────────────────────────────────────────────────────
        model_payload: dict[str, Any] = {
            "model": model,
            "features": features,
            "val_metrics": val_metrics,
        }
        logger.info("Saving model artifact to %s ...", model_output_path)
        with open(model_output_path, "wb") as fh:
            pickle.dump(model_payload, fh)

        # ── Register in MLflow Model Registry ────────────────────────────────
        register_model(run.info.run_id, cfg)

    logger.info("Training pipeline complete!")


if __name__ == "__main__":
    main()
