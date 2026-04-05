"""
src/models/train_all.py
CLI orchestrator: trains selected models, logs to MLflow,
saves evaluation_summary.csv, prints best model by WAPE.
"""

import argparse
import json
import numpy as np
import pandas as pd
import yaml
import mlflow
from pathlib import Path
from loguru import logger
from sklearn.model_selection import TimeSeriesSplit

from src.models.lgbm_model import LGBMForecaster
from src.models.prophet_model import ProphetForecaster
from src.models.lstm_model import LSTMForecaster
from src.models.ensemble import EnsembleForecaster
from src.evaluation.metrics import evaluate_all, print_metrics


def load_config() -> dict:
    with open("config.yaml", "r") as fh:
        return yaml.safe_load(fh)


def _get_feature_cols(proc_dir: Path) -> list:
    cols_path = proc_dir / "feature_columns.json"
    if cols_path.exists():
        with open(cols_path) as fh:
            return json.load(fh)
    return []


def _prepare_xy(df: pd.DataFrame, feature_cols: list):
    available = [c for c in feature_cols if c in df.columns]
    X = df[available].copy()
    y = df["sales"].copy()
    return X, y


def _collect_oof_predictions(model, X, y, n_splits=5):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    oof = np.full(len(y), np.nan)

    for train_idx, val_idx in tscv.split(X):
        X_tr = X.iloc[train_idx]
        y_tr = y.iloc[train_idx]
        X_va = X.iloc[val_idx]

        clone = model.__class__(config=model.config)
        clone.fit(X_tr, y_tr)
        oof[val_idx] = clone.predict(X_va)

    mask = np.isnan(oof)
    if mask.any():
        oof[mask] = np.nanmean(oof)
    return oof


def run_training(models_to_run: list, val_days: int) -> None:
    config = load_config()
    proc_dir = Path(config["paths"]["processed_data"])
    models_dir = Path(config["paths"]["models_dir"])
    metrics_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    features_path = proc_dir / "features.parquet"
    if not features_path.exists():
        raise FileNotFoundError(f"{features_path} not found. Run 'make features' first.")

    logger.info(f"Loading {features_path} ...")
    df = pd.read_parquet(features_path)
    df = df.dropna(subset=["sales"])

    feature_cols = _get_feature_cols(proc_dir)
    if not feature_cols:
        feature_cols = [c for c in df.columns if c not in ("id", "date", "sales")]

    max_date = df["date"].max()
    val_start = max_date - pd.Timedelta(days=val_days)

    train_df = df[df["date"] <= val_start].copy()
    val_df = df[df["date"] > val_start].copy()

    logger.info(
        f"Train: {len(train_df):,} rows (<= {val_start.date()})  |  "
        f"Val: {len(val_df):,} rows (> {val_start.date()})"
    )

    X_train, y_train = _prepare_xy(train_df, feature_cols)
    X_val, y_val = _prepare_xy(val_df, feature_cols)

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    fitted_models = {}
    oof_preds = {}
    summary_rows = []

    for m_name in models_to_run:
        if m_name == "ensemble":
            continue

        with mlflow.start_run(run_name=m_name):
            logger.info(f"{'=' * 60}")
            logger.info(f"Training: {m_name}")
            logger.info(f"{'=' * 60}")

            if m_name == "lgbm":
                model = LGBMForecaster(config=config)
                cv_score = model.train_with_cv(X_train, y_train)
                mlflow.log_metric("cv_mae", cv_score)
            elif m_name == "prophet":
                model = ProphetForecaster(config=config)
                model.fit(train_df, y_train)
            elif m_name == "lstm":
                model = LSTMForecaster(config=config)
                model.fit(X_train, y_train)
            else:
                logger.warning(f"Unknown model '{m_name}', skipping.")
                continue

            fitted_models[m_name] = model

            if m_name == "prophet":
                preds = model.predict(val_df)
            else:
                preds = model.predict(X_val)

            metrics = evaluate_all(y_val.values, preds)
            for k, v in metrics.items():
                mlflow.log_metric(k, v)

            mlflow.log_params({
                "model": m_name,
                "val_days": val_days,
                "n_train": len(train_df),
                "n_val": len(val_df),
            })

            save_path = str(models_dir / m_name / "model.pkl")
            model.save(save_path)

            if m_name == "lgbm":
                oof_preds[m_name] = _collect_oof_predictions(model, X_train, y_train)
            else:
                oof_preds[m_name] = (
                    preds[:len(y_train)]
                    if len(preds) >= len(y_train)
                    else np.zeros(len(y_train))
                )

            row = {"model": m_name, **metrics}
            summary_rows.append(row)
            print_metrics(metrics)

    if "ensemble" in models_to_run and len(fitted_models) >= 1:
        with mlflow.start_run(run_name="ensemble"):
            logger.info(f"{'=' * 60}")
            logger.info("Training: ensemble (Ridge meta-learner)")
            logger.info(f"{'=' * 60}")

            min_len = len(y_train)
            aligned_oof = {k: v[:min_len] for k, v in oof_preds.items()}

            ens = EnsembleForecaster(
                models_dict=fitted_models,
                method="ridge",
                config=config,
            )
            ens.fit(X_train, y_train, base_oof_preds=aligned_oof)

            ens_preds = ens.predict(X_val)
            ens_metrics = evaluate_all(y_val.values, ens_preds)

            for k, v in ens_metrics.items():
                mlflow.log_metric(k, v)

            ens.save(str(models_dir / "ensemble" / "meta_learner.pkl"))
            summary_rows.append({"model": "ensemble", **ens_metrics})
            print_metrics(ens_metrics)

    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        summary_path = metrics_dir / "evaluation_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        logger.info(f"\nEvaluation summary saved -> {summary_path}")
        logger.info(f"\n{summary_df.to_string(index=False)}")

        best = summary_df.loc[summary_df["wape"].idxmin()]
        logger.success(f"\nBest model by WAPE: {best['model']}  (WAPE={best['wape']:.4f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train demand forecasting models")
    parser.add_argument("--models", nargs="+", default=["lgbm"],
                        choices=["lgbm", "prophet", "lstm", "ensemble"])
    parser.add_argument("--val-days", type=int, default=28)
    args = parser.parse_args()
    run_training(args.models, args.val_days)


if __name__ == "__main__":
    main()
