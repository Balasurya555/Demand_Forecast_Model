"""
src/evaluation/metrics.py
Comprehensive evaluation metrics for demand forecasting.
"""

import numpy as np
import pandas as pd
from loguru import logger


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.maximum(np.abs(y_true), 1e-8)
    return float(np.mean(np.abs(y_true - y_pred) / denom))


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.sum(np.abs(y_true))
    if denom < 1e-8:
        return 0.0
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    denom = np.maximum(denom, 1e-8)
    return float(np.mean(np.abs(y_true - y_pred) / denom))


def bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.sum(np.abs(y_true))
    if denom < 1e-8:
        return 0.0
    return float(np.sum(y_pred - y_true) / denom)


def coverage(
    y_true: np.ndarray,
    lower_bound: np.ndarray,
    upper_bound: np.ndarray,
) -> float:
    if len(y_true) == 0:
        return 0.0
    within = (y_true >= lower_bound) & (y_true <= upper_bound)
    return float(np.mean(within))


def evaluate_all(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lower_bound: np.ndarray | None = None,
    upper_bound: np.ndarray | None = None,
) -> dict:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    result = {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "mape": mape(y_true, y_pred),
        "wape": wape(y_true, y_pred),
        "smape": smape(y_true, y_pred),
        "bias": bias(y_true, y_pred),
    }

    if lower_bound is not None and upper_bound is not None:
        result["coverage"] = coverage(
            y_true,
            np.asarray(lower_bound, dtype=np.float64),
            np.asarray(upper_bound, dtype=np.float64),
        )

    return result


def evaluate_by_segment(
    df: pd.DataFrame,
    target_col: str = "sales",
    pred_col: str = "prediction",
    segment_cols: list | None = None,
) -> pd.DataFrame:
    if segment_cols is None:
        segment_cols = ["store_nbr", "family"]

    rows = []
    for keys, grp in df.groupby(segment_cols):
        y_true = grp[target_col].values
        y_pred = grp[pred_col].values
        m = evaluate_all(y_true, y_pred)
        if isinstance(keys, tuple):
            for i, col in enumerate(segment_cols):
                m[col] = keys[i]
        else:
            m[segment_cols[0]] = keys
        m["n_samples"] = len(grp)
        rows.append(m)

    return pd.DataFrame(rows)


def print_metrics(metrics: dict) -> None:
    logger.info("--- Evaluation Metrics ---")
    for k, v in metrics.items():
        logger.info(f"  {k.upper():>10s} : {v:.4f}")
    logger.info("--------------------------")
