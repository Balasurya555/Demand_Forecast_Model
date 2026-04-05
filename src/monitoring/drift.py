"""
src/monitoring/drift.py
DriftMonitor -- KS-test per feature between reference and current windows,
performance degradation check, JSON report saving, prediction logging.
"""

import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from loguru import logger

from src.evaluation.metrics import evaluate_all


class DriftMonitor:

    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path) as fh:
            self.config = yaml.safe_load(fh)

        mon = self.config["monitoring"]
        self.wape_threshold = mon["wape_threshold"]
        self.p_value_thresh = mon["drift_p_value"]
        self.drift_window = mon["drift_window_size"]
        self.ref_window = mon["reference_window_size"]
        self.anomaly_z = mon["anomaly_zscore"]

        self.logs_dir = Path(self.config["paths"]["logs_dir"])
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def check_feature_drift(self, ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> dict:
        report = {}
        for col in ref_df.columns:
            if col in ("date", "id"):
                continue
            if not pd.api.types.is_numeric_dtype(ref_df[col]):
                continue
            if col not in cur_df.columns:
                continue

            ref_vals = ref_df[col].dropna().values
            cur_vals = cur_df[col].dropna().values

            if len(ref_vals) < 5 or len(cur_vals) < 5:
                continue

            stat, p_val = stats.ks_2samp(ref_vals, cur_vals)
            report[col] = {
                "ks_stat": round(float(stat), 6),
                "p_value": round(float(p_val), 6),
                "drift_detected": bool(p_val < self.p_value_thresh),
            }

        n_drifted = sum(1 for v in report.values() if v["drift_detected"])
        logger.info(
            f"Drift check: {n_drifted}/{len(report)} features drifted "
            f"(p < {self.p_value_thresh})"
        )
        return report

    def check_performance_degradation(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        metrics = evaluate_all(y_true, y_pred)
        degraded = metrics["wape"] > self.wape_threshold
        result = {
            "metrics": metrics,
            "wape_threshold": self.wape_threshold,
            "degraded": degraded,
        }
        if degraded:
            logger.warning(
                f"Performance degradation: WAPE={metrics['wape']:.4f} "
                f"> threshold={self.wape_threshold}"
            )
        else:
            logger.info(
                f"Performance OK: WAPE={metrics['wape']:.4f} "
                f"<= threshold={self.wape_threshold}"
            )
        return result

    def save_report(self, drift_report: dict, perf_report: dict | None = None,
                    filename: str | None = None) -> Path:
        if filename is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"drift_report_{ts}.json"

        combined = {
            "timestamp": datetime.now().isoformat(),
            "feature_drift": drift_report,
        }
        if perf_report is not None:
            combined["performance"] = perf_report

        path = self.logs_dir / filename
        with open(path, "w") as fh:
            json.dump(combined, fh, indent=2, default=str)

        logger.info(f"Drift report saved -> {path}")
        return path

    def log_prediction(self, store_nbr: int, family: str, date: str,
                       predicted: float, actual: float | None = None,
                       model: str = "lgbm") -> None:
        log_path = Path(self.config["paths"]["predictions_log"])
        log_path.parent.mkdir(parents=True, exist_ok=True)

        row = pd.DataFrame([{
            "timestamp": datetime.now().isoformat(),
            "store_nbr": store_nbr,
            "family": family,
            "date": date,
            "model": model,
            "predicted": predicted,
            "actual": actual,
        }])

        header = not log_path.exists()
        row.to_csv(log_path, mode="a", header=header, index=False)


def main() -> None:
    monitor = DriftMonitor()
    proc_dir = Path(monitor.config["paths"]["processed_data"])
    feat_path = proc_dir / "features.parquet"

    if not feat_path.exists():
        logger.error(f"{feat_path} not found.")
        return

    df = pd.read_parquet(feat_path)
    df = df.sort_values("date")

    unique_dates = sorted(df["date"].unique())
    if len(unique_dates) < monitor.ref_window + monitor.drift_window:
        logger.warning("Not enough dates for drift analysis")
        return

    ref_end = unique_dates[-(monitor.drift_window + 1)]
    ref_start = unique_dates[-(monitor.ref_window + monitor.drift_window)]
    cur_start = unique_dates[-monitor.drift_window]

    ref_df = df[(df["date"] >= ref_start) & (df["date"] <= ref_end)]
    cur_df = df[df["date"] >= cur_start]

    logger.info(f"Reference: {ref_start} -> {ref_end}  ({len(ref_df):,} rows)")
    logger.info(f"Current:   {cur_start} -> {unique_dates[-1]}  ({len(cur_df):,} rows)")

    drift_report = monitor.check_feature_drift(ref_df, cur_df)
    monitor.save_report(drift_report)


if __name__ == "__main__":
    main()
