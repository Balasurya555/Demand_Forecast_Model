"""
src/api/predictor.py
ForecastPredictor -- lazy model loading, feature-row generation for future
dates by forward-filling last known lag/rolling values from history.
"""

import json
import numpy as np
import pandas as pd
import yaml
from pathlib import Path
from loguru import logger

from src.models.lgbm_model import LGBMForecaster
from src.models.prophet_model import ProphetForecaster
from src.models.lstm_model import LSTMForecaster
from src.models.ensemble import EnsembleForecaster
from src.api.schemas import ForecastRequest, ForecastPoint


_MODEL_CLASSES = {
    "lgbm": LGBMForecaster,
    "prophet": ProphetForecaster,
    "lstm": LSTMForecaster,
    "ensemble": EnsembleForecaster,
}


class ForecastPredictor:

    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, "r") as fh:
            self.config = yaml.safe_load(fh)

        self.models_dir = Path(self.config["paths"]["models_dir"])
        self.proc_dir = Path(self.config["paths"]["processed_data"])
        self.loaded_models = {}

    def load_model(self, model_name: str):
        if model_name in self.loaded_models:
            return self.loaded_models[model_name]

        path = self.models_dir / f"{model_name}_model.pkl"
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        cls = _MODEL_CLASSES.get(model_name)
        if cls is None:
            raise ValueError(f"Unknown model type: {model_name}")

        if model_name == "ensemble":
            m = cls(models_dict={}, method="ridge", config=self.config)
        else:
            m = cls(config=self.config)

        m.load(str(path))
        self.loaded_models[model_name] = m
        logger.info(f"Predictor: model '{model_name}' loaded")
        return m

    def _load_feature_cols(self) -> list:
        cols_path = self.proc_dir / "feature_columns.json"
        if cols_path.exists():
            with open(cols_path) as fh:
                return json.load(fh)
        return []

    def _build_forecast_df(self, store_nbr, family, start_date, horizon_days):
        feat_path = self.proc_dir / "features.parquet"
        if not feat_path.exists():
            raise FileNotFoundError("features.parquet not found -- run the pipeline first")

        df = pd.read_parquet(feat_path)
        mask = df["store_nbr"] == store_nbr
        if df["family"].dtype == object:
            mask &= df["family"] == family

        series = df[mask].sort_values("date")
        lags = self.config["features"]["lags"]
        max_lag = max(lags)
        tail = series.tail(max_lag)

        if tail.empty:
            raise ValueError(f"No history for store_nbr={store_nbr}, family='{family}'")

        future_dates = pd.date_range(start=start_date, periods=horizon_days, freq="D")
        future = pd.DataFrame({"date": future_dates})
        future["store_nbr"] = store_nbr

        last_row = tail.iloc[-1]
        feature_cols = self._load_feature_cols()
        for col in feature_cols:
            if col in ("date", "store_nbr"):
                continue
            if col not in future.columns:
                future[col] = last_row.get(col, 0)

        future["day_of_week"] = future["date"].dt.dayofweek
        future["month"] = future["date"].dt.month
        future["year"] = future["date"].dt.year
        future["day_of_month"] = future["date"].dt.day
        woy = future["date"].dt.isocalendar().week.astype(np.int32)
        future["week_of_year"] = woy.values

        future["dow_sin"] = np.sin(2 * np.pi * future["day_of_week"] / 7)
        future["dow_cos"] = np.cos(2 * np.pi * future["day_of_week"] / 7)
        future["month_sin"] = np.sin(2 * np.pi * future["month"] / 12)
        future["month_cos"] = np.cos(2 * np.pi * future["month"] / 12)
        future["woy_sin"] = np.sin(2 * np.pi * future["week_of_year"] / 53)
        future["woy_cos"] = np.cos(2 * np.pi * future["week_of_year"] / 53)

        return future

    def predict(self, req: ForecastRequest) -> list:
        model = self.load_model(req.model)
        future_df = self._build_forecast_df(
            req.store_nbr, req.family, req.start_date, req.horizon_days
        )

        if req.include_intervals:
            preds, lower, upper = model.predict_with_intervals(future_df)
        else:
            preds = model.predict(future_df)
            lower = [None] * len(preds)
            upper = [None] * len(preds)

        points = []
        for d, p, lo, hi in zip(future_df["date"], preds, lower, upper):
            points.append(
                ForecastPoint(
                    date=str(d.date()),
                    predicted_sales=round(float(p), 2),
                    lower_bound=round(float(lo), 2) if lo is not None else None,
                    upper_bound=round(float(hi), 2) if hi is not None else None,
                )
            )
        return points
