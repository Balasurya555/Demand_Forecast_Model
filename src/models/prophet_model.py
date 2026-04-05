"""
src/models/prophet_model.py
One Prophet model per (store_nbr, family) series, trained in parallel via joblib.
"""

import pickle
import os
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from loguru import logger

from .base import BaseForecaster


def _fit_single_prophet(key, data, params):
    import logging
    logging.getLogger("prophet").setLevel(logging.WARNING)
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    from prophet import Prophet

    df = pd.DataFrame({"ds": data["date"], "y": data["sales"]})
    df = df.dropna(subset=["y"])

    if len(df) < 10:
        return key, None

    m = Prophet(
        growth=params.get("growth", "linear"),
        yearly_seasonality=params.get("yearly_seasonality", True),
        weekly_seasonality=params.get("weekly_seasonality", True),
        daily_seasonality=params.get("daily_seasonality", False),
        changepoint_prior_scale=params.get("changepoint_prior_scale", 0.05),
        seasonality_prior_scale=params.get("seasonality_prior_scale", 10.0),
    )
    m.fit(df)
    return key, m


class ProphetForecaster(BaseForecaster):

    def __init__(self, model_name: str = "prophet", config: dict | None = None):
        super().__init__(model_name=model_name, config=config)
        self.params = self.config.get("models", {}).get("prophet", {})
        self.n_jobs = self.params.get("n_jobs", -1)
        self.models = {}
        self.series_keys = ["store_nbr", "family"]

    def fit(self, X: pd.DataFrame, y=None, **kwargs) -> "ProphetForecaster":
        data = X.copy()
        if y is not None:
            data["sales"] = y.values

        groups = list(data.groupby(self.series_keys))
        logger.info(f"ProphetForecaster: fitting {len(groups)} series (n_jobs={self.n_jobs}) ...")

        results = Parallel(n_jobs=self.n_jobs, prefer="threads")(
            delayed(_fit_single_prophet)(name, grp, self.params)
            for name, grp in groups
        )

        self.models = {k: m for k, m in results if m is not None}
        self._is_fitted = True
        logger.info(f"ProphetForecaster: {len(self.models)} models fitted")
        return self

    def predict(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        self._check_fitted()
        result = pd.Series(index=X.index, dtype=np.float64)

        for key, grp in X.groupby(self.series_keys):
            if key in self.models:
                m = self.models[key]
                future = pd.DataFrame({"ds": grp["date"]})
                fcst = m.predict(future)
                result.loc[grp.index] = fcst["yhat"].values
            else:
                result.loc[grp.index] = 0.0

        return np.maximum(0, result.values)

    def predict_with_intervals(self, X: pd.DataFrame, alpha: float = 0.05, **kwargs):
        self._check_fitted()
        preds = pd.Series(index=X.index, dtype=np.float64)
        lower = pd.Series(index=X.index, dtype=np.float64)
        upper = pd.Series(index=X.index, dtype=np.float64)

        for key, grp in X.groupby(self.series_keys):
            if key in self.models:
                m = self.models[key]
                future = pd.DataFrame({"ds": grp["date"]})
                fcst = m.predict(future)
                preds.loc[grp.index] = fcst["yhat"].values
                lower.loc[grp.index] = fcst["yhat_lower"].values
                upper.loc[grp.index] = fcst["yhat_upper"].values
            else:
                preds.loc[grp.index] = 0.0
                lower.loc[grp.index] = 0.0
                upper.loc[grp.index] = 0.0

        return (
            np.maximum(0, preds.values),
            np.maximum(0, lower.values),
            np.maximum(0, upper.values),
        )

    def save(self, path: str) -> None:
        self._check_fitted()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump({
                "model_name": self.model_name,
                "config": self.config,
                "params": self.params,
                "models": self.models,
                "series_keys": self.series_keys,
                "_is_fitted": self._is_fitted,
            }, fh)
        logger.info(f"ProphetForecaster saved -> {path}  ({len(self.models)} series)")

    def load(self, path: str) -> "ProphetForecaster":
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")
        with open(path, "rb") as fh:
            state = pickle.load(fh)
        self.__dict__.update(state)
        logger.info(f"ProphetForecaster loaded <- {path}  ({len(self.models)} series)")
        return self
