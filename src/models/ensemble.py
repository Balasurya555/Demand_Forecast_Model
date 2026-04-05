"""
src/models/ensemble.py
Ensemble meta-learner: Ridge stacking on out-of-fold predictions
or inverse-RMSE weighted average.
"""

import os
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import Ridge
from loguru import logger

from .base import BaseForecaster


class EnsembleForecaster(BaseForecaster):

    def __init__(
        self,
        models_dict: dict | None = None,
        method: str = "ridge",
        model_name: str = "ensemble",
        config: dict | None = None,
    ):
        super().__init__(model_name=model_name, config=config)
        self.models_dict = models_dict or {}
        self.method = method
        ens_cfg = self.config.get("models", {}).get("ensemble", {})
        self.ridge_alpha = ens_cfg.get("ridge_alpha", 1.0)
        self.meta_model = None
        self.weights = {}
        self.base_model_names = []

    def fit(self, X, y=None, base_oof_preds=None, **kwargs) -> "EnsembleForecaster":
        if base_oof_preds is None:
            raise ValueError("base_oof_preds is required for ensemble training")

        self.base_model_names = list(base_oof_preds.keys())

        if self.method == "ridge":
            meta_X = pd.DataFrame(base_oof_preds)
            self.meta_model = Ridge(alpha=self.ridge_alpha)
            self.meta_model.fit(meta_X, y)
            logger.info(
                f"EnsembleForecaster (Ridge) fitted on {len(self.base_model_names)} base models. "
                f"Coefficients: {dict(zip(self.base_model_names, self.meta_model.coef_))}"
            )

        elif self.method == "weighted_average":
            self.weights = {}
            for name, preds in base_oof_preds.items():
                rmse_val = float(np.sqrt(np.mean((y.values - preds) ** 2)))
                self.weights[name] = 1.0 / (rmse_val + 1e-8)
            total = sum(self.weights.values())
            self.weights = {k: v / total for k, v in self.weights.items()}
            logger.info(f"EnsembleForecaster (weighted_average) weights: {self.weights}")

        else:
            raise ValueError(f"Unknown ensemble method: {self.method}")

        for name, model in self.models_dict.items():
            if not model._is_fitted:
                logger.info(f"  Fitting base model '{name}' on full training data ...")
                model.fit(X, y)

        self._is_fitted = True
        return self

    def predict(self, X, **kwargs) -> np.ndarray:
        self._check_fitted()
        base_preds = {}
        for name, model in self.models_dict.items():
            base_preds[name] = model.predict(X)

        if self.method == "ridge" and self.meta_model is not None:
            meta_X = pd.DataFrame(base_preds)
            preds = self.meta_model.predict(meta_X)
        elif self.method == "weighted_average":
            preds = np.zeros(len(X))
            for name, w in self.weights.items():
                if name in base_preds:
                    preds += w * base_preds[name]
        else:
            raise RuntimeError(f"Unknown method: {self.method}")

        return np.maximum(0, preds)

    def predict_with_intervals(self, X, alpha: float = 0.05, **kwargs):
        preds = self.predict(X)
        margin = np.abs(preds) * alpha + 1.0
        lower = np.maximum(0, preds - margin)
        upper = preds + margin
        return preds, lower, upper

    def save(self, path: str) -> None:
        self._check_fitted()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        joblib.dump({
            "model_name": self.model_name,
            "config": self.config,
            "method": self.method,
            "ridge_alpha": self.ridge_alpha,
            "meta_model": self.meta_model,
            "weights": self.weights,
            "base_model_names": self.base_model_names,
            "_is_fitted": self._is_fitted,
        }, path)
        logger.info(f"EnsembleForecaster saved -> {path}")

    def load(self, path: str) -> "EnsembleForecaster":
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")
        state = joblib.load(path)
        self.__dict__.update(state)
        logger.info(f"EnsembleForecaster loaded <- {path}")
        return self
