"""
src/models/lgbm_model.py
LightGBM forecaster with TimeSeriesSplit CV and early stopping.
"""

import json
import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from loguru import logger

from .base import BaseForecaster


class LGBMForecaster(BaseForecaster):

    def __init__(self, model_name: str = "lgbm", config: dict | None = None):
        super().__init__(model_name=model_name, config=config)
        lgbm_cfg = self.config.get("models", {}).get("lgbm", {})
        self.n_estimators = lgbm_cfg.get("n_estimators", 1000)
        self.learning_rate = lgbm_cfg.get("learning_rate", 0.05)
        self.max_depth = lgbm_cfg.get("max_depth", 7)
        self.num_leaves = lgbm_cfg.get("num_leaves", 63)
        self.subsample = lgbm_cfg.get("subsample", 0.8)
        self.colsample_bytree = lgbm_cfg.get("colsample_bytree", 0.8)
        self.reg_alpha = lgbm_cfg.get("reg_alpha", 0.1)
        self.reg_lambda = lgbm_cfg.get("reg_lambda", 0.1)
        self.random_state = lgbm_cfg.get("random_state", 42)
        self.early_stopping_rounds = lgbm_cfg.get("early_stopping_rounds", 50)
        self.cv_splits = lgbm_cfg.get("cv_splits", 5)
        self.verbose = lgbm_cfg.get("verbose", -1)

        self.model = None
        self.feature_cols = None
        self.cv_scores = []

    def _build_model(self) -> lgb.LGBMRegressor:
        return lgb.LGBMRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            num_leaves=self.num_leaves,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            random_state=self.random_state,
            verbose=self.verbose,
        )

    def fit(self, X: pd.DataFrame, y=None, **kwargs) -> "LGBMForecaster":
        if hasattr(X, "columns"):
            self.feature_cols = list(X.columns)
        self.model = self._build_model()
        self.model.fit(X, y)
        self._is_fitted = True
        logger.info(f"LGBMForecaster fitted on {len(X):,} rows, {len(self.feature_cols)} features")
        return self

    def train_with_cv(self, X: pd.DataFrame, y: pd.Series, cv_splits: int | None = None) -> float:
        n_splits = cv_splits or self.cv_splits
        tscv = TimeSeriesSplit(n_splits=n_splits)
        self.cv_scores = []

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X), 1):
            X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_va = y.iloc[train_idx], y.iloc[val_idx]

            fold_model = self._build_model()
            fold_model.fit(
                X_tr, y_tr,
                eval_set=[(X_va, y_va)],
                callbacks=[
                    lgb.early_stopping(self.early_stopping_rounds, verbose=False),
                    lgb.log_evaluation(period=0),
                ],
            )
            preds = np.maximum(0, fold_model.predict(X_va))
            mae_val = float(np.mean(np.abs(y_va.values - preds)))
            self.cv_scores.append(mae_val)
            logger.info(f"  fold {fold}/{n_splits}  MAE={mae_val:.4f}")

        mean_mae = float(np.mean(self.cv_scores))
        logger.info(f"  CV mean MAE = {mean_mae:.4f}")
        self.fit(X, y)
        return mean_mae

    def predict(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        self._check_fitted()
        if hasattr(X, "columns") and self.feature_cols is not None:
            cols = [c for c in self.feature_cols if c in X.columns]
            X = X[cols]
        preds = self.model.predict(X)
        return np.maximum(0, preds)

    def predict_with_intervals(self, X: pd.DataFrame, alpha: float = 0.05, **kwargs):
        preds = self.predict(X)
        margin = np.abs(preds) * alpha + 1.0
        lower = np.maximum(0, preds - margin)
        upper = preds + margin
        return preds, lower, upper

    def feature_importance(self) -> pd.DataFrame:
        self._check_fitted()
        return (
            pd.DataFrame({
                "feature": self.feature_cols,
                "importance": self.model.feature_importances_,
            })
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    def save(self, path: str) -> None:
        super().save(path)
        meta_path = os.path.join(os.path.dirname(path), f"{self.model_name}_metadata.json")
        with open(meta_path, "w") as fh:
            json.dump({"feature_cols": self.feature_cols, "cv_scores": self.cv_scores}, fh, indent=2)

    def load(self, path: str) -> "LGBMForecaster":
        super().load(path)
        meta_path = os.path.join(os.path.dirname(path), f"{self.model_name}_metadata.json")
        if os.path.exists(meta_path):
            with open(meta_path) as fh:
                meta = json.load(fh)
            self.feature_cols = meta.get("feature_cols", self.feature_cols)
            self.cv_scores = meta.get("cv_scores", [])
        return self
