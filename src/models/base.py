"""
src/models/base.py
Abstract BaseForecaster -- all model wrappers inherit from this.
"""

from abc import ABC, abstractmethod
import os
import joblib
from loguru import logger


class BaseForecaster(ABC):
    """Abstract base for every forecasting model."""

    def __init__(self, model_name: str | None = None, config: dict | None = None):
        self.model_name = model_name or self.__class__.__name__
        self.config = config or {}
        self._is_fitted = False

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError(
                f"{self.__class__.__name__} ('{self.model_name}') is not fitted. "
                f"Call .fit() first."
            )

    @abstractmethod
    def fit(self, X, y=None, **kwargs):
        """Fit on training data."""

    @abstractmethod
    def predict(self, X, **kwargs):
        """Return point predictions as a numpy array."""

    @abstractmethod
    def predict_with_intervals(self, X, alpha: float = 0.05, **kwargs):
        """Return (predictions, lower_bound, upper_bound) as numpy arrays."""

    def save(self, path: str) -> None:
        self._check_fitted()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        joblib.dump(self.__dict__, path)
        logger.info(f"Model '{self.model_name}' saved -> {path}")

    def load(self, path: str) -> "BaseForecaster":
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")
        state = joblib.load(path)
        self.__dict__.update(state)
        logger.info(f"Model '{self.model_name}' loaded <- {path}")
        return self
