"""
src/models/lstm_model.py
PyTorch LSTM forecaster: seq_len=28, hidden=128, 2 layers, dropout=0.2, patience=10.
StandardScaler on X and y.  Early stopping.
"""

import json
import os
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import joblib
from loguru import logger

from .base import BaseForecaster


class DemandDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray | None = None, seq_len: int = 28):
        self.X = X
        self.y = y
        self.seq_len = seq_len

    def __len__(self) -> int:
        return max(0, len(self.X) - self.seq_len + 1)

    def __getitem__(self, idx: int):
        x_seq = self.X[idx: idx + self.seq_len]
        x_tensor = torch.FloatTensor(x_seq)
        if self.y is not None:
            y_tensor = torch.FloatTensor([self.y[idx + self.seq_len - 1]])
            return x_tensor, y_tensor
        return x_tensor


class LSTMNet(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out


class LSTMForecaster(BaseForecaster):

    def __init__(self, model_name: str = "lstm", config: dict | None = None):
        super().__init__(model_name=model_name, config=config)
        cfg = self.config.get("models", {}).get("lstm", {})
        self.seq_len = cfg.get("seq_len", 28)
        self.hidden_size = cfg.get("hidden_size", 128)
        self.num_layers = cfg.get("num_layers", 2)
        self.dropout = cfg.get("dropout", 0.2)
        self.lr = cfg.get("learning_rate", 0.001)
        self.epochs = cfg.get("epochs", 100)
        self.batch_size = cfg.get("batch_size", 128)
        self.patience = cfg.get("patience", 10)
        self.min_delta = cfg.get("min_delta", 0.001)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.x_scaler = StandardScaler()
        self.y_scaler = StandardScaler()
        self.feature_cols = None

    def fit(self, X: pd.DataFrame, y=None, **kwargs) -> "LSTMForecaster":
        self.feature_cols = [c for c in X.columns if c not in ("date", "id", "sales")]
        X_arr = X[self.feature_cols].values.astype(np.float32)
        self.x_scaler.fit(X_arr)
        X_scaled = self.x_scaler.transform(X_arr)

        y_arr = (
            y.values.reshape(-1, 1).astype(np.float32)
            if y is not None
            else np.zeros((len(X), 1), dtype=np.float32)
        )
        self.y_scaler.fit(y_arr)
        y_scaled = self.y_scaler.transform(y_arr).flatten()

        dataset = DemandDataset(X_scaled, y_scaled, seq_len=self.seq_len)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)

        input_size = X_scaled.shape[1]
        self.model = LSTMNet(input_size, self.hidden_size, self.num_layers, self.dropout).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()

        best_loss = float("inf")
        best_state = None
        wait = 0

        self.model.train()
        for epoch in range(1, self.epochs + 1):
            epoch_loss = 0.0
            n_batches = 0
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                optimizer.zero_grad()
                out = self.model(batch_x)
                loss = criterion(out, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)

            if avg_loss < best_loss - self.min_delta:
                best_loss = avg_loss
                best_state = copy.deepcopy(self.model.state_dict())
                wait = 0
            else:
                wait += 1

            if epoch % 10 == 0 or wait >= self.patience:
                logger.info(f"  epoch {epoch}/{self.epochs}  loss={avg_loss:.6f}  best={best_loss:.6f}  wait={wait}")

            if wait >= self.patience:
                logger.info(f"  Early stopping at epoch {epoch}")
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        self._is_fitted = True
        logger.info(f"LSTMForecaster fitted ({epoch} epochs, best_loss={best_loss:.6f})")
        return self

    def predict(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        self._check_fitted()
        X_arr = X[self.feature_cols].values.astype(np.float32)
        X_scaled = self.x_scaler.transform(X_arr)

        dataset = DemandDataset(X_scaled, seq_len=self.seq_len)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)

        self.model.eval()
        preds_list = []
        with torch.no_grad():
            for batch_x in loader:
                batch_x = batch_x.to(self.device)
                out = self.model(batch_x)
                preds_list.append(out.cpu().numpy())

        if len(preds_list) == 0:
            return np.zeros(len(X))

        raw = np.vstack(preds_list)
        raw = self.y_scaler.inverse_transform(raw).flatten()

        n_pad = len(X) - len(raw)
        if n_pad > 0:
            raw = np.concatenate([np.full(n_pad, raw[0]), raw])

        return np.maximum(0, raw)

    def predict_with_intervals(self, X: pd.DataFrame, alpha: float = 0.05, **kwargs):
        preds = self.predict(X)
        margin = np.abs(preds) * alpha + 1.0
        lower = np.maximum(0, preds - margin)
        upper = preds + margin
        return preds, lower, upper

    def save(self, path: str) -> None:
        self._check_fitted()
        base_dir = os.path.dirname(path) or "."
        os.makedirs(base_dir, exist_ok=True)

        joblib.dump({
            "model_name": self.model_name,
            "config": self.config,
            "feature_cols": self.feature_cols,
            "seq_len": self.seq_len,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "_is_fitted": self._is_fitted,
        }, path)

        joblib.dump(self.x_scaler, os.path.join(base_dir, f"{self.model_name}_x_scaler.pkl"))
        joblib.dump(self.y_scaler, os.path.join(base_dir, f"{self.model_name}_y_scaler.pkl"))
        torch.save(self.model.state_dict(), os.path.join(base_dir, f"{self.model_name}_weights.pth"))

        with open(os.path.join(base_dir, f"{self.model_name}_metadata.json"), "w") as fh:
            json.dump({"feature_cols": self.feature_cols, "seq_len": self.seq_len}, fh, indent=2)

        logger.info(f"LSTMForecaster saved -> {path}")

    def load(self, path: str) -> "LSTMForecaster":
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")

        base_dir = os.path.dirname(path) or "."
        state = joblib.load(path)
        self.__dict__.update(state)

        self.x_scaler = joblib.load(os.path.join(base_dir, f"{self.model_name}_x_scaler.pkl"))
        self.y_scaler = joblib.load(os.path.join(base_dir, f"{self.model_name}_y_scaler.pkl"))

        with open(os.path.join(base_dir, f"{self.model_name}_metadata.json")) as fh:
            meta = json.load(fh)
        self.feature_cols = meta["feature_cols"]

        input_size = len(self.feature_cols)
        self.model = LSTMNet(input_size, self.hidden_size, self.num_layers, self.dropout).to(self.device)
        self.model.load_state_dict(
            torch.load(os.path.join(base_dir, f"{self.model_name}_weights.pth"), map_location=self.device)
        )
        self.model.eval()
        logger.info(f"LSTMForecaster loaded <- {path}")
        return self
