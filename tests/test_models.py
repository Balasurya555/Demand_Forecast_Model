"""
tests/test_models.py
Unit tests for LightGBM, Ensemble, and all evaluation metrics.
"""

import numpy as np
import pandas as pd
import pytest

from src.models.lgbm_model import LGBMForecaster
from src.models.ensemble import EnsembleForecaster
from src.evaluation.metrics import rmse, mae, mape, wape, smape, bias, coverage, evaluate_all


@pytest.fixture
def make_training_df():
    np.random.seed(42)
    n = 200
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    df = pd.DataFrame({
        "date": dates,
        "store_nbr": np.random.choice([1, 2], n),
        "family": np.random.choice([0, 1], n),
        "sales_lag_7": np.random.rand(n) * 50,
        "sales_lag_14": np.random.rand(n) * 50,
        "sales_roll_mean_7": np.random.rand(n) * 40,
        "sales_roll_std_7": np.random.rand(n) * 10,
        "day_of_week": dates.dayofweek,
        "month": dates.month,
        "dow_sin": np.sin(2 * np.pi * dates.dayofweek / 7),
        "dow_cos": np.cos(2 * np.pi * dates.dayofweek / 7),
        "onpromotion": np.random.randint(0, 2, n),
        "oil_price": np.random.uniform(50, 100, n),
        "is_national_holiday": np.random.choice([0, 1], n, p=[0.9, 0.1]),
        "sales": np.random.rand(n) * 100,
    })
    return df


@pytest.fixture
def feature_target(make_training_df):
    df = make_training_df
    X = df.drop(columns=["date", "sales"])
    y = df["sales"]
    return X, y


class TestLGBMForecaster:
    def test_fit(self, feature_target):
        X, y = feature_target
        model = LGBMForecaster(config={})
        model.fit(X, y)
        assert model._is_fitted

    def test_predict_shape(self, feature_target):
        X, y = feature_target
        model = LGBMForecaster(config={})
        model.fit(X, y)
        preds = model.predict(X)
        assert preds.shape == (len(X),)

    def test_non_negative(self, feature_target):
        X, y = feature_target
        model = LGBMForecaster(config={})
        model.fit(X, y)
        preds = model.predict(X)
        assert (preds >= 0).all()

    def test_intervals(self, feature_target):
        X, y = feature_target
        model = LGBMForecaster(config={})
        model.fit(X, y)
        preds, lower, upper = model.predict_with_intervals(X)
        assert (lower <= preds + 0.01).all()
        assert (preds <= upper + 0.01).all()

    def test_save_load(self, feature_target, tmp_path):
        X, y = feature_target
        model = LGBMForecaster(config={})
        model.fit(X, y)
        path = str(tmp_path / "lgbm.pkl")
        model.save(path)

        loaded = LGBMForecaster(config={})
        loaded.load(path)
        assert loaded._is_fitted
        assert loaded.feature_cols == model.feature_cols

        preds_orig = model.predict(X)
        preds_loaded = loaded.predict(X)
        np.testing.assert_array_almost_equal(preds_orig, preds_loaded)

    def test_feature_importance(self, feature_target):
        X, y = feature_target
        model = LGBMForecaster(config={})
        model.fit(X, y)
        fi = model.feature_importance()
        assert isinstance(fi, pd.DataFrame)
        assert "feature" in fi.columns
        assert "importance" in fi.columns
        assert len(fi) == len(X.columns)

    def test_reasonable_accuracy(self, feature_target):
        X, y = feature_target
        model = LGBMForecaster(config={})
        model.fit(X, y)
        preds = model.predict(X)
        train_mae = np.mean(np.abs(y.values - preds))
        assert 0 < train_mae < 100


class TestEnsembleForecaster:
    def _make_base_models(self, X, y):
        m1 = LGBMForecaster(model_name="lgbm_a", config={})
        m1.fit(X, y)
        m2 = LGBMForecaster(model_name="lgbm_b", config={})
        m2.fit(X, y)
        return {"lgbm_a": m1, "lgbm_b": m2}

    def test_fit(self, feature_target):
        X, y = feature_target
        models = self._make_base_models(X, y)
        oof = {k: m.predict(X) for k, m in models.items()}
        ens = EnsembleForecaster(models_dict=models, method="ridge")
        ens.fit(X, y, base_oof_preds=oof)
        assert ens._is_fitted

    def test_predict(self, feature_target):
        X, y = feature_target
        models = self._make_base_models(X, y)
        oof = {k: m.predict(X) for k, m in models.items()}
        ens = EnsembleForecaster(models_dict=models, method="ridge")
        ens.fit(X, y, base_oof_preds=oof)
        preds = ens.predict(X)
        assert preds.shape == (len(X),)
        assert (preds >= 0).all()

    def test_intervals(self, feature_target):
        X, y = feature_target
        models = self._make_base_models(X, y)
        oof = {k: m.predict(X) for k, m in models.items()}
        ens = EnsembleForecaster(models_dict=models, method="ridge")
        ens.fit(X, y, base_oof_preds=oof)
        p, lo, hi = ens.predict_with_intervals(X)
        assert (lo <= p + 0.01).all()
        assert (p <= hi + 0.01).all()

    def test_save_load(self, feature_target, tmp_path):
        X, y = feature_target
        models = self._make_base_models(X, y)
        oof = {k: m.predict(X) for k, m in models.items()}
        ens = EnsembleForecaster(models_dict=models, method="ridge")
        ens.fit(X, y, base_oof_preds=oof)
        path = str(tmp_path / "ens.pkl")
        ens.save(path)
        loaded = EnsembleForecaster(models_dict=models)
        loaded.load(path)
        assert loaded._is_fitted


class TestMetrics:
    def test_rmse_perfect(self):
        y = np.array([1.0, 2.0, 3.0])
        assert rmse(y, y) == 0.0

    def test_rmse_positive(self):
        y = np.array([1.0, 2.0, 3.0])
        p = np.array([1.5, 2.5, 3.5])
        assert rmse(y, p) > 0

    def test_mae_known(self):
        y = np.array([10.0, 20.0])
        p = np.array([12.0, 18.0])
        assert mae(y, p) == 2.0

    def test_wape_known(self):
        y = np.array([0.0, 0.0, 10.0])
        p = np.array([0.0, 5.0, 10.0])
        expected = 5.0 / 10.0
        assert abs(wape(y, p) - expected) < 1e-6

    def test_wape_all_zero(self):
        y = np.array([0.0, 0.0])
        p = np.array([0.0, 0.0])
        assert wape(y, p) == 0.0

    def test_coverage_full(self):
        y = np.array([5.0, 10.0, 15.0])
        lo = np.array([0.0, 0.0, 0.0])
        hi = np.array([20.0, 20.0, 20.0])
        assert coverage(y, lo, hi) == 1.0

    def test_coverage_partial(self):
        y = np.array([5.0, 10.0, 100.0])
        lo = np.array([0.0, 0.0, 0.0])
        hi = np.array([20.0, 20.0, 20.0])
        assert abs(coverage(y, lo, hi) - 2.0 / 3.0) < 1e-6

    def test_coverage_empty(self):
        assert coverage(np.array([]), np.array([]), np.array([])) == 0.0

    def test_smape_symmetric(self):
        y = np.array([10.0])
        p = np.array([12.0])
        s = smape(y, p)
        assert 0 < s < 1

    def test_bias_over_forecast(self):
        y = np.array([10.0, 20.0])
        p = np.array([15.0, 25.0])
        b = bias(y, p)
        assert b > 0

    def test_evaluate_all_keys(self):
        y = np.array([1.0, 2.0, 3.0])
        p = np.array([1.1, 2.1, 3.1])
        result = evaluate_all(y, p)
        assert "rmse" in result
        assert "mae" in result
        assert "wape" in result
        assert "smape" in result
        assert "bias" in result
