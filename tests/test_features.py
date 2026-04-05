"""
tests/test_features.py
Unit tests for the feature pipeline logic.
"""

import numpy as np
import pandas as pd
import pytest

from src.features.pipeline import (
    add_calendar_features,
    add_lag_features,
    add_rolling_features,
    add_oil_features,
    get_feature_columns,
)


@pytest.fixture
def sample_df():
    dates = pd.date_range("2023-01-01", periods=30, freq="D")
    rows = []
    for store in [1, 2]:
        for fam in ["A", "B"]:
            for d in dates:
                rows.append({
                    "date": d,
                    "store_nbr": store,
                    "family": fam,
                    "sales": float(np.random.randint(0, 100)),
                    "onpromotion": int(np.random.randint(0, 2)),
                })
    return pd.DataFrame(rows).sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)


class TestCalendarFeatures:
    def test_columns_exist(self, sample_df):
        df = add_calendar_features(sample_df.copy())
        expected = [
            "day_of_week", "month", "year", "day_of_month", "week_of_year",
            "dow_sin", "dow_cos", "month_sin", "month_cos", "woy_sin", "woy_cos",
        ]
        for col in expected:
            assert col in df.columns, f"Missing column: {col}"

    def test_cyclical_range(self, sample_df):
        df = add_calendar_features(sample_df.copy())
        for col in ["dow_sin", "dow_cos", "month_sin", "month_cos", "woy_sin", "woy_cos"]:
            assert df[col].min() >= -1.0, f"{col} has value < -1"
            assert df[col].max() <= 1.0, f"{col} has value > 1"

    def test_no_nulls(self, sample_df):
        df = add_calendar_features(sample_df.copy())
        calendar_cols = [
            "day_of_week", "month", "year", "dow_sin", "dow_cos",
            "month_sin", "month_cos", "woy_sin", "woy_cos",
        ]
        for col in calendar_cols:
            assert df[col].isnull().sum() == 0, f"Null values in {col}"

    def test_correctness(self, sample_df):
        df = add_calendar_features(sample_df.copy())
        jan1 = df[df["date"] == pd.Timestamp("2023-01-01")].iloc[0]
        assert jan1["day_of_week"] == 6  # Sunday
        assert jan1["month"] == 1


class TestLagFeatures:
    def test_columns_created(self, sample_df):
        df = add_lag_features(sample_df.copy(), lags=[7, 14])
        assert "sales_lag_7" in df.columns
        assert "sales_lag_14" in df.columns
        assert "promo_lag_7" in df.columns

    def test_lag_values(self, sample_df):
        df = add_lag_features(sample_df.copy(), lags=[1])
        for _, grp in df.groupby(["store_nbr", "family"]):
            grp = grp.sort_values("date")
            if len(grp) > 1:
                assert pd.isna(grp["sales_lag_1"].iloc[0])
                assert grp["sales_lag_1"].iloc[1] == grp["sales"].iloc[0]

    def test_rolling_created(self, sample_df):
        df = add_lag_features(sample_df.copy(), lags=[7])
        df = add_rolling_features(df, windows=[7])
        assert "sales_roll_mean_7" in df.columns
        assert "sales_roll_std_7" in df.columns
        assert "sales_roll_min_7" in df.columns
        assert "sales_roll_max_7" in df.columns
        assert "sales_roll_median_7" in df.columns


class TestOilFeatures:
    def test_graceful_skip(self, sample_df):
        df = sample_df.copy()
        assert "dcoilwtico" not in df.columns
        result = add_oil_features(df)
        assert "oil_price" not in result.columns

    def test_oil_features_added(self, sample_df):
        df = sample_df.copy()
        df["dcoilwtico"] = np.random.uniform(50, 100, len(df))
        result = add_oil_features(df)
        assert "oil_price" in result.columns
        assert "oil_lag_7" in result.columns
        assert "oil_roll_mean_7" in result.columns


class TestGetFeatureColumns:
    def test_returns_list(self, sample_df):
        cols = get_feature_columns(sample_df)
        assert isinstance(cols, list)

    def test_excludes_target_and_date(self, sample_df):
        cols = get_feature_columns(sample_df)
        assert "sales" not in cols
        assert "date" not in cols
        assert "id" not in cols

    def test_includes_features(self, sample_df):
        cols = get_feature_columns(sample_df)
        assert "store_nbr" in cols
        assert "family" in cols
