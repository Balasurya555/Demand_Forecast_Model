"""
src/features/pipeline.py
Generates lag, rolling, EWM, cyclical calendar, oil, promo, and store-aggregate
features from master.parquet -> features.parquet + feature_columns.json.
"""

import json
import numpy as np
import pandas as pd
import yaml
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from loguru import logger


def load_config() -> dict:
    with open("config.yaml", "r") as fh:
        return yaml.safe_load(fh)


def add_lag_features(df: pd.DataFrame, lags: list) -> pd.DataFrame:
    group = df.groupby(["store_nbr", "family"])
    for lag in lags:
        df[f"sales_lag_{lag}"] = group["sales"].shift(lag)
        if "onpromotion" in df.columns:
            df[f"promo_lag_{lag}"] = group["onpromotion"].shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame, windows: list) -> pd.DataFrame:
    group = df.groupby(["store_nbr", "family"])
    shifted = group["sales"].shift(1)
    df["_shifted_sales"] = shifted
    grp = df.groupby(["store_nbr", "family"])["_shifted_sales"]

    for w in windows:
        df[f"sales_roll_mean_{w}"] = grp.transform(
            lambda s: s.rolling(w, min_periods=1).mean()
        )
        df[f"sales_roll_std_{w}"] = grp.transform(
            lambda s: s.rolling(w, min_periods=1).std()
        )
        df[f"sales_roll_min_{w}"] = grp.transform(
            lambda s: s.rolling(w, min_periods=1).min()
        )
        df[f"sales_roll_max_{w}"] = grp.transform(
            lambda s: s.rolling(w, min_periods=1).max()
        )
        df[f"sales_roll_median_{w}"] = grp.transform(
            lambda s: s.rolling(w, min_periods=1).median()
        )

    df.drop(columns=["_shifted_sales"], inplace=True)
    return df


def add_ewm_features(df: pd.DataFrame, alphas: list) -> pd.DataFrame:
    group = df.groupby(["store_nbr", "family"])
    shifted = group["sales"].shift(1)
    df["_shifted_sales"] = shifted
    grp = df.groupby(["store_nbr", "family"])["_shifted_sales"]

    for alpha in alphas:
        col_name = f"sales_ewm_{str(alpha).replace('.', '_')}"
        df[col_name] = grp.transform(
            lambda s: s.ewm(alpha=alpha, min_periods=1).mean()
        )

    df.drop(columns=["_shifted_sales"], inplace=True)
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["day_of_month"] = df["date"].dt.day
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(np.int32)

    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["woy_sin"] = np.sin(2 * np.pi * df["week_of_year"] / 53)
    df["woy_cos"] = np.cos(2 * np.pi * df["week_of_year"] / 53)
    return df


def add_oil_features(df: pd.DataFrame) -> pd.DataFrame:
    if "dcoilwtico" not in df.columns:
        logger.warning("dcoilwtico column missing -- skipping oil features")
        return df

    df["oil_price"] = df["dcoilwtico"]
    df["oil_lag_7"] = df["oil_price"].shift(7)
    df["oil_lag_14"] = df["oil_price"].shift(14)
    df["oil_roll_mean_7"] = df["oil_price"].rolling(7, min_periods=1).mean()
    df["oil_roll_mean_14"] = df["oil_price"].rolling(14, min_periods=1).mean()
    df["oil_pct_change_7"] = df["oil_price"].pct_change(7).fillna(0)
    return df


def add_store_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    store_avg = (
        df.dropna(subset=["sales"])
        .groupby("store_nbr")["sales"]
        .mean()
        .rename("store_avg_sales")
    )
    df = df.merge(store_avg, on="store_nbr", how="left")

    family_avg = (
        df.dropna(subset=["sales"])
        .groupby("family")["sales"]
        .mean()
        .rename("family_avg_sales")
    )
    if "family_avg_sales" not in df.columns:
        df = df.merge(family_avg, on="family", how="left")
    return df


def label_encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    cat_cols = ["family", "city", "state", "type"]
    for col in cat_cols:
        if col in df.columns and df[col].dtype == object:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str).fillna("UNKNOWN"))
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    exclude = {"id", "date", "sales"}
    return [c for c in df.columns if c not in exclude]


def run_pipeline() -> None:
    config = load_config()
    proc_dir = Path(config["paths"]["processed_data"])
    master_path = proc_dir / "master.parquet"

    if not master_path.exists():
        raise FileNotFoundError(f"{master_path} not found. Run 'make data' first.")

    logger.info(f"Loading {master_path} ...")
    df = pd.read_parquet(master_path)
    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)

    lags = config["features"]["lags"]
    windows = config["features"]["rolling_windows"]
    alphas = config["features"]["ewm_alphas"]

    logger.info("Adding lag features ...")
    df = add_lag_features(df, lags)

    logger.info("Adding rolling features ...")
    df = add_rolling_features(df, windows)

    logger.info("Adding EWM features ...")
    df = add_ewm_features(df, alphas)

    logger.info("Adding calendar features ...")
    df = add_calendar_features(df)

    logger.info("Adding oil features ...")
    df = add_oil_features(df)

    logger.info("Adding store aggregates ...")
    df = add_store_aggregates(df)

    logger.info("Label-encoding categoricals ...")
    df = label_encode_categoricals(df)

    max_lag = max(lags)
    before = len(df)
    df = (
        df.groupby(["store_nbr", "family"], group_keys=False)
        .apply(lambda g: g.iloc[max_lag:])
        .reset_index(drop=True)
    )
    logger.info(f"Dropped {before - len(df):,} rows (< {max_lag}-day lag history)")

    out_path = proc_dir / "features.parquet"
    df.to_parquet(out_path, index=False, engine="pyarrow")
    logger.success(f"features.parquet -> {out_path}  ({df.shape[0]:,} x {df.shape[1]})")

    feat_cols = get_feature_columns(df)
    cols_path = proc_dir / "feature_columns.json"
    with open(cols_path, "w") as fh:
        json.dump(feat_cols, fh, indent=2)
    logger.success(f"feature_columns.json -> {cols_path}  ({len(feat_cols)} features)")


if __name__ == "__main__":
    run_pipeline()
