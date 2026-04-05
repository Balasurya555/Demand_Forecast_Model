"""
src/ingestion/loader.py
Loads and validates the 5 Kaggle Store Sales CSVs, fills oil gaps,
encodes holidays, and merges everything into data/processed/master.parquet.
"""

import pandas as pd
import numpy as np
import yaml
from pathlib import Path
from loguru import logger


def load_config() -> dict:
    with open("config.yaml", "r") as fh:
        return yaml.safe_load(fh)


def _validate_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Required dataset file not found: {path}. "
            f"Download the Kaggle Store Sales dataset and place all CSVs in {path.parent}/"
        )


def _load_train(raw_dir: Path, filename: str) -> pd.DataFrame:
    path = raw_dir / filename
    _validate_file(path)
    logger.info(f"Loading {path} ...")
    df = pd.read_csv(path, parse_dates=["date"],
                      dtype={"store_nbr": np.int32, "onpromotion": np.int32})
    logger.info(f"  -> {len(df):,} rows, columns: {list(df.columns)}")
    return df


def _load_test(raw_dir: Path, filename: str) -> pd.DataFrame:
    path = raw_dir / filename
    _validate_file(path)
    logger.info(f"Loading {path} ...")
    df = pd.read_csv(path, parse_dates=["date"],
                      dtype={"store_nbr": np.int32, "onpromotion": np.int32})
    df["sales"] = np.nan
    logger.info(f"  -> {len(df):,} rows (test, sales=NaN)")
    return df


def _load_stores(raw_dir: Path, filename: str) -> pd.DataFrame:
    path = raw_dir / filename
    _validate_file(path)
    logger.info(f"Loading {path} ...")
    df = pd.read_csv(path)
    logger.info(f"  -> {len(df):,} stores")
    return df


def _load_oil(raw_dir: Path, filename: str) -> pd.DataFrame:
    path = raw_dir / filename
    _validate_file(path)
    logger.info(f"Loading {path} ...")
    df = pd.read_csv(path, parse_dates=["date"])
    logger.info(f"  -> {len(df):,} raw oil rows")
    return df


def _fill_oil_gaps(
    oil: pd.DataFrame, min_date: pd.Timestamp, max_date: pd.Timestamp
) -> pd.DataFrame:
    full_dates = pd.DataFrame({"date": pd.date_range(min_date, max_date, freq="D")})
    oil = full_dates.merge(oil, on="date", how="left")
    oil["dcoilwtico"] = oil["dcoilwtico"].interpolate(method="linear", limit_direction="both")
    oil["dcoilwtico"] = oil["dcoilwtico"].bfill().ffill()
    logger.info(f"  -> Oil gap-filled to {len(oil):,} rows")
    return oil


def _load_holidays(raw_dir: Path, filename: str) -> pd.DataFrame:
    path = raw_dir / filename
    _validate_file(path)
    logger.info(f"Loading {path} ...")
    df = pd.read_csv(path, parse_dates=["date"])
    logger.info(f"  -> {len(df):,} holiday/event rows")
    return df


def _encode_holidays(holidays: pd.DataFrame) -> pd.DataFrame:
    national = holidays[
        (holidays["locale"] == "National") & (~holidays["transferred"])
    ][["date"]].drop_duplicates()
    national["is_national_holiday"] = 1

    events = holidays[holidays["type"] == "Event"][["date"]].drop_duplicates()
    events["is_event"] = 1

    merged = national.merge(events, on="date", how="outer")
    merged["is_national_holiday"] = merged["is_national_holiday"].fillna(0).astype(np.int8)
    merged["is_event"] = merged["is_event"].fillna(0).astype(np.int8)
    return merged


def load_data() -> None:
    config = load_config()
    raw_dir = Path(config["paths"]["raw_data"])
    proc_dir = Path(config["paths"]["processed_data"])
    proc_dir.mkdir(parents=True, exist_ok=True)

    train = _load_train(raw_dir, config["data"]["train_csv"])
    test = _load_test(raw_dir, config["data"]["test_csv"])
    stores = _load_stores(raw_dir, config["data"]["stores_csv"])
    oil_raw = _load_oil(raw_dir, config["data"]["oil_csv"])
    holidays_raw = _load_holidays(raw_dir, config["data"]["holidays_csv"])

    master = pd.concat([train, test], ignore_index=True)
    logger.info(f"Combined train+test: {len(master):,} rows")

    oil = _fill_oil_gaps(oil_raw, master["date"].min(), master["date"].max())
    holidays = _encode_holidays(holidays_raw)

    logger.info("Merging stores, oil, holidays ...")
    master = master.merge(stores, on="store_nbr", how="left")
    master = master.merge(oil, on="date", how="left")
    master = master.merge(holidays, on="date", how="left")

    master["is_national_holiday"] = master["is_national_holiday"].fillna(0).astype(np.int8)
    master["is_event"] = master["is_event"].fillna(0).astype(np.int8)

    master = master.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)

    out_path = proc_dir / "master.parquet"
    master.to_parquet(out_path, index=False, engine="pyarrow")
    logger.success(
        f"master.parquet saved -> {out_path}  "
        f"({master.shape[0]:,} rows x {master.shape[1]} cols)"
    )


if __name__ == "__main__":
    load_data()
