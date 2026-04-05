"""
src/ingestion/simulator.py
Replays historical rows as a live stream with configurable delay and noise.
CLI flags: --stores, --families, --anomaly-rate, --delay, --max-days
"""

import argparse
import time
import numpy as np
import pandas as pd
import yaml
from pathlib import Path
from loguru import logger


def load_config() -> dict:
    with open("config.yaml", "r") as fh:
        return yaml.safe_load(fh)


def run_simulator(
    stores: list | None,
    families: list | None,
    anomaly_rate: float,
    delay: float,
    max_days: int | None,
) -> None:
    config = load_config()
    master_path = Path(config["paths"]["processed_data"]) / "master.parquet"

    if not master_path.exists():
        raise FileNotFoundError(
            f"master.parquet not found at {master_path}. Run 'make data' first."
        )

    logger.info(f"Loading {master_path} for simulation ...")
    df = pd.read_parquet(master_path)
    df = df.dropna(subset=["sales"])

    if stores:
        df = df[df["store_nbr"].isin(stores)]
        logger.info(f"Filtered to stores: {stores}")
    if families:
        df = df[df["family"].isin(families)]
        logger.info(f"Filtered to families: {families}")

    if df.empty:
        logger.warning("No data matched the filter criteria. Exiting.")
        return

    dates = sorted(df["date"].unique())
    if max_days is not None:
        dates = dates[:max_days]

    logger.info(
        f"Simulation starting: {len(dates)} days, "
        f"anomaly_rate={anomaly_rate}, delay={delay}s"
    )

    for i, d in enumerate(dates, 1):
        day_data = df[df["date"] == d].copy()

        if anomaly_rate > 0:
            n_records = len(day_data)
            mask = np.random.rand(n_records) < anomaly_rate
            n_anomalies = mask.sum()
            if n_anomalies > 0:
                noise_scale = day_data.loc[mask, "sales"].std()
                if pd.isna(noise_scale) or noise_scale == 0:
                    noise_scale = 10.0
                noise = np.random.normal(0, noise_scale, size=n_anomalies)
                day_data.loc[mask, "sales"] = np.maximum(
                    0, day_data.loc[mask, "sales"].values + noise
                )

        date_str = pd.to_datetime(d).strftime("%Y-%m-%d")
        total_sales = day_data["sales"].sum()
        logger.info(
            f"[{i}/{len(dates)}] {date_str} -- "
            f"{len(day_data):,} records, total_sales={total_sales:,.0f}"
        )
        time.sleep(delay)

    logger.success("Simulation complete.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay historical demand data as a live stream"
    )
    parser.add_argument("--stores", type=int, nargs="+", default=None)
    parser.add_argument("--families", type=str, nargs="+", default=None)
    parser.add_argument("--anomaly-rate", type=float, default=0.0)
    parser.add_argument("--delay", type=float, default=1.0)
    parser.add_argument("--max-days", type=int, default=None)
    args = parser.parse_args()

    run_simulator(
        stores=args.stores,
        families=args.families,
        anomaly_rate=args.anomaly_rate,
        delay=args.delay,
        max_days=args.max_days,
    )


if __name__ == "__main__":
    main()
