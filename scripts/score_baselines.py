"""Score baseline demand forecasting models on the 28-day test split."""

from pathlib import Path

import pandas as pd

from app.forecasting.baselines import evaluate_baselines
from app.forecasting.features import build_features, time_split

PARQUET_PATH = Path("data/processed/sales_daily.parquet")
SAMPLE_PATH = Path("data/sample/sales_daily_sample.csv")


def load_sales() -> pd.DataFrame:
    if PARQUET_PATH.exists():
        print(f"Loading full dataset: {PARQUET_PATH}")
        return pd.read_parquet(PARQUET_PATH)
    print(f"Parquet not found; loading sample: {SAMPLE_PATH}")
    return pd.read_csv(SAMPLE_PATH)


def main() -> None:
    raw = load_sales()
    featured = build_features(raw)
    train, val, test = time_split(featured, val_days=28, test_days=28)

    print(
        f"Split sizes -> train: {len(train)} | val: {len(val)} | test: {len(test)}"
    )
    print(
        f"Test window -> {test['date'].min().date()} to {test['date'].max().date()}"
    )

    results = evaluate_baselines(test)
    print("\nBaseline Results (28-day test set):")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()