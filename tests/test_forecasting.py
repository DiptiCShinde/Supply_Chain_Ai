"""Tests for chronological splitting, zero future leakage, and baselines."""

from pathlib import Path

import pandas as pd

from app.forecasting.baselines import evaluate_baselines
from app.forecasting.features import FEATURE_COLS, build_features, time_split
from app.forecasting.train_xgb import predict_quantiles, train_quantile_models

SAMPLE_PATH = Path("data/sample/sales_daily_sample.csv")


def load_sample() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_PATH)


def test_time_split_has_no_date_overlap():
    df = build_features(load_sample())
    train, val, test = time_split(df, val_days=28, test_days=28)

    assert len(train) > 0
    assert len(val) > 0
    assert len(test) > 0

    assert train["date"].max() < val["date"].min()
    assert val["date"].max() < test["date"].min()

    train_dates = set(train["date"])
    val_dates = set(val["date"])
    test_dates = set(test["date"])
    assert train_dates.isdisjoint(val_dates)
    assert val_dates.isdisjoint(test_dates)
    assert train_dates.isdisjoint(test_dates)


def test_no_future_leakage_in_features():
    df = load_sample()
    one_sku = df[
        (df["sku_id"] == df["sku_id"].iloc[0])
        & (df["location_id"] == df["location_id"].iloc[0])
    ].copy()

    before = build_features(one_sku)

    # Change ONLY the very last day's actual units; no feature should change
    one_sku = one_sku.sort_values("date").reset_index(drop=True)
    one_sku.loc[one_sku.index[-1], "units"] = 999999
    after = build_features(one_sku)

    pd.testing.assert_frame_equal(before[FEATURE_COLS], after[FEATURE_COLS])


def test_baselines_return_valid_metrics():
    df = build_features(load_sample())
    _, _, test = time_split(df, val_days=28, test_days=28)

    results = evaluate_baselines(test)
    assert list(results["model"]) == [
        "naive",
        "seasonal_naive_7d",
        "moving_avg_28d",
    ]
    assert (results["mae"] >= 0).all()
    assert (results["wape"] >= 0).all()

def test_quantile_training_produces_ordered_non_negative_forecasts():
    df = build_features(load_sample())
    train, val, test = time_split(df, val_days=28, test_days=28)

    models = train_quantile_models(train, val, n_estimators=10)
    preds = predict_quantiles(models, test)

    assert len(preds) == len(test)
    assert (preds["p10"] >= 0).all()
    assert (preds["p10"] <= preds["p50"]).all()
    assert (preds["p50"] <= preds["p90"]).all()