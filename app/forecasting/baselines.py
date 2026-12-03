"""Baseline forecasting models and accuracy metrics."""

import numpy as np
import pandas as pd


def mae(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(y_true - y_pred)))


def wape(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Weighted Absolute Percentage Error (safe when some days have 0 sales)."""
    denom = float(np.sum(np.abs(y_true)))
    if denom == 0.0:
        return 0.0
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def bias(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Forecast bias (> 0 means over-predicting, < 0 means under-predicting)."""
    denom = float(np.sum(y_true))
    if denom == 0.0:
        return 0.0
    return float(np.sum(y_pred - y_true) / denom)


def evaluate_baselines(test_df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate naive, 7-day seasonal naive, and 28-day moving average baselines."""
    y_true = test_df["units"]
    candidates = {
        "naive": test_df["lag_1"],
        "seasonal_naive_7d": test_df["lag_7"],
        "moving_avg_28d": test_df["roll_mean_28"],
    }

    rows = []
    for name, y_pred in candidates.items():
        rows.append(
            {
                "model": name,
                "mae": round(mae(y_true, y_pred), 4),
                "wape": round(wape(y_true, y_pred), 4),
                "bias": round(bias(y_true, y_pred), 4),
            }
        )

    return pd.DataFrame(rows)