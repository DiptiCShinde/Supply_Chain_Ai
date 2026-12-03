"""Feature engineering and time-based splitting for demand forecasting."""

import pandas as pd

FEATURE_COLS = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "roll_mean_7",
    "roll_mean_28",
    "roll_std_28",
    "price",
    "snap",
    "is_event",
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
]

GROUP_COLS = ["sku_id", "location_id"]


def build_features(df: pd.DataFrame, dropna_lags: bool = True) -> pd.DataFrame:
    """Create lag, rolling, and calendar features from past sales only."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values([*GROUP_COLS, "date"]).reset_index(drop=True)

    grouped = out.groupby(GROUP_COLS, sort=False)["units"]

    # Lags (sales from 1, 7, 14, and 28 days ago)
    out["lag_1"] = grouped.shift(1)
    out["lag_7"] = grouped.shift(7)
    out["lag_14"] = grouped.shift(14)
    out["lag_28"] = grouped.shift(28)

    # Rolling stats shifted by 1 day so today's sales never leak into features
    out["roll_mean_7"] = grouped.transform(
        lambda s: s.shift(1).rolling(7, min_periods=7).mean()
    )
    out["roll_mean_28"] = grouped.transform(
        lambda s: s.shift(1).rolling(28, min_periods=28).mean()
    )
    out["roll_std_28"] = grouped.transform(
        lambda s: s.shift(1).rolling(28, min_periods=28).std()
    )

    # Calendar features
    out["day_of_week"] = out["date"].dt.dayofweek
    out["day_of_month"] = out["date"].dt.day
    out["month"] = out["date"].dt.month
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)

    if dropna_lags:
        out = out.dropna(subset=FEATURE_COLS).reset_index(drop=True)

    return out


def time_split(
    df: pd.DataFrame, val_days: int = 28, test_days: int = 28
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split data chronologically into train, validation, and test sets."""
    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])

    max_date = data["date"].max()
    test_cutoff = max_date - pd.Timedelta(days=test_days)
    val_cutoff = test_cutoff - pd.Timedelta(days=val_days)

    train = data[data["date"] <= val_cutoff].reset_index(drop=True)
    val = data[(data["date"] > val_cutoff) & (data["date"] <= test_cutoff)].reset_index(
        drop=True
    )
    test = data[data["date"] > test_cutoff].reset_index(drop=True)

    return train, val, test