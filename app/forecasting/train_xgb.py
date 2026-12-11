"""Global quantile XGBoost forecasting model (P10, P50, P90)."""

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from app.forecasting.baselines import bias, mae, wape
from app.forecasting.features import FEATURE_COLS

QUANTILES = {"p10": 0.1, "p50": 0.5, "p90": 0.9}


def train_quantile_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    n_estimators: int = 300,
) -> dict[str, XGBRegressor]:
    """Train one global XGBoost regressor for each quantile (P10, P50, P90)."""
    x_train = train_df[FEATURE_COLS]
    y_train = train_df["units"]
    x_val = val_df[FEATURE_COLS]
    y_val = val_df["units"]

    models: dict[str, XGBRegressor] = {}
    for name, alpha in QUANTILES.items():
        model = XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=alpha,
            n_estimators=n_estimators,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            early_stopping_rounds=20,
        )
        model.fit(
            x_train,
            y_train,
            eval_set=[(x_val, y_val)],
            verbose=False,
        )
        models[name] = model

    return models


def predict_quantiles(
    models: dict[str, XGBRegressor], df: pd.DataFrame
) -> pd.DataFrame:
    """Predict P10, P50, P90 and enforce non-negative, non-crossing order."""
    x = df[FEATURE_COLS]
    raw = np.column_stack(
        [
            models["p10"].predict(x),
            models["p50"].predict(x),
            models["p90"].predict(x),
        ]
    )
    ordered = np.sort(np.clip(raw, 0.0, None), axis=1)

    out = df[["sku_id", "location_id", "date", "units"]].copy()
    out["p10"] = np.round(ordered[:, 0], 4)
    out["p50"] = np.round(ordered[:, 1], 4)
    out["p90"] = np.round(ordered[:, 2], 4)
    return out


def coverage_p10_p90(pred_df: pd.DataFrame) -> float:
    """Share of actual units falling inside [p10, p90] (target ~ 0.80)."""
    inside = (pred_df["units"] >= pred_df["p10"]) & (
        pred_df["units"] <= pred_df["p90"]
    )
    return float(inside.mean())


def evaluate_forecasts(
    pred_df: pd.DataFrame, products_df: pd.DataFrame | None = None
) -> tuple[dict[str, float], pd.DataFrame | None]:
    """Compute overall and optional per-category metrics."""
    overall = {
        "mae": round(mae(pred_df["units"], pred_df["p50"]), 4),
        "wape": round(wape(pred_df["units"], pred_df["p50"]), 4),
        "bias": round(bias(pred_df["units"], pred_df["p50"]), 4),
        "coverage_p10_p90": round(coverage_p10_p90(pred_df), 4),
    }

    if products_df is None or "category" not in products_df.columns:
        return overall, None

    merged = pred_df.merge(products_df[["sku_id", "category"]], on="sku_id", how="left")
    rows = []
    for cat, grp in merged.groupby("category"):
        rows.append(
            {
                "category": cat,
                "mae": round(mae(grp["units"], grp["p50"]), 4),
                "wape": round(wape(grp["units"], grp["p50"]), 4),
                "bias": round(bias(grp["units"], grp["p50"]), 4),
                "coverage_p10_p90": round(coverage_p10_p90(grp), 4),
            }
        )
    return overall, pd.DataFrame(rows)