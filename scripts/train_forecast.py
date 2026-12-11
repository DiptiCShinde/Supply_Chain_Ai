"""Train quantile XGBoost model, compare against baselines, and save artifacts."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap

from app.forecasting.baselines import evaluate_baselines
from app.forecasting.features import FEATURE_COLS, build_features, time_split
from app.forecasting.train_xgb import (
    evaluate_forecasts,
    predict_quantiles,
    train_quantile_models,
)

PROC = Path("data/processed")
SAMPLE_PATH = Path("data/sample/sales_daily_sample.csv")
MODEL_DIR = Path("saved_models")
IMG_DIR = Path("docs/images")


def load_data() -> tuple[pd.DataFrame, pd.DataFrame | None]:
    sales_pq = PROC / "sales_daily.parquet"
    prod_pq = PROC / "products.parquet"
    if sales_pq.exists():
        sales = pd.read_parquet(sales_pq)
        products = pd.read_parquet(prod_pq) if prod_pq.exists() else None
        return sales, products
    return pd.read_csv(SAMPLE_PATH), None


def save_shap_chart(model, test_df: pd.DataFrame) -> None:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    sample = test_df[FEATURE_COLS].sample(
        min(500, len(test_df)), random_state=42
    )
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)

    plt.figure(figsize=(8, 5))
    shap.summary_plot(shap_values, sample, plot_type="bar", show=False)
    plt.title("XGBoost P50 Feature Importance (SHAP)")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "06_shap_importance.png", dpi=150)
    plt.close()


def main() -> None:
    sales, products = load_data()
    featured = build_features(sales)
    train, val, test = time_split(featured, val_days=28, test_days=28)

    baselines = evaluate_baselines(test)
    models = train_quantile_models(train, val)
    preds = predict_quantiles(models, test)
    overall, by_cat = evaluate_forecasts(preds, products)

    xgb_row = pd.DataFrame(
        [
            {
                "model": "xgboost_p50",
                "mae": overall["mae"],
                "wape": overall["wape"],
                "bias": overall["bias"],
            }
        ]
    )
    comparison = pd.concat([baselines, xgb_row], ignore_index=True)

    print("\n=== Baseline vs XGBoost (28-day Test Set) ===")
    print(comparison.to_string(index=False))
    print(f"\nP10-P90 Coverage: {overall['coverage_p10_p90']:.2%}")

    if by_cat is not None:
        print("\n=== XGBoost by Category ===")
        print(by_cat.to_string(index=False))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, MODEL_DIR / "xgb_quantiles.joblib")
    if PROC.exists():
        preds.to_parquet(PROC / "forecasts.parquet", index=False)
    save_shap_chart(models["p50"], test)
    print("\nSaved model, forecasts, and docs/images/06_shap_importance.png")


if __name__ == "__main__":
    main()