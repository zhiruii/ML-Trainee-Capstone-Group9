"""Fit pooled XGBoost models on training rows and save validation forecasts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from evaluate import evaluate_qlike


PROJECT_DIR = Path(__file__).resolve().parents[1]

HAR_FEATURES = ["rv_1", "rv_5", "rv_21"]
STOCK_FEATURES = HAR_FEATURES + ["rv_63", "range_vol_21", "down_vol_21", "ret_5", "ret_21",
                                 "drawdown_252", "vol_ratio_21"]
STI_FEATURES = ["sti_rv_5", "sti_rv_21", "sti_drawdown_252"]
US_FEATURES = ["vix", "fear_premium", "spx_ret_1"]
FEATURE_GROUPS = {"stock": STOCK_FEATURES, "sti": STI_FEATURES, "us": US_FEATURES}

# Each model adds one feature group, so we can see what the STI and the US data add.
MODELS = {
    "xgboost_stock": STOCK_FEATURES,
    "xgboost_stock_sti": STOCK_FEATURES + STI_FEATURES,
    "xgboost": STOCK_FEATURES + STI_FEATURES + US_FEATURES,
}
MAIN_MODEL = "xgboost"

# reg:gamma fitted to the squared target has the same loss as QLIKE.
PARAMS = {
    "objective": "reg:gamma",
    "eval_metric": "gamma-deviance",
    "learning_rate": 0.03,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "seed": 42,
}
# Shallow trees and a small search: overlapping 21-day targets and correlated
# stocks give far fewer independent samples than rows.
GRID = [{"max_depth": depth, "min_child_weight": weight} for depth in (2, 3, 4) for weight in (20, 100)]
MAX_ROUNDS = 3000
EARLY_STOPPING_ROUNDS = 200


def model_rows(panel: pd.DataFrame) -> tuple:
    """Return training and validation rows, using the same rows as pooled HAR."""
    # Keep Thai Beverage out of modelling while its adjusted prices are unresolved.
    rows = panel.loc[panel["split"].isin(["train", "validation"]) & panel["ticker"].ne("Y92.SI")]
    rows = rows.loc[np.isfinite(rows[HAR_FEATURES + ["target"]]).all(axis=1) & (rows["target"] > 0)]
    return rows.loc[rows["split"].eq("train")], rows.loc[rows["split"].eq("validation")]


def fit_xgboost(training: pd.DataFrame, validation: pd.DataFrame, features: list) -> tuple:
    """Fit one model per grid setting and keep the one with the lowest validation QLIKE."""
    train_data = xgb.DMatrix(training[features], label=training["target"] ** 2)
    valid_data = xgb.DMatrix(validation[features], label=validation["target"] ** 2)

    best_qlike, best_settings, best_model = np.inf, None, None
    for settings in GRID:
        model = xgb.train({**PARAMS, **settings}, train_data, num_boost_round=MAX_ROUNDS,
                          evals=[(valid_data, "validation")], early_stopping_rounds=EARLY_STOPPING_ROUNDS,
                          verbose_eval=False)
        model = model[: model.best_iteration + 1]  # drop the trees added after the best round
        qlike, _ = evaluate_qlike(validation.assign(prediction=predict_xgboost(model, validation)))
        if qlike < best_qlike:
            best_qlike, best_settings, best_model = qlike, settings, model
    return best_qlike, best_settings, best_model


def predict_xgboost(model: xgb.Booster, rows: pd.DataFrame) -> np.ndarray:
    """Return forecasts in annualised volatility percent (the square root of the predicted variance)."""
    variance = model.predict(xgb.DMatrix(rows[model.feature_names]))
    return np.sqrt(variance.astype(float))


# Start here: fit each model, save its validation forecasts, and keep the main model for deployment.
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Processed folder, e.g. data/processed/2026-12-05")
    args = parser.parse_args()

    panel = pd.read_parquet(args.snapshot / "panel.parquet")
    training, validation = model_rows(panel)
    print(f"Training: {len(training)} rows; validation: {len(validation)} rows")

    output_dir = PROJECT_DIR / "data" / "predictions" / args.snapshot.name
    model_dir = PROJECT_DIR / "data" / "models" / args.snapshot.name
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    for name, features in MODELS.items():
        qlike, settings, model = fit_xgboost(training, validation, features)
        result = validation[["date", "ticker", "split", "target"]].copy()
        result["model"] = name
        result["prediction"] = predict_xgboost(model, validation)
        result.to_parquet(output_dir / f"{name}.parquet", index=False)
        if name == MAIN_MODEL:
            model.save_model(model_dir / "xgboost.json")
        else:
            model.save_model(model_dir / f"{name}.json")
        print(f"{name}: validation QLIKE {qlike:.4f}, {model.num_boosted_rounds()} trees, {settings}")

    print(f"Predictions: {output_dir}")
    print(f"Main model: {model_dir / 'xgboost.json'}")
