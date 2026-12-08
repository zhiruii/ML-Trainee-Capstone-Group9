"""Fit pooled HAR on training rows and save validation forecasts."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


PROJECT_DIR = Path(__file__).resolve().parents[1]
FEATURES = ["rv_1", "rv_5", "rv_21"]


def fit_har(training: pd.DataFrame) -> LinearRegression:
    """Fit and return one linear regression using complete training rows."""
    model = LinearRegression()
    model.fit(training[FEATURES], training["target"])
    return model


def predict_har(rows: pd.DataFrame, model: LinearRegression) -> np.ndarray:
    """Return annualised volatility percentages from complete feature rows."""
    predictions = model.predict(rows[FEATURES])
    # Volatility must be positive; floor nonpositive predictions for later scoring.
    return np.maximum(predictions, 1e-6)


# Start here: select training/validation rows, fit once, then save predictions.
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Processed folder, e.g. data/processed/2026-12-05")
    args = parser.parse_args()

    panel = pd.read_parquet(args.snapshot / "panel.parquet")
    # Keep Thai Beverage out of modelling while its adjusted prices are unresolved.
    rows = panel.loc[panel["split"].isin(["train", "validation"]) & panel["ticker"].ne("Y92.SI")]
    rows = rows.loc[np.isfinite(rows[FEATURES + ["target"]]).all(axis=1)]
    training = rows.loc[rows["split"].eq("train")]
    validation = rows.loc[rows["split"].eq("validation")]

    model = fit_har(training)
    model_dir = PROJECT_DIR / "data" / "models" / args.snapshot.name
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "har.joblib")

    result = validation[["date", "ticker", "split", "target"]].copy()
    result["model"] = "har_pooled"
    result["prediction"] = predict_har(validation, model)

    output_dir = PROJECT_DIR / "data" / "predictions" / args.snapshot.name
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "har.parquet"
    result.to_parquet(output_path, index=False)
    print(f"Training: {len(training)} rows; validation predictions: {len(result)} rows")
    print(f"HAR intercept: {model.intercept_}; coefficients (rv_1, rv_5, rv_21): {model.coef_}")
    print(f"Predictions: {output_path}")
