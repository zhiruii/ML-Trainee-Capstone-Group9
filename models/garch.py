"""Fit GARCH(1,1) per stock and save validation volatility forecasts."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from arch import arch_model

from splits import TEST_START, VALIDATION_START


PROJECT_DIR = Path(__file__).resolve().parents[1]


def latest_training_section(stock: pd.DataFrame) -> pd.DataFrame:
    """Return the latest uninterrupted returns before validation starts."""
    training = stock.loc[stock["date"] < VALIDATION_START]
    missing = np.flatnonzero(~np.isfinite(training["daily_return"]))
    if len(missing):
        training = training.iloc[missing[-1] + 1:]
    return training


def fit_garch(training: pd.DataFrame):
    """Fit one zero-mean GARCH(1,1); scale returns to percentages for fitting."""
    returns = 100 * training["daily_return"]
    model = arch_model(returns, mean="Zero", vol="GARCH", p=1, q=1,
                       dist="normal", rescale=False)
    fitted = model.fit(disp="off")
    if fitted.convergence_flag != 0:
        raise RuntimeError("GARCH fitting did not converge")
    return fitted


def predict_garch(validation: pd.DataFrame, fitted) -> np.ndarray:
    """Forecast 21 sessions; keep missing-return forecasts missing and advance state."""
    omega = fitted.params["omega"]
    alpha = fitted.params["alpha[1]"]
    beta = fitted.params["beta[1]"]
    variance = float(fitted.conditional_volatility.iloc[-1] ** 2)
    previous_squared_return = float(fitted.resid.iloc[-1]) ** 2

    predictions = []
    for daily_return in validation["daily_return"]:
        # Advance to today's variance, then observe today's percentage return.
        variance = omega + alpha * previous_squared_return + beta * variance
        if not np.isfinite(daily_return):
            # Approximate the unknown squared shock by its expected variance.
            previous_squared_return = variance
            predictions.append(np.nan)
            continue
        previous_squared_return = (100 * daily_return) ** 2
        next_variance = omega + alpha * previous_squared_return + beta * variance

        # Forecast t+1 through t+21. Future squared shocks equal expected variance.
        total_variance = 0.0
        for _ in range(21):
            total_variance += next_variance
            next_variance = omega + (alpha + beta) * next_variance

        # Returns were scaled by 100, so this is already in annualised percent.
        predictions.append(np.sqrt((252 / 21) * total_variance))
    return np.asarray(predictions)


# Start here: use the full panel so return gaps and session order remain visible.
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Processed folder, e.g. data/processed/2026-12-05")
    args = parser.parse_args()

    panel = pd.read_parquet(args.snapshot / "panel.parquet")
    stocks = panel.loc[panel["ticker"].ne("Y92.SI") & (panel["date"] < TEST_START)]
    tables = []
    garch_models = {}
    for ticker, stock in stocks.groupby("ticker", sort=True):
        stock = stock.sort_values("date")
        training = latest_training_section(stock)
        validation = stock.loc[stock["date"] >= VALIDATION_START]
        fitted = fit_garch(training)
        garch_models[ticker] = fitted

        result = validation[["date", "ticker", "split", "target"]].copy()
        result["model"] = "garch_1_1"
        result["prediction"] = predict_garch(validation, fitted)
        result = result.loc[result["split"].eq("validation") & np.isfinite(result["target"])]
        tables.append(result)
        print(f"{ticker}: {len(training)} training returns; {len(result)} validation rows")

    predictions = pd.concat(tables, ignore_index=True)
    model_dir = PROJECT_DIR / "data" / "models" / args.snapshot.name
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(garch_models, model_dir / "garch.joblib")

    output_dir = PROJECT_DIR / "data" / "predictions" / args.snapshot.name
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "garch.parquet"
    predictions.to_parquet(output_path, index=False)
    print(f"Predictions: {output_path} ({len(predictions)} rows)")
