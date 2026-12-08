"""Load exported models and save test forecasts without fitting or tuning."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from models.garch import predict_garch
from models.har import FEATURES, predict_har
from models.xgb import MODELS, predict_xgboost
from splits import VALIDATION_START


PROJECT_DIR = Path(__file__).resolve().parents[1]


def prediction_table(rows: pd.DataFrame, predictions: np.ndarray, model: str) -> pd.DataFrame:
    """Return stock-date identifiers, actual targets, and one model's forecasts."""
    result = rows[["date", "ticker", "split", "target"]].copy()
    result["model"] = model
    result["prediction"] = predictions
    return result


def generate_test_forecasts(snapshot: Path) -> Path:
    """Use test features/returns for forecasting; never use targets to fit a model."""
    model_dir = PROJECT_DIR / "data" / "models" / snapshot.name
    panel = pd.read_parquet(snapshot / "panel.parquet")
    stocks = panel.loc[panel["ticker"].ne("Y92.SI")].sort_values(["ticker", "date"])
    test = stocks.loc[stocks["split"].eq("test")]
    # Match HAR input availability for the XGBoost comparison; retain missing market inputs.
    test = test.loc[np.isfinite(test[FEATURES]).all(axis=1)]

    har = joblib.load(model_dir / "har.joblib")
    tables = {"har": prediction_table(test, predict_har(test, har), "har_pooled")}
    for name in MODELS:
        model = xgb.Booster()
        model.load_model(model_dir / f"{name}.json")
        tables[name] = prediction_table(test, predict_xgboost(model, test), name)

    garch_models = joblib.load(model_dir / "garch.joblib")
    garch_tables = []
    for ticker, stock in stocks.groupby("ticker", sort=True):
        # Replay every post-training session, including validation and boundary gaps.
        later = stock.loc[stock["date"] >= VALIDATION_START]
        predictions = predict_garch(later, garch_models[ticker])
        result = prediction_table(later, predictions, "garch_1_1")
        garch_tables.append(result.loc[result["split"].eq("test")])
    tables["garch"] = pd.concat(garch_tables, ignore_index=True)

    output_dir = PROJECT_DIR / "data" / "predictions" / snapshot.name / "test"
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(output_dir / f"{name}.parquet", index=False)
        print(f"{name}: {len(table)} test rows")
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Processed folder, e.g. data/processed/2026-12-05")
    args = parser.parse_args()
    print(f"Test predictions: {generate_test_forecasts(args.snapshot)}")
