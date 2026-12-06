"""Print QLIKE and RMSE for each baseline model's validation forecasts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error


def evaluate_qlike(predictions: pd.DataFrame) -> tuple[float, int]:
    """Return QLIKE and rows scored; requires positive, finite values."""
    rows = predictions.loc[predictions["split"].eq("validation")]
    values = rows[["target", "prediction"]]
    rows = rows.loc[np.isfinite(values).all(axis=1) & values.gt(0).all(axis=1)]
    # Squared volatility ratio = actual variance / predicted variance.
    variance_ratio = (rows["target"] / rows["prediction"]) ** 2
    qlike = (variance_ratio - np.log(variance_ratio) - 1).mean()
    return float(qlike), len(rows)


def evaluate_rmse(predictions: pd.DataFrame) -> tuple[float, int]:
    """Return RMSE and rows scored; zero and negative values are allowed."""
    rows = predictions.loc[predictions["split"].eq("validation")]
    rows = rows.loc[np.isfinite(rows[["target", "prediction"]]).all(axis=1)]
    if rows.empty:
        return float("nan"), 0
    rmse = root_mean_squared_error(rows["target"], rows["prediction"])
    return float(rmse), len(rows)


# Start here: score saved forecasts without retraining or evaluating test rows.
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Predictions folder, e.g. data/predictions/2026-12-05")
    args = parser.parse_args()

    har = pd.read_parquet(args.snapshot / "har.parquet")
    garch = pd.read_parquet(args.snapshot / "garch.parquet")
    models = {"HAR": har, "GARCH": garch}
    print("Validation performance (lower is better):")

    print("\nQLIKE:")
    for name, predictions in models.items():
        qlike, rows_scored = evaluate_qlike(predictions)
        print(f"{name}: {qlike:.6f} ({rows_scored} rows)")

    print("\nRMSE (volatility percentage points):")
    for name, predictions in models.items():
        rmse, rows_scored = evaluate_rmse(predictions)
        print(f"{name}: {rmse:.6f} ({rows_scored} rows)")
