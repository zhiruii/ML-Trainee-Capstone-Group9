"""Retrain the deployed models with the training windows chosen by the window study.

1. Adds the window study's best walk-forward forecasts to the test-period comparison
   (XGBoost trained on data since 2008, pooled HAR on data since 2000; refitted every January),
   so they compete in models.analysis, the backtests and the prediction market.
2. Trains the production XGBoost and HAR on every row whose target has already ended, using the same
   windows and the tuned XGBoost settings, and saves them to data/models/<snapshot>/ for pipeline.daily.

    python -m models.production data/processed/2026-12-10
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from models.analysis import fit_fixed, saved_settings
from models.har import FEATURES as HAR_FEATURES, fit_har
from models.window_study import TUNED_MODEL, FEATURES as XGB_FEATURES

PROJECT_DIR = Path(__file__).resolve().parents[1]
EXCLUDED = "Y92.SI"
XGB_START = pd.Timestamp("2008-01-01")  # window study: best XGBoost window
HAR_START = pd.Timestamp("2000-01-01")  # window study and S&P 500 study: best HAR window
TEST_DIR = PROJECT_DIR / "data" / "predictions" / "2026-12-05" / "test"


def add_walk_forward_agents(snapshot: str) -> None:
    study = pd.read_parquet(PROJECT_DIR / "data" / "predictions" / snapshot / "window_study.parquet")
    picks = {"walkforward_xgboost_best": ("xgboost", "since_2008"), "walkforward_har_best": ("har", "since_2000")}
    for name, (model, window) in picks.items():
        rows = study.loc[study["model"].eq(model) & study["window"].eq(window) & study["year"].ge(2025)]
        rows = rows.assign(split="test", model=name)[["date", "ticker", "split", "target", "model", "prediction"]]
        rows.to_parquet(TEST_DIR / f"{name}.parquet", index=False)
        print(f"{name}: {len(rows)} test forecasts")


def train_production(panel: pd.DataFrame, snapshot: str) -> Path:
    stocks = panel.loc[panel["ticker"].ne(EXCLUDED)].sort_values(["ticker", "date"]).copy()
    stocks["target_end"] = stocks.groupby("ticker")["date"].shift(-21)
    rows = stocks.loc[np.isfinite(stocks[HAR_FEATURES]).all(axis=1) & np.isfinite(stocks["target"])
                      & stocks["target"].gt(0) & stocks["target_end"].notna()]
    settings, rounds = saved_settings(TUNED_MODEL)
    xgb_rows = rows.loc[rows["date"] >= XGB_START]
    har_rows = rows.loc[rows["date"] >= HAR_START]
    booster = fit_fixed(xgb_rows, XGB_FEATURES, settings, rounds)
    har = fit_har(har_rows)

    out = PROJECT_DIR / "data" / "models" / snapshot
    out.mkdir(parents=True, exist_ok=True)
    booster.save_model(out / "xgboost.json")
    joblib.dump(har, out / "har.joblib")
    info = {
        "xgboost": {**settings, "rounds": rounds, "train_start": str(XGB_START.date()),
                    "train_rows": len(xgb_rows), "last_target_end": str(xgb_rows["target_end"].max().date())},
        "har": {"train_start": str(HAR_START.date()), "train_rows": len(har_rows),
                "coefficients": dict(zip(HAR_FEATURES, map(float, har.coef_))), "intercept": float(har.intercept_)},
        "_note": "Production models: windows chosen by models.window_study; tuned settings from 2026-12-05.",
    }
    (out / "xgboost_settings.json").write_text(json.dumps({"xgboost": {**settings}}, indent=2))
    (out / "production.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    add_walk_forward_agents(args.snapshot.name)
    train_production(pd.read_parquet(args.snapshot / "panel.parquet"), args.snapshot.name)
