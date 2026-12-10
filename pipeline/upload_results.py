"""Upload research results (test metrics, backtests, prediction market) to Supabase for the dashboard.

    python -m pipeline.upload_results data/processed/2026-12-05
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from models.analysis import ALL_MODELS, qlike_values
from pipeline.supabase_client import Supabase

PROJECT_DIR = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    db = Supabase()
    pred_dir = PROJECT_DIR / "data" / "predictions" / args.snapshot.name / "test"

    metrics = []
    for name, label in ALL_MODELS.items():
        f = pd.read_parquet(pred_dir / f"{name}.parquet")
        f = f.loc[np.isfinite(f[["target", "prediction"]]).all(axis=1) & f["target"].gt(0) & f["prediction"].gt(0)]
        metrics.append({"model": name, "label": label, "split": "test", "rows": len(f),
                        "qlike": float(qlike_values(f["target"], f["prediction"]).mean()),
                        "rmse": float(np.sqrt(((f["target"] - f["prediction"]) ** 2).mean()))})
    print("model_metrics:", db.upsert("model_metrics", metrics, on_conflict="model,split"))

    out = PROJECT_DIR / "engine" / "out"
    summary = pd.read_csv(out / "backtest_summary.csv")
    print("backtests:", db.upsert("backtests", summary.to_dict("records"), on_conflict="rule,strategy"))
    values = pd.read_csv(out / "backtest_values.csv")
    values = values.loc[values["rule"].isin(["proposal", "buy_and_hold"])]
    print("backtest_values:", db.upsert("backtest_values", values.to_dict("records"), on_conflict="rule,strategy,date"))
    agents = pd.read_csv(out / "market_agents.csv")
    print("market_agents:", db.upsert("market_agents", agents.to_dict("records"), on_conflict="model"))
