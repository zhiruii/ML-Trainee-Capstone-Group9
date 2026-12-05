"""Add the next-21-trading-day target and save stock features with their target."""

import argparse
from pathlib import Path

import pandas as pd

from features import build_features


PROJECT_DIR = Path(__file__).resolve().parent


def add_target(features: pd.DataFrame) -> pd.DataFrame:
    """Expect build_features() output, sorted by ticker and trading date."""
    result = features.copy()
    # RV at t+21 covers returns t+1 through t+21: the future answer for date t.
    result["target"] = result.groupby("ticker")["rv_21"].shift(-21)
    return result


# Start here: load cleaned prices, calculate features, then add the target.
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Cleaned folder, e.g. data/cleaned/2026-12-03")
    args = parser.parse_args()

    cleaned = pd.read_parquet(args.snapshot / "prices.parquet")
    features = build_features(cleaned)
    result = add_target(features)

    output_dir = PROJECT_DIR / "data" / "processed" / args.snapshot.name
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "features_and_target.parquet"
    result.to_parquet(output_path, index=False)
    print(f"Features and target: {output_path} ({len(result)} rows)")
