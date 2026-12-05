"""Label stock rows by time period, excluding targets that cross split boundaries."""

import argparse
from pathlib import Path

import pandas as pd


VALIDATION_START = pd.Timestamp("2023-01-01")
TEST_START = pd.Timestamp("2025-01-01")


def add_splits(features: pd.DataFrame) -> pd.DataFrame:
    """Use the full session table, before filtering missing features or targets."""
    result = features.sort_values(["ticker", "date"]).reset_index(drop=True).copy()
    # Count actual stock sessions, including missing-price placeholders.
    target_end = result.groupby("ticker")["date"].shift(-21)
    date = result["date"]

    result["split"] = "train"
    result.loc[date >= VALIDATION_START, "split"] = "validation"
    result.loc[date >= TEST_START, "split"] = "test"

    # A target ending in the following period would leak that period's outcomes.
    crosses_validation = (date < VALIDATION_START) & (target_end >= VALIDATION_START)
    crosses_test = (date >= VALIDATION_START) & (date < TEST_START) & (target_end >= TEST_START)
    result.loc[crosses_validation | crosses_test, "split"] = "gap"
    result.loc[result["target"].isna(), "split"] = "no_target"
    return result


# Start here: label the existing feature table and save a separate modelling panel.
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Processed folder, e.g. data/processed/2026-12-05")
    args = parser.parse_args()

    features = pd.read_parquet(args.snapshot / "features_and_target.parquet")
    result = add_splits(features)
    output_path = args.snapshot / "panel.parquet"
    result.to_parquet(output_path, index=False)
    print(f"Labelled panel: {output_path} ({len(result)} rows)")
    print(result["split"].value_counts().to_string())
