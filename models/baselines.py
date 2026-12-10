"""Proposal baselines 1-3 and 5: historical average, last month repeats, EWMA and per-stock HAR.

Saves validation forecasts to data/predictions/<snapshot>/ and test forecasts to .../test/,
in the same format as the other models. Every forecast uses data up to day t only.

    python -m models.baselines data/processed/2026-12-05
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from models.har import FEATURES as HAR_FEATURES


PROJECT_DIR = Path(__file__).resolve().parents[1]
EXCLUDED = "Y92.SI"
EWMA_LAMBDA = 0.94  # RiskMetrics default
MIN_PREDICTION = 1e-6
BASELINES = ["hist_avg", "last_month", "ewma", "har_stock"]


def ewma_volatility(returns: pd.Series, lam: float = EWMA_LAMBDA) -> pd.Series:
    """Annualised EWMA volatility (%) after each day's return; missing returns do not update it."""
    values = returns.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    finite = np.flatnonzero(np.isfinite(values))
    if len(finite) < 21:
        return pd.Series(out, index=returns.index)
    variance = np.mean(values[finite[:21]] ** 2)  # seed with the first 21 returns
    for i in range(finite[20] + 1, len(values)):
        if np.isfinite(values[i]):
            variance = lam * variance + (1 - lam) * values[i] ** 2
        out[i] = variance
    out[: finite[20] + 1] = np.nan
    return pd.Series(100 * np.sqrt(252 * out), index=returns.index)


def build_baselines(panel: pd.DataFrame) -> pd.DataFrame:
    """One row per stock-day with every baseline forecast."""
    stocks = panel.loc[panel["ticker"].ne(EXCLUDED)].sort_values(["ticker", "date"]).copy()
    stocks["ewma"] = stocks.groupby("ticker")["daily_return"].transform(ewma_volatility)
    stocks["last_month"] = stocks["rv_21"]

    train = stocks.loc[stocks["split"].eq("train")]
    # Long-run average in variance terms over the training period, as a volatility.
    long_run = train.groupby("ticker")["rv_21"].apply(lambda s: np.sqrt(np.nanmean(s ** 2)))
    stocks["hist_avg"] = stocks["ticker"].map(long_run)

    stocks["har_stock"] = np.nan
    complete = train.loc[np.isfinite(train[HAR_FEATURES + ["target"]]).all(axis=1)]
    for ticker, rows in complete.groupby("ticker"):
        model = LinearRegression().fit(rows[HAR_FEATURES], rows["target"])
        mask = stocks["ticker"].eq(ticker) & np.isfinite(stocks[HAR_FEATURES]).all(axis=1)
        stocks.loc[mask, "har_stock"] = model.predict(stocks.loc[mask, HAR_FEATURES])
    stocks[BASELINES] = stocks[BASELINES].clip(lower=MIN_PREDICTION)
    return stocks


def save(stocks: pd.DataFrame, snapshot: Path) -> None:
    out = PROJECT_DIR / "data" / "predictions" / snapshot.name
    (out / "test").mkdir(parents=True, exist_ok=True)
    # Same rows as the existing models: HAR inputs finite.
    rows = stocks.loc[np.isfinite(stocks[HAR_FEATURES]).all(axis=1)]
    for name in BASELINES:
        for split, folder in (("validation", out), ("test", out / "test")):
            table = rows.loc[rows["split"].eq(split), ["date", "ticker", "split", "target"]].copy()
            table["model"] = name
            table["prediction"] = rows.loc[table.index, name]
            table.to_parquet(folder / f"{name}.parquet", index=False)
        print(f"{name}: saved validation and test forecasts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    save(build_baselines(pd.read_parquet(args.snapshot / "panel.parquet")), args.snapshot)
