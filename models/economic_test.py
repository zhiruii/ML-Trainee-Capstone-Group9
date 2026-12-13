"""Compare fixed stock-and-cash rules using saved test forecasts."""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.dates
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from models.xgb_report import COLOURS, DARK, NAMES, STYLE, markdown_table


PROJECT_DIR = Path(__file__).resolve().parents[1]
VOLATILITY_REFERENCE = 18.28
STARTING_CASH_PER_STOCK = 1000.0


def simulate_strategy(prices: pd.DataFrame, forecasts: pd.DataFrame | None) -> pd.Series:
    """Return daily total account values; None means buy once and hold."""
    opening = prices.pivot(index="date", columns="ticker", values="open").sort_index()
    closing = prices.pivot(index="date", columns="ticker", values="close").reindex_like(opening)
    opening = opening.where(np.isfinite(opening) & opening.gt(0))
    closing = closing.where(np.isfinite(closing) & closing.gt(0))

    if forecasts is None:
        weights = pd.DataFrame(1.0, index=opening.index, columns=opening.columns)
    else:
        predictions = forecasts.pivot(index="date", columns="ticker", values="prediction")
        predictions = predictions.reindex(index=opening.index, columns=opening.columns)
        predictions = predictions.where(np.isfinite(predictions) & predictions.gt(0))
        weights = (VOLATILITY_REFERENCE / predictions).clip(upper=1)

    # Only yesterday's or an older forecast may determine today's opening trade.
    weights = weights.shift(1)
    shares = pd.Series(0.0, index=opening.columns)
    cash = pd.Series(STARTING_CASH_PER_STOCK, index=opening.columns)
    last_price = pd.Series(np.nan, index=opening.columns)
    values = []
    for day in opening.index:
        open_today = opening.loc[day]
        desired_weight = weights.loc[day]
        can_trade = open_today.notna() & desired_weight.notna()
        if forecasts is None:
            # Buy-and-hold enters once per stock, at its first available opening.
            can_trade &= shares.eq(0)

        pot_value = cash.loc[can_trade] + shares.loc[can_trade] * open_today.loc[can_trade]
        invested = pot_value * desired_weight.loc[can_trade]
        shares.loc[can_trade] = invested / open_today.loc[can_trade]
        cash.loc[can_trade] = pot_value - invested

        # Missing prices cannot trigger trades; value holdings at the last known price.
        last_price = closing.loc[day].combine_first(open_today).combine_first(last_price)
        values.append(float((cash + shares * last_price.fillna(0)).sum()))

    return pd.Series(values, index=opening.index, name="account_value")


def summarise_performance(account_values: pd.Series) -> pd.Series:
    """Return profit, worst peak-to-trough loss, and percentage of winning days."""
    daily_returns = account_values.pct_change(fill_method=None).dropna()
    drawdowns = 1 - account_values / account_values.cummax()
    return pd.Series({
        "Total return (%)": 100 * (account_values.iloc[-1] / account_values.iloc[0] - 1),
        "Maximum drawdown (%)": 100 * drawdowns.max(),
        # Ignore tiny floating-point differences when deciding whether a day won.
        "Profitable days (%)": 100 * (daily_returns > 1e-12).mean(),
    })


def run_economic_test(snapshot: Path) -> Path:
    """Simulate test forecasts, print scores, and save one report and graph."""
    panel = pd.read_parquet(snapshot / "panel.parquet")
    prediction_dir = PROJECT_DIR / "data" / "predictions" / snapshot.name / "test"
    report_path = PROJECT_DIR / "data" / "reports" / "economic_test.md"
    figure_dir = report_path.with_suffix("")
    with matplotlib.rc_context(STYLE):
        figure = Figure(figsize=(7.2, 3.6))
        axis = figure.subplots()
    lines = [
        "# Economic comparison of volatility forecasts", "",
        f"Snapshot: `{snapshot.name}`. Fixed annual volatility reference: {VOLATILITY_REFERENCE}%.", "",
        "All five models use the same rule: start with $1,000 per stock and invest "
        f"min(100%, {VOLATILITY_REFERENCE} / predicted volatility) at the next session's open. "
        "Keep the rest as cash for that stock. No trading fees or cash interest. "
        "Buy-and-hold invests once and holds.", "",
        "Metrics: total return, maximum drawdown (largest fall from a peak), "
        "and profitable days (percentage of days with gains).", "",
        "Follow-up simulation using the previously inspected test period; no retraining.", "",
    ]
    forecasts = {}
    for name in NAMES:
        forecasts[name] = pd.read_parquet(prediction_dir / f"{name}.parquet")
        if not forecasts[name]["split"].eq("test").all():
            raise ValueError(f"{name} contains forecasts outside the test split")

    # Use one calendar and stock universe for all models; do not filter by targets.
    dates = forecasts["har"]["date"]
    tickers = sorted(forecasts["har"]["ticker"].unique())
    prices = panel.loc[
        panel["ticker"].isin(tickers) & panel["is_session"]
        & panel["date"].between(dates.min(), dates.max()),
        ["date", "ticker", "open", "close"],
    ].copy()
    if prices.empty:
        raise ValueError("No prices available for the test period")

    scores = {}
    for name, label in NAMES.items():
        account_values = simulate_strategy(prices, forecasts[name])
        scores[label] = summarise_performance(account_values)
        axis.plot(account_values.index, account_values, label=label, color=COLOURS[name], linewidth=1.2)

    # Compare the five models with buying the stocks once and holding them.
    account_values = simulate_strategy(prices, None)
    scores["Buy and hold"] = summarise_performance(account_values)
    axis.plot(account_values.index, account_values, label="Buy and hold", color=DARK, linewidth=1.4,
              linestyle="--")
    scores = pd.DataFrame(scores).T
    print(scores.round(3).to_string())
    lines += [
        "## Test results", "",
        f"{len(tickers)} stocks, {prices['date'].nunique()} sessions, "
        f"{dates.min():%d %b %Y} to {dates.max():%d %b %Y}.", "",
    ]
    lines += markdown_table(["Strategy"] + list(scores.columns), [
        [label] + [f"{value:.3f}" for value in row] for label, row in scores.iterrows()
    ])
    with matplotlib.rc_context(STYLE):
        axis.set(title="Account value under the daily rule, test period", ylabel="Account value ($)")
        axis.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
        axis.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=(1, 4, 7, 10)))
        axis.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))
        axis.set_xlim(account_values.index.min(), account_values.index.max())
        axis.grid(axis="y")
        axis.legend(loc="upper left", ncol=2)
        figure.tight_layout()
        figure_dir.mkdir(parents=True, exist_ok=True)
        figure.savefig(figure_dir / "account_value.png", dpi=200)
    lines += ["## Account values", "", "![Account values](economic_test/account_value.png)", ""]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Processed folder, e.g. data/processed/2026-12-05")
    args = parser.parse_args()
    print(f"\nEconomic report: {run_economic_test(args.snapshot)}")
