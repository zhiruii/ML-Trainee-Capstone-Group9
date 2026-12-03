"""Check a raw snapshot and save flagged prices without filling missing values."""

import argparse
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
PRICE_FIELDS = ["open", "high", "low", "close"]


# Start at the command-line block at the bottom; it calls clean_snapshot().
def clean_snapshot(raw_dir: Path, output_root: Path, report_path: Path) -> Path:
    """Load saved prices, clean them, and write the results."""
    prices = pd.read_parquet(raw_dir / "prices.parquet")
    dates = pd.to_datetime(prices["date"])
    sessions = {}
    for market, calendar_name in [("SG", "XSES"), ("US", "XNYS")]:
        calendar = xcals.get_calendar(calendar_name, start=dates.min(), end=dates.max())
        sessions[market] = calendar.sessions.tz_localize(None)

    vix_history = pd.read_csv(raw_dir / "vix_history.csv")
    vix_dates = pd.to_datetime(vix_history["DATE"], format="%m/%d/%Y", errors="raise")
    if vix_dates.empty or vix_dates.isna().any():
        raise ValueError("Cboe history must contain nonmissing dates")
    sessions["VIX"] = pd.DatetimeIndex(vix_dates)

    cleaned, issues = clean_prices(prices, sessions)

    output_dir = output_root / raw_dir.name
    output_dir.mkdir(parents=True, exist_ok=True)
    cleaned.to_parquet(output_dir / "prices.parquet", index=False)
    issues.to_csv(output_dir / "issues.csv", index=False)
    write_report(cleaned, issues, raw_dir, report_path)

    print(f"Cleaned prices: {output_dir / 'prices.parquet'} ({len(cleaned)} rows)")
    print(f"Issue log: {output_dir / 'issues.csv'} ({len(issues)} findings)")
    print(f"Report: {report_path}")
    return output_dir


def clean_prices(prices: pd.DataFrame, sessions: dict) -> tuple:
    """Check dates and prices; return a flagged price table and an issue table."""
    # 1. Make a working copy with the expected columns and data types.
    required = ["date", "ticker", *PRICE_FIELDS, "volume"]
    if prices.empty or not set(required).issubset(prices.columns):
        raise ValueError(f"Expected a nonempty table with columns {required}")
    data = prices[required].copy()
    data["date"] = pd.to_datetime(data["date"], errors="raise")
    if data[["date", "ticker"]].isna().any().any():
        raise ValueError("Dates and tickers must not be missing")
    for field in [*PRICE_FIELDS, "volume"]:
        data[field] = pd.to_numeric(data[field], errors="raise")

    # 2. Process one ticker at a time using its market's trading dates.
    issues = []
    tables = []
    for ticker, ticker_prices in data.groupby("ticker", sort=True):
        if ticker == "^VIX":
            market_calendar = sessions["VIX"]
        elif ticker == "^GSPC":
            market_calendar = sessions["US"]
        else:
            market_calendar = sessions["SG"]
        trading_dates = market_calendar[
            (market_calendar >= ticker_prices.date.min())
            & (market_calendar <= ticker_prices.date.max())
        ]

        # 3. Keep one identical copy; drop all rows for a date with conflicting values.
        duplicates = ticker_prices.duplicated(keep="first")
        for row in ticker_prices.loc[duplicates].itertuples():
            issues.append((row.date, ticker, "duplicate_row", "Identical duplicate removed"))
        ticker_prices = ticker_prices.drop_duplicates()
        conflicts = ticker_prices.duplicated("date", keep=False)
        for day in ticker_prices.loc[conflicts, "date"].drop_duplicates():
            issues.append((day, ticker, "conflicting_duplicates", "All conflicting observations dropped"))
        ticker_prices = ticker_prices.loc[~conflicts]

        # Add empty rows for absent trading dates, including dates removed above.
        ticker_prices = ticker_prices.set_index("date").sort_index()
        aligned_prices = ticker_prices.reindex(ticker_prices.index.union(trading_dates).sort_values())
        aligned_prices.index.name = "date"
        aligned_prices["ticker"] = ticker
        aligned_prices["is_observed"] = aligned_prices.index.isin(ticker_prices.index)
        aligned_prices["is_session"] = aligned_prices.index.isin(trading_dates)

        # Write one issue record for each matching date.
        def record_issue(affected_rows, issue_name, explanation):
            for day in aligned_prices.index[affected_rows]:
                issues.append((day, ticker, issue_name, explanation))

        record_issue(~aligned_prices.is_observed, "missing_session", "Added an empty row; no price filling")
        record_issue(~aligned_prices.is_session, "calendar_mismatch", "Outside reference trading dates; retained for review")

        # 4. Replace impossible numeric values with missing values.
        for field in PRICE_FIELDS:
            bad = aligned_prices[field].notna() & (~np.isfinite(aligned_prices[field]) | aligned_prices[field].le(0))
            record_issue(bad, "invalid_price", f"{field}: nonpositive or infinite value set to missing")
            aligned_prices.loc[bad, field] = np.nan
        bad_volume = aligned_prices.volume.notna() & (~np.isfinite(aligned_prices.volume) | aligned_prices.volume.lt(0))
        record_issue(bad_volume, "invalid_volume", "Negative or infinite volume set to missing")
        aligned_prices.loc[bad_volume, "volume"] = np.nan
        record_issue(aligned_prices.is_observed & aligned_prices[PRICE_FIELDS].isna().any(axis=1),
             "missing_price", "Missing OHLC fields; no price filling")

        session_ok = aligned_prices.is_session
        aligned_prices["valid_close"] = aligned_prices.close.notna() & session_ok
        aligned_prices["valid_volume"] = aligned_prices.volume.notna() & session_ok

        tables.append(aligned_prices.reset_index())

    # Combine all tickers and return the two output tables.
    cleaned = pd.concat(tables, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    columns = ["date", "ticker", "issue", "detail"]
    issue_table = pd.DataFrame(issues, columns=columns).sort_values(["ticker", "date", "issue"])
    return cleaned, issue_table.reset_index(drop=True)


def write_report(cleaned, issues, raw_dir, report_path):
    """Summarise cleaning decisions, row counts, and issues."""
    issue_explanations = {
        "duplicate_row": "Exact repeat removed; one copy kept.",
        "conflicting_duplicates": "Same ticker/date with different values; all competing rows dropped.",
        "missing_session": "Expected trading day had no retained row; added an empty row.",
        "calendar_mismatch": "Date outside reference dates; retained, but marked unusable.",
        "invalid_price": "Zero, negative, or infinite price replaced with missing.",
        "invalid_volume": "Negative or infinite volume replaced with missing.",
        "missing_price": "Retained source row has missing OHLC values; left missing.",
    }
    lines = ["# Data quality", "", f"Snapshot: `{raw_dir.name}`", "",
             "## Cleaning decisions", "",
             "- Keep one copy of exact duplicates. Drop all conflicting rows for the same ticker and date.",
             "- Add empty rows for missing trading sessions. Do not fill missing prices.",
             "- Replace zero, negative, or infinite prices and negative/infinite volumes with missing. Keep zero volume.",
             "- valid_volume is true when volume is present, finite, nonnegative, and on a reference date. It is independent of valid_close.",
             "- Keep dates outside the reference dates, but mark them unusable. VIX uses dates published in Cboe's saved history.",
             "", "## Data coverage", "",
             "| Ticker | Rows | Usable closes |", "|---|---:|---:|"]
    for ticker, group in cleaned.groupby("ticker", sort=True):
        lines.append(f"| {ticker} | {len(group)} | {group.valid_close.sum()} |")
    lines += ["", "## Issues", "", "| Issue | Count | Explanation |", "|---|---:|---|"]
    for issue, count in issues.issue.value_counts().items():
        lines.append(f"| {issue} | {count} | {issue_explanations[issue]} |")
    lines += ["", "Check valid_close for closes and valid_volume for volume. Review issues.csv before modelling. Raw files are unchanged.",
              "Issue counts can overlap. VIX date matching does not verify Yahoo's prices against Cboe's prices."]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Raw snapshot folder, e.g. data/raw/<snapshot-id>")
    args = parser.parse_args()
    clean_snapshot(args.snapshot.resolve(), PROJECT_DIR / "data" / "cleaned",
                   PROJECT_DIR / "data" / "reports" / "data_quality.md")
