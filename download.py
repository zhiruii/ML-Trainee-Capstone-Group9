"""Download a dated raw-data snapshot. Run with: python download.py."""

import json
import platform
import time
from datetime import date, datetime, timedelta, timezone
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
import yfinance as yf


# Current 30 STI constituents, confirmed on 2026-12-05, plus market inputs.
TICKERS = [
    "D05.SI", "O39.SI", "U11.SI", "Z74.SI",
    "A17U.SI", "C38U.SI", "9CI.SI", "C09.SI", "D01.SI",
    "J69U.SI", "BUOU.SI", "G13.SI", "H78.SI", "J36.SI",
    "AJBU.SI", "BN4.SI", "ME8U.SI", "M44U.SI", "N2IU.SI",
    "S58.SI", "5E2.SI", "U96.SI", "C6L.SI", "S68.SI",
    "S63.SI", "Y92.SI", "U14.SI", "V03.SI", "F34.SI", "BS6.SI",
    "^STI", "^VIX", "^GSPC",
]
START_DATE = "2000-01-01"
MAX_ATTEMPTS = 3
RETRY_SECONDS = 2
RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"
SG_TIME = timezone(timedelta(hours=8))
VIX_HISTORY_URL = "https://cdn-api.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"


def download_vix_history(snapshot: Path) -> None:
    """Save Cboe's original CSV for use as the historical VIX date reference."""
    with urlopen(VIX_HISTORY_URL, timeout=20) as response:
        contents = response.read()
    history = pd.read_csv(BytesIO(contents))
    dates = pd.to_datetime(history["DATE"], format="%m/%d/%Y", errors="raise")
    if dates.empty or dates.isna().any():
        raise ValueError("Cboe history must contain nonmissing dates")
    (snapshot / "vix_history.csv").write_bytes(contents)


def download_snapshot(output_root: Path, end_date: str) -> Path:
    """Save daily adjusted prices before end_date (exclusive), without cleaning."""
    if date.fromisoformat(end_date) <= date.fromisoformat(START_DATE):
        raise ValueError("end_date must be after START_DATE")

    started = datetime.now(SG_TIME).date()
    snapshot = output_root / started.isoformat()
    snapshot.mkdir(parents=True, exist_ok=False)
    settings = {
        "start": START_DATE,
        "end": end_date,
        "interval": "1d",
        "auto_adjust": True,
        "actions": True,
        "repair": False,
        "keepna": True,
        "rounding": False,
        "timeout": 20,
    }
    info = {
        "started_at": started.isoformat(),
        "source": "Yahoo Finance via yfinance",
        "requested_tickers": list(TICKERS),
        "settings": settings,
        "end_date_is_exclusive": True,
        "max_attempts": MAX_ATTEMPTS,
        "versions": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("yfinance", "pandas", "pyarrow")},
        },
        "successful_tickers": [],
        "failed_tickers": {},
        "coverage": {},
    }
    price_tables = []
    action_tables = []
    price_fields = ["Open", "High", "Low", "Close", "Volume"]
    action_fields = ["Dividends", "Stock Splits"]

    for symbol in TICKERS:
        instrument = yf.Ticker(symbol)
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                history = instrument.history(**settings)
                if history is None or history.empty:
                    raise ValueError("No rows returned; check symbol, coverage, or connection")
                missing = set(price_fields) - set(history.columns)
                if missing:
                    raise ValueError(f"Missing price columns: {sorted(missing)}")
                break
            except Exception as error:
                print(f"{symbol}: attempt {attempt}/{MAX_ATTEMPTS} failed: {error}")
                if attempt == MAX_ATTEMPTS:
                    info["failed_tickers"][symbol] = str(error)
                else:
                    time.sleep(RETRY_SECONDS)

        if symbol in info["failed_tickers"]:
            continue

        # Keep the exchange-local session date: converting to UTC can shift it.
        history = history.copy()
        history.index = history.index.tz_localize(None)
        history.index.name = "date"
        prices = history[price_fields].reset_index()
        prices.insert(1, "ticker", symbol)
        prices.columns = ["date", "ticker", "open", "high", "low", "close", "volume"]
        price_tables.append(prices)

        # Index series may have no action columns. Preserve any supplied values.
        actions = history.reindex(columns=action_fields, fill_value=0)
        actions = actions.loc[actions.fillna(0).ne(0).any(axis=1)].reset_index()
        actions.insert(1, "ticker", symbol)
        actions.columns = ["date", "ticker", "dividends", "stock_splits"]
        action_tables.append(actions)

        info["successful_tickers"].append(symbol)
        info["coverage"][symbol] = {
            "rows": len(prices),
            "first_date": prices["date"].min().date().isoformat(),
            "last_date": prices["date"].max().date().isoformat(),
        }
        print(f"{symbol}: saved {len(prices)} rows")

    if price_tables:
        pd.concat(price_tables, ignore_index=True).to_parquet(snapshot / "prices.parquet", index=False)
        pd.concat(action_tables, ignore_index=True).to_parquet(snapshot / "actions.parquet", index=False)
        info["vix_history"] = {"source": VIX_HISTORY_URL, "status": "complete"}
        try:
            download_vix_history(snapshot)
        except Exception as error:
            info["vix_history"].update(status="failed", error=str(error))
            print(f"Cboe VIX history download failed: {error}")

    info["status"] = "complete" if not info["failed_tickers"] else "partial"
    if price_tables and info["vix_history"]["status"] == "failed":
        info["status"] = "partial"
    if not price_tables:
        info["status"] = "failed"
    info["finished_at"] = datetime.now(SG_TIME).date().isoformat()
    (snapshot / "download_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Snapshot ({info['status']}): {snapshot}")
    if not price_tables:
        raise RuntimeError(f"All downloads failed. See {snapshot / 'download_info.json'}")
    return snapshot


if __name__ == "__main__":
    # Conservatively exclude today, even after close, to avoid incomplete bars.
    end = datetime.now(SG_TIME).date().isoformat()
    saved = download_snapshot(RAW_DIR, end)
    details = json.loads((saved / "download_info.json").read_text(encoding="utf-8"))
    if details["status"] != "complete":
        raise SystemExit("Some downloads failed; review download_info.json before using this snapshot.")
