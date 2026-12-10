"""Download Binance prices and Hyperliquid funding, build crypto features and join them to the panel.

Crypto is used as an external factor for Singapore stock volatility, not as a prediction target.

    python crypto.py download                         # saves data/raw_crypto/YYYY-MM-DD/
    python crypto.py join data/processed/2026-12-05 data/raw_crypto/YYYY-MM-DD

`join` writes panel_crypto.parquet beside panel.parquet. Both APIs are public and need no keys.
"""

import argparse
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
BINANCE_URL = "https://api.binance.com/api/v3/klines"
HYPERLIQUID_URL = "https://api.hyperliquid.xyz/info"
BINANCE_SYMBOLS = {"BTCUSDT": "btc", "ETHUSDT": "eth"}
HYPERLIQUID_COINS = {"BTC": "btc", "ETH": "eth"}
CRYPTO_DAYS_PER_YEAR = 365  # crypto trades every calendar day
CRYPTO_FEATURES = ["btc_ret_1", "btc_rv_7", "btc_rv_21", "eth_rv_21", "crypto_rv_gap"]
FUNDING_FEATURES = ["btc_funding_7d", "eth_funding_7d"]


def _get_json(url: str, payload: dict | None = None, attempts: int = 5):
    data = None if payload is None else json.dumps(payload).encode()
    headers = {"Content-Type": "application/json", "User-Agent": "volatility-research-client"}
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response)
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * 2 ** attempt)


def download_binance(symbol: str, start: str = "2017-01-01") -> pd.DataFrame:
    """Daily UTC candles; `date` is the UTC day the candle covers."""
    start_ms = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    rows = []
    while True:
        query = f"{BINANCE_URL}?symbol={symbol}&interval=1d&limit=1000&startTime={start_ms}"
        batch = _get_json(query)
        if not batch:
            break
        rows += batch
        start_ms = batch[-1][0] + 86_400_000
        if len(batch) < 1000:
            break
    frame = pd.DataFrame(rows).iloc[:, :6]
    frame.columns = ["open_time", "open", "high", "low", "close", "volume"]
    frame["date"] = pd.to_datetime(frame["open_time"], unit="ms").dt.normalize()
    frame[["open", "high", "low", "close", "volume"]] = frame[["open", "high", "low", "close", "volume"]].astype(float)
    # Drop today's candle: it is still open.
    today = pd.Timestamp(datetime.now(timezone.utc).date())
    return frame.loc[frame["date"] < today].drop(columns="open_time").assign(symbol=symbol)


def download_hyperliquid_funding(coin: str) -> pd.DataFrame:
    """Hourly funding rates (available from May 2023), paginated 500 rows at a time."""
    start_ms, rows = 0, []
    while True:
        batch = _get_json(HYPERLIQUID_URL, {"type": "fundingHistory", "coin": coin, "startTime": start_ms})
        if not batch:
            break
        rows += batch
        start_ms = batch[-1]["time"] + 1
        time.sleep(0.5)  # stay under Hyperliquid's public rate limit
        if len(batch) < 500:
            break
    frame = pd.DataFrame(rows)
    frame["time"] = pd.to_datetime(frame["time"], unit="ms")
    frame["fundingRate"] = frame["fundingRate"].astype(float)
    return frame[["time", "fundingRate"]].assign(coin=coin)


def download(output_root: Path) -> Path:
    folder = output_root / datetime.now(timezone.utc).strftime("%Y-%m-%d")
    folder.mkdir(parents=True, exist_ok=True)
    prices = pd.concat([download_binance(s) for s in BINANCE_SYMBOLS], ignore_index=True)
    funding = pd.concat([download_hyperliquid_funding(c) for c in HYPERLIQUID_COINS], ignore_index=True)
    prices.to_parquet(folder / "binance_daily.parquet", index=False)
    funding.to_parquet(folder / "hyperliquid_funding.parquet", index=False)
    info = {
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "binance": {s: [str(g["date"].min().date()), str(g["date"].max().date()), len(g)]
                    for s, g in prices.groupby("symbol")},
        "hyperliquid": {c: [str(g["time"].min()), str(g["time"].max()), len(g)]
                        for c, g in funding.groupby("coin")},
    }
    (folder / "download_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    return folder


def realised_vol(returns: pd.Series, window: int) -> pd.Series:
    """Same RV definition as features.py, annualised over 365 crypto days."""
    return 100 * np.sqrt((CRYPTO_DAYS_PER_YEAR / window) * (returns ** 2).rolling(window).sum())


def build_crypto_features(raw: Path) -> pd.DataFrame:
    """One row per UTC day with every crypto feature known at that day's close."""
    prices = pd.read_parquet(raw / "binance_daily.parquet")
    close = prices.pivot(index="date", columns="symbol", values="close").sort_index()
    close = close.asfreq("D")  # gaps stay missing, so returns never bridge them
    returns = np.log(close / close.shift(1))
    features = pd.DataFrame(index=close.index)
    features["btc_ret_1"] = returns["BTCUSDT"]
    features["btc_rv_7"] = realised_vol(returns["BTCUSDT"], 7)
    features["btc_rv_21"] = realised_vol(returns["BTCUSDT"], 21)
    features["eth_rv_21"] = realised_vol(returns["ETHUSDT"], 21)
    features["crypto_rv_gap"] = features["btc_rv_7"] - features["btc_rv_21"]  # short vs long term

    funding = pd.read_parquet(raw / "hyperliquid_funding.parquet")
    funding["date"] = funding["time"].dt.normalize()
    daily = funding.groupby(["date", "coin"])["fundingRate"].mean().unstack().asfreq("D")
    # Hourly rate -> annualised percent, averaged over the latest 7 complete days.
    annualised = daily * 24 * 365 * 100
    for coin, name in HYPERLIQUID_COINS.items():
        features[f"{name}_funding_7d"] = annualised[coin].rolling(7).mean().reindex(features.index)
    return features.rename_axis("crypto_date").reset_index()


def join_to_panel(panel: pd.DataFrame, crypto: pd.DataFrame) -> pd.DataFrame:
    """Attach the latest crypto UTC day strictly before each Singapore date.

    UTC day D closes at 08:00 SGT on D+1, before the Singapore open, so it is known in time.
    """
    panel = panel.sort_values("date")
    crypto = crypto.assign(crypto_date=crypto["crypto_date"].astype(panel["date"].dtype))
    joined = pd.merge_asof(panel, crypto.sort_values("crypto_date"), left_on="date", right_on="crypto_date",
                           direction="backward", allow_exact_matches=False)
    return joined.sort_values(["ticker", "date"]).reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download")
    join = sub.add_parser("join")
    join.add_argument("snapshot", type=Path)
    join.add_argument("raw", type=Path)
    args = parser.parse_args()

    if args.command == "download":
        print(f"Saved: {download(PROJECT_DIR / 'data' / 'raw_crypto')}")
    else:
        crypto = build_crypto_features(args.raw)
        panel = join_to_panel(pd.read_parquet(args.snapshot / "panel.parquet"), crypto)
        path = args.snapshot / "panel_crypto.parquet"
        panel.to_parquet(path, index=False)
        print(f"{path}: {len(panel)} rows; crypto features from {crypto['crypto_date'].min():%Y-%m-%d}")
