"""Calculate backward-looking returns and volatility for Singapore stocks."""

import numpy as np
import pandas as pd


def build_features(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Use cleaned stock rows; keep missing trading days so returns cannot skip gaps."""
    # 1. Keep stock trading dates, including empty rows added during cleaning.
    stock_prices = cleaned.loc[
        cleaned["ticker"].str.endswith(".SI") & cleaned["is_session"]
    ].sort_values(["ticker", "date"])

    tables = []
    for ticker, ticker_prices in stock_prices.groupby("ticker", sort=True):
        ticker_prices = ticker_prices.copy()

        # 2. A return needs usable closes on both consecutive trading days.
        usable_close = ticker_prices["close"].where(ticker_prices["valid_close"])
        # log of today's close divided by the previous close to get change
        daily_return = np.log(usable_close / usable_close.shift(1))
        ticker_prices["daily_return"] = daily_return

        # 3. Use full trailing windows, annualised and expressed as a percentage.
        squared_returns = daily_return**2
        for window in [1, 5, 21, 63]:
            sum_squared_returns = squared_returns.rolling(window).sum()
            # RV_w(t) = 100 * sqrt((252 / w) * sum of squared returns).
            # Divide by window to average, multiply by 252 to annualise, then take the square root.
            # Multiply by 100 for percentage units: a result of 20 means 20% annualised volatility.
            ticker_prices[f"rv_{window}"] = 100 * np.sqrt(
                (252 / window) * sum_squared_returns
            )

        tables.append(ticker_prices)

    return pd.concat(tables, ignore_index=True)
