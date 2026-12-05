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

        # 4. Range volatitlity, find how much the price moves within a day, using the high and low prices. Use the log of the ratio of high to low, squared, summed over 21 days, then annualised.
        high = ticker_prices["high"]
        low = ticker_prices["low"]
        valid_range = (
            np.isfinite(high) & np.isfinite(low)
            & (high > 0) & (low > 0) & (high >= low)
        )
        squared_ranges = np.log(high.where(valid_range) / low.where(valid_range)) ** 2
        ticker_prices["range_vol_21"] = 100 * np.sqrt(
            (252 / (4 * np.log(2) * 21)) * squared_ranges.rolling(21).sum()
        )

        # 5. Downside volatility, only consider negative returns, squared, summed over 21 days, then annualised. Gains are ignored.
        downside_squared_returns = daily_return.clip(upper=0) ** 2
        ticker_prices["down_vol_21"] = 100 * np.sqrt(
            (252 / 21) * downside_squared_returns.rolling(21).sum()
        )

        # 6. Volume ratio, compares today's volume to the average of the last 21 days, including today. A ratio of 2 means today's volume is double the recent average.
        for window in [5, 21]:
            ticker_prices[f"ret_{window}"] = np.log(
                usable_close / usable_close.shift(window)
            )
        ticker_prices["drawdown_252"] = (
            usable_close / usable_close.rolling(252).max() - 1
        )

        # 7. Include today's volume in the monthly average; avoid dividing by zero.
        usable_volume = ticker_prices["volume"].where(ticker_prices["valid_volume"])
        mean_volume = usable_volume.rolling(21).mean()
        ticker_prices["vol_ratio_21"] = usable_volume / mean_volume.where(mean_volume > 0)

        tables.append(ticker_prices)

    stock_features = pd.concat(tables, ignore_index=True)
    sti_features = build_sti_features(cleaned)
    result = stock_features.merge(sti_features, on="date", how="left", sort=False)
    us_features = build_us_features(cleaned, result["date"])
    return result.merge(us_features, on="date", how="left", sort=False)


def build_sti_features(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Return date and three market features calculated on STI trading sessions."""
    sti_prices = cleaned.loc[
        (cleaned["ticker"] == "^STI") & cleaned["is_session"]
    ].sort_values("date")

    # Calculate on the STI calendar before attaching values to stock dates.
    usable_close = sti_prices["close"].where(sti_prices["valid_close"])
    daily_return = np.log(usable_close / usable_close.shift(1))
    result = sti_prices[["date"]].copy()
    for window in [5, 21]:
        result[f"sti_rv_{window}"] = 100 * np.sqrt(
            (252 / window) * (daily_return ** 2).rolling(window).sum()
        )
    # drawdown is the percentage drop from the highest close in the last 252 sessions, including today. A drawdown of -0.10 means the STI is curently 10% below its highest closing price from the latest 252 trading sessions.
    result["sti_drawdown_252"] = (
        usable_close / usable_close.rolling(252).max() - 1
    )
    return result


def build_us_features(cleaned: pd.DataFrame, dates: pd.Series) -> pd.DataFrame:
    """Return US features available at SG close, with their source dates."""
    vix_prices = cleaned.loc[
        (cleaned["ticker"] == "^VIX") & cleaned["is_session"]
    ].sort_values("date")
    vix = vix_prices[["date"]].rename(columns={"date": "vix_date"})
    vix["vix"] = vix_prices["close"].where(vix_prices["valid_close"])

    spx_prices = cleaned.loc[
        (cleaned["ticker"] == "^GSPC") & cleaned["is_session"]
    ].sort_values("date")
    usable_close = spx_prices["close"].where(spx_prices["valid_close"])
    daily_return = np.log(usable_close / usable_close.shift(1))
    spx = spx_prices[["date"]].rename(columns={"date": "spx_date"})
    spx["spx_ret_1"] = daily_return
    spx["spx_rv_21"] = 100 * np.sqrt(
        (252 / 21) * (daily_return ** 2).rolling(21).sum()
    )

    # Match each US calendar separately, match with backward so we pick the latest US date at or before SG date. Keep missing observations in the match.
    result = dates.drop_duplicates().sort_values().to_frame(name="date")
    result = pd.merge_asof(
        result, vix, left_on="date", right_on="vix_date",
        direction="backward", allow_exact_matches=False,
    )
    result = pd.merge_asof(
        result, spx, left_on="date", right_on="spx_date",
        direction="backward", allow_exact_matches=False,
    )
    result["fear_premium"] = result["vix"] - result["spx_rv_21"]
    return result
