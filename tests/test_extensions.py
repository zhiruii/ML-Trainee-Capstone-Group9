"""Tests for the crypto join, EWMA baseline and holiday handling."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crypto import join_to_panel, realised_vol  # noqa: E402
from models.baselines import ewma_volatility  # noqa: E402
from pipeline.daily import drop_unlisted_holidays  # noqa: E402


class CryptoJoinTests(unittest.TestCase):
    def test_uses_strictly_earlier_utc_day(self):
        panel = pd.DataFrame({"date": pd.to_datetime(["2025-01-02", "2025-01-03"]), "ticker": ["A", "A"]})
        crypto = pd.DataFrame({"crypto_date": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"]),
                               "btc_rv_21": [1.0, 2.0, 3.0]})
        joined = join_to_panel(panel, crypto)
        self.assertEqual(joined["btc_rv_21"].tolist(), [1.0, 2.0])  # never the same day

    def test_realised_vol_annualises_over_365_days(self):
        returns = pd.Series([0.01] * 7)
        self.assertAlmostEqual(realised_vol(returns, 7).iloc[-1], 100 * np.sqrt(365) * 0.01)


class EwmaTests(unittest.TestCase):
    def test_constant_returns_give_constant_vol(self):
        vol = ewma_volatility(pd.Series([0.01] * 40))
        self.assertTrue(vol.iloc[:21].isna().all())
        self.assertAlmostEqual(vol.iloc[-1], 100 * np.sqrt(252) * 0.01)

    def test_missing_return_does_not_update(self):
        returns = pd.Series([0.01] * 30 + [np.nan] + [0.01] * 5)
        vol = ewma_volatility(returns)
        self.assertAlmostEqual(vol.iloc[30], vol.iloc[29])


class HolidayTests(unittest.TestCase):
    def test_drops_only_whole_market_gaps(self):
        dates = pd.to_datetime(["2026-11-20", "2026-11-23", "2026-11-24"])
        rows = []
        for ticker in ["A.SI", "B.SI", "^STI", "^GSPC"]:
            for d in dates:
                market_closed = d == dates[1] and ticker != "^GSPC"
                single_gap = ticker == "B.SI" and d == dates[2]
                rows.append({"date": d, "ticker": ticker, "is_observed": not market_closed,
                             "valid_close": not (market_closed or single_gap)})
        out = drop_unlisted_holidays(pd.DataFrame(rows))
        self.assertFalse(((out["date"] == dates[1]) & out["ticker"].str.endswith(".SI")).any())
        self.assertTrue(((out["date"] == dates[1]) & out["ticker"].eq("^GSPC")).any())
        self.assertTrue(((out["date"] == dates[2]) & out["ticker"].eq("B.SI")).any())


if __name__ == "__main__":
    unittest.main()


class LiveRecordTests(unittest.TestCase):
    def test_logged_forecast_is_not_rewritten(self):
        from pipeline.daily import keep_logged_forecasts
        new = [{"forecast_date": "2026-11-01", "ticker": "A.SI", "model": "xgboost", "model_version": "v2",
                "prediction": 30.0, "rv_21": 20.0, "vix": 15.0, "realised": 25.0, "qlike": 0.0},
               {"forecast_date": "2026-12-09", "ticker": "A.SI", "model": "xgboost", "model_version": "v2",
                "prediction": 31.0, "rv_21": 21.0, "vix": 16.0, "realised": None, "qlike": None}]
        stored = [{"forecast_date": "2026-11-01", "ticker": "A.SI", "model": "xgboost", "model_version": "v1",
                   "prediction": 20.0, "rv_21": 19.0, "vix": 14.0}]
        out = keep_logged_forecasts(new, stored)
        self.assertEqual((out[0]["prediction"], out[0]["model_version"]), (20.0, "v1"))
        ratio = (25.0 / 20.0) ** 2
        self.assertAlmostEqual(out[0]["qlike"], ratio - np.log(ratio) - 1)
        self.assertEqual((out[1]["prediction"], out[1]["model_version"]), (31.0, "v2"))  # new day: new model
