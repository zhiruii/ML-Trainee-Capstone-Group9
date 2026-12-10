import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

import download


class DownloadSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        response = Mock()
        response.read.return_value = b"DATE,OPEN,HIGH,LOW,CLOSE\n01/02/2024,10,11,9,10\n"
        context = Mock()
        context.__enter__ = Mock(return_value=response)
        context.__exit__ = Mock(return_value=False)
        self.urlopen_patcher = patch("download.urlopen", return_value=context)
        self.urlopen = self.urlopen_patcher.start()
        self.addCleanup(self.urlopen_patcher.stop)

    @staticmethod
    def history_frame():
        index = pd.to_datetime(["2024-01-02 00:00:00+08:00", "2024-01-03 00:00:00+08:00"])
        return pd.DataFrame(
            {
                "Open": [float("nan"), -2.5],
                "High": [1.0, -1.0],
                "Low": [0.5, -3.0],
                "Close": [0.75, -2.0],
                "Volume": [100, 200],
                "Dividends": [0.0, 0.25],
                "Stock Splits": [0.0, 0.0],
            },
            index=index,
        )

    @patch("download.yf.Ticker")
    def test_saves_raw_data(self, ticker):
        """Save prices and actions while preserving dates and original values."""
        ticker.side_effect = lambda _symbol: Mock(history=Mock(return_value=self.history_frame()))

        with patch("download.RETRY_SECONDS", 0):
            snapshot = download.download_snapshot(self.root, "2024-01-04")

        prices = pd.read_parquet(snapshot / "prices.parquet")
        actions = pd.read_parquet(snapshot / "actions.parquet")
        info = json.loads((snapshot / "download_info.json").read_text(encoding="utf-8"))
        date_only = re.compile(r"^\d{4}-\d{2}-\d{2}$")
        self.assertRegex(snapshot.name, date_only)
        prices = prices[prices["ticker"] == download.TICKERS[0]].reset_index(drop=True)
        actions = actions[actions["ticker"] == download.TICKERS[0]].reset_index(drop=True)
        self.assertEqual(list(prices.columns), ["date", "ticker", "open", "high", "low", "close", "volume"])
        self.assertEqual(prices["date"].dt.strftime("%Y-%m-%d").tolist(), ["2024-01-02", "2024-01-03"])
        self.assertTrue(pd.isna(prices.loc[0, "open"]))
        self.assertEqual(prices.loc[1, "open"], -2.5)
        self.assertEqual(actions[["dividends", "stock_splits"]].to_dict("records"), [{"dividends": 0.25, "stock_splits": 0.0}])
        self.assertEqual(len(info["successful_tickers"]), len(download.TICKERS))
        self.assertEqual(info["failed_tickers"], {})
        self.assertEqual((snapshot / "vix_history.csv").read_bytes(),
                         b"DATE,OPEN,HIGH,LOW,CLOSE\n01/02/2024,10,11,9,10\n")
        self.assertEqual(info["vix_history"]["status"], "complete")
        self.assertRegex(info["started_at"], date_only)
        self.assertRegex(info["finished_at"], date_only)

        prices_path = snapshot / "prices.parquet"
        original_prices = prices_path.read_bytes()
        with patch("download.RETRY_SECONDS", 0):
            with self.assertRaises(FileExistsError):
                download.download_snapshot(self.root, "2024-01-04")
        self.assertEqual(prices_path.read_bytes(), original_prices)

    @patch("download.yf.Ticker")
    def test_handles_one_failed_ticker(self, ticker):
        """Retry an empty response, record the failure, and continue downloading."""
        calls = {}

        def history_for(symbol):
            calls[symbol] = calls.get(symbol, 0) + 1
            history = self.history_frame()
            if symbol == download.TICKERS[0]:
                return pd.DataFrame()
            return history

        ticker.side_effect = lambda symbol: Mock(history=Mock(side_effect=lambda **kwargs: history_for(symbol)))

        with patch("download.RETRY_SECONDS", 0):
            snapshot = download.download_snapshot(self.root, "2024-01-04")

        self.assertEqual(calls[download.TICKERS[0]], download.MAX_ATTEMPTS)
        self.assertEqual(calls[download.TICKERS[1]], 1)
        info = json.loads((snapshot / "download_info.json").read_text(encoding="utf-8"))
        self.assertIn(download.TICKERS[0], info["failed_tickers"])
        self.assertIn(download.TICKERS[1], info["successful_tickers"])

    @patch("download.yf.Ticker")
    def test_handles_all_tickers_failing(self, ticker):
        """Record every failed ticker and raise an error when none succeed."""
        ticker.return_value.history.return_value = pd.DataFrame()

        with patch("download.RETRY_SECONDS", 0):
            with self.assertRaises(RuntimeError):
                download.download_snapshot(self.root, "2024-01-04")

        snapshots = list(self.root.iterdir())
        self.assertEqual(len(snapshots), 1)
        info = json.loads((snapshots[0] / "download_info.json").read_text(encoding="utf-8"))
        self.assertEqual(len(info["failed_tickers"]), len(download.TICKERS))

    @patch("download.yf.Ticker")
    def test_records_vix_history_failure_as_partial(self, ticker):
        ticker.return_value.history.return_value = self.history_frame()
        self.urlopen.side_effect = OSError("Cboe unavailable")

        with patch("download.RETRY_SECONDS", 0):
            snapshot = download.download_snapshot(self.root, "2024-01-04")

        info = json.loads((snapshot / "download_info.json").read_text(encoding="utf-8"))
        self.assertEqual(info["status"], "partial")
        self.assertEqual(info["vix_history"]["status"], "failed")
        self.assertIn("Cboe unavailable", info["vix_history"]["error"])
        self.assertFalse((snapshot / "vix_history.csv").exists())


if __name__ == "__main__":
    unittest.main()
