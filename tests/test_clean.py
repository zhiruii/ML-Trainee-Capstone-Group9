import unittest
import hashlib
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import clean


def prices(rows):
    return pd.DataFrame(rows, columns=["date", "ticker", "open", "high", "low", "close", "volume"])


def session_days(*dates):
    return pd.DatetimeIndex(pd.to_datetime(dates))


class CleanPricesTests(unittest.TestCase):
    def test_marks_invalid_prices(self):
        source = prices([
            ("2024-01-02", "ABC", 10, 11, 9, 10, 100),
            ("2024-01-03", "ABC", 0, np.inf, 8, -2, 100),
        ])
        original = source.copy(deep=True)
        sessions = {"SG": session_days("2024-01-02", "2024-01-03"), "US": session_days()}

        cleaned, issues = clean.clean_prices(source, sessions)

        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned.loc[1, "ticker"], "ABC")
        self.assertTrue(pd.isna(cleaned.loc[1, "open"]))
        self.assertTrue(pd.isna(cleaned.loc[1, "high"]))
        self.assertTrue(pd.isna(cleaned.loc[1, "close"]))
        self.assertTrue(cleaned.loc[1, "is_observed"])
        self.assertFalse(cleaned.loc[1, "valid_close"])
        self.assertIn("invalid_price", set(issues["issue"]))
        pd.testing.assert_frame_equal(source, original)

    def test_marks_invalid_volume(self):
        source = prices([
            ("2024-01-02", "ABC", 10, 11, 9, 10, 100),
            ("2024-01-03", "ABC", 10, 11, 9, -2, 0),
            ("2024-01-04", "ABC", 10, 11, 9, 10, -1),
            ("2024-01-05", "ABC", 10, 11, 9, 10, np.inf),
            ("2024-01-06", "ABC", 10, 11, 9, 10, np.nan),
            ("2024-01-07", "ABC", 10, 11, 9, 10, 100),
            ("2024-01-09", "ABC", 10, 11, 9, 10, 100),
        ])
        calendar = {
            "SG": session_days("2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-06", "2024-01-08", "2024-01-09"),
            "US": session_days(),
        }

        cleaned, _ = clean.clean_prices(source, calendar)

        expected = {
            "2024-01-02": True,
            "2024-01-03": True,
            "2024-01-04": False,
            "2024-01-05": False,
            "2024-01-06": False,
            "2024-01-07": False,
            "2024-01-08": False,
            "2024-01-09": True,
        }
        by_date = cleaned.set_index("date")
        for date, valid in expected.items():
            self.assertEqual(by_date.loc[pd.Timestamp(date), "valid_volume"], valid, date)
        self.assertTrue(by_date.loc[pd.Timestamp("2024-01-02"), "valid_close"])
        self.assertFalse(by_date.loc[pd.Timestamp("2024-01-03"), "valid_close"])
        self.assertTrue(by_date.loc[pd.Timestamp("2024-01-04"), "valid_close"])

    def test_handles_duplicates(self):
        row = ("2024-01-02", "ABC", 10, 11, 9, 10, 100)
        calendar = {"SG": session_days("2024-01-02"), "US": session_days()}
        cleaned, issues = clean.clean_prices(prices([row, row]), calendar)
        self.assertEqual(len(cleaned), 1)
        self.assertIn("duplicate_row", set(issues["issue"]))

        changed = ("2024-01-02", "ABC", 10, 11, 9, 10.1, 100)
        cleaned, _ = clean.clean_prices(prices([row, changed]), calendar)
        self.assertEqual(len(cleaned), 1)
        self.assertTrue(pd.isna(cleaned.iloc[0]["close"]))
        self.assertFalse(cleaned.iloc[0]["is_observed"])
        self.assertFalse(cleaned.iloc[0]["valid_close"])

    def test_conflicts_create_a_gap(self):
        source = prices([
            ("2024-01-02", "ABC", 100, 101, 99, 100, 100),
            ("2024-01-03", "ABC", 200, 201, 199, 200, 100),
            ("2024-01-03", "ABC", 201, 202, 200, 201, 100),
            ("2024-01-04", "ABC", 400, 401, 399, 400, 100),
            ("2024-01-02", "XYZ", 100, 101, 99, 100, 100),
            ("2024-01-03", "XYZ", 110, 111, 109, 110, 100),
            ("2024-01-04", "XYZ", 120, 121, 119, 120, 100),
        ])
        calendar = {"SG": session_days("2024-01-02", "2024-01-03", "2024-01-04"), "US": session_days()}

        cleaned, issues = clean.clean_prices(source, calendar)

        abc_gap = cleaned[(cleaned.ticker == "ABC") & (cleaned.date == pd.Timestamp("2024-01-03"))].iloc[0]
        self.assertFalse(abc_gap["is_observed"])
        self.assertFalse(abc_gap["valid_close"])
        self.assertTrue(pd.isna(abc_gap["close"]))
        abc_after_gap = cleaned[(cleaned.ticker == "ABC") & (cleaned.date == pd.Timestamp("2024-01-04"))].iloc[0]
        self.assertTrue(abc_after_gap["is_observed"])
        self.assertEqual(abc_after_gap["close"], 400)
        self.assertTrue(cleaned.loc[cleaned.ticker == "XYZ", "valid_close"].all())

    def test_preserves_session_gaps(self):
        source = prices([
            ("2024-01-02", "ABC", 100, 101, 99, 100, 100),
            ("2024-01-04", "ABC", 200, 201, 199, 200, 100),
        ])
        calendar = {"SG": session_days("2024-01-02", "2024-01-03", "2024-01-04"), "US": session_days()}

        cleaned, issues = clean.clean_prices(source, calendar)

        missing = cleaned[(cleaned["ticker"] == "ABC") & (cleaned["date"] == pd.Timestamp("2024-01-03"))]
        self.assertEqual(len(missing), 1)
        self.assertFalse(missing.iloc[0]["is_observed"])
        self.assertFalse(missing.iloc[0]["valid_close"])
        self.assertIn("missing_session", set(issues["issue"]))

    def test_keeps_flat_prices(self):
        source = prices([
            ("2024-01-02", "ABC", 10, 10, 10, 10, 0),
            ("2024-01-02", "^STI", 3000, 3000, 3000, 3000, 0),
        ])
        calendar = {"SG": session_days("2024-01-02"), "US": session_days()}

        cleaned, issues = clean.clean_prices(source, calendar)

        stock = cleaned[cleaned["ticker"] == "ABC"].iloc[0]
        index = cleaned[cleaned["ticker"] == "^STI"].iloc[0]
        self.assertTrue(stock["valid_close"])
        self.assertTrue(index["valid_close"])
        self.assertNotIn("suspected_placeholder", cleaned.columns)
        self.assertNotIn("suspected_placeholder", set(issues["issue"]))
        self.assertEqual(stock["close"], 10)
        self.assertEqual(index["close"], 3000)
        self.assertEqual(stock["volume"], 0)
        self.assertEqual(index["volume"], 0)

    def test_keeps_large_moves(self):
        source = prices([
            ("2024-01-02", "ABC", 100, 101, 99, 100, 100),
            ("2024-01-03", "ABC", 1000, 1001, 999, 1000, 100),
            ("2024-01-04", "ABC", 110, 111, 109, 110, 100),
            ("2024-01-02", "XYZ", 100, 101, 99, 100, 100),
            ("2024-01-04", "XYZ", 120, 121, 119, 120, 100),
        ])
        calendar = {"SG": session_days("2024-01-02", "2024-01-04"), "US": session_days()}

        cleaned, issues = clean.clean_prices(source, calendar)

        abc_off_session = cleaned[(cleaned.ticker == "ABC") & (cleaned.date == pd.Timestamp("2024-01-03"))].iloc[0]
        xyz_last = cleaned[(cleaned.ticker == "XYZ") & (cleaned.date == pd.Timestamp("2024-01-04"))].iloc[0]
        self.assertFalse(abc_off_session["is_session"])
        self.assertIn("calendar_mismatch", set(issues["issue"]))
        self.assertNotIn("extreme_return", set(issues["issue"]))
        self.assertTrue(xyz_last["valid_close"])
        self.assertEqual(xyz_last["close"], 120)

    def test_vix_uses_cboe_dates(self):
        source = prices([
            ("2024-01-01", "^VIX", 10, 11, 9, 10, 100),
            ("2024-01-02", "^VIX", 10, 11, 9, 10, 100),
            ("2024-01-04", "^VIX", 10, 11, 9, 10, 100),
        ])
        sessions = {
            "SG": session_days(),
            "US": session_days("2024-01-02", "2024-01-03", "2024-01-04"),
            "VIX": session_days("2024-01-01", "2024-01-03"),
        }

        cleaned, _ = clean.clean_prices(source, sessions)

        jan1 = cleaned[cleaned.date == pd.Timestamp("2024-01-01")].iloc[0]
        jan2 = cleaned[cleaned.date == pd.Timestamp("2024-01-02")].iloc[0]
        jan3 = cleaned[cleaned.date == pd.Timestamp("2024-01-03")].iloc[0]
        jan4 = cleaned[cleaned.date == pd.Timestamp("2024-01-04")].iloc[0]
        self.assertTrue(jan1.is_session)  # Cboe session although NYSE was closed.
        self.assertTrue(jan1.valid_close)
        self.assertFalse(jan2.is_session)  # NYSE session absent from Cboe history.
        self.assertFalse(jan2.valid_close)
        self.assertFalse(jan3.is_observed)  # Missing Cboe observation becomes an empty row.
        self.assertTrue(pd.isna(jan3.close))
        self.assertTrue(jan4.is_observed)
        self.assertFalse(jan4.is_session)
        self.assertFalse(jan4.valid_close)

class CleanSnapshotTests(unittest.TestCase):
    def test_runs_without_download_log(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw_dir = root / "raw"
            raw_dir.mkdir()
            output_root = root / "cleaned"
            report_path = root / "report.md"
            raw_file = raw_dir / "prices.parquet"
            (raw_dir / "actions.parquet").write_bytes(b"ignored file")
            prices([
                ("2024-01-02", "ABC", 10, 11, 9, 10, 100),
                ("2024-01-03", "ABC", 11, 12, 10, 11, 100),
                ("2024-01-02", "^VIX", 10, 11, 9, 10, 100),
            ]).to_parquet(raw_file, index=False)
            (raw_dir / "vix_history.csv").write_text(
                "DATE,CLOSE\n01/02/2024,10\n", encoding="utf-8"
            )
            original_hash = hashlib.sha256(raw_file.read_bytes()).hexdigest()

            output_dir = clean.clean_snapshot(raw_dir, output_root, report_path)

            self.assertTrue((output_dir / "prices.parquet").is_file())
            self.assertTrue((output_dir / "issues.csv").is_file())
            self.assertTrue(report_path.is_file())
            self.assertEqual(hashlib.sha256(raw_file.read_bytes()).hexdigest(), original_hash)

    def test_vix_snapshot_uses_local_cboe_history(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw_dir = root / "raw"
            raw_dir.mkdir()
            output_root = root / "cleaned"
            report_path = root / "report.md"
            prices([
                ("2024-01-01", "^VIX", 10, 11, 9, 10, 100),
                ("2024-01-02", "^VIX", 10, 11, 9, 10, 100),
            ]).to_parquet(raw_dir / "prices.parquet", index=False)
            (raw_dir / "vix_history.csv").write_text(
                "DATE,CLOSE\n01/01/2024,10\n01/02/2024,11\n", encoding="utf-8"
            )

            output_dir = clean.clean_snapshot(raw_dir, output_root, report_path)

            cleaned = pd.read_parquet(output_dir / "prices.parquet")
            jan1 = cleaned[cleaned.date == pd.Timestamp("2024-01-01")].iloc[0]
            self.assertTrue(jan1.is_session)
            self.assertTrue(jan1.valid_close)


if __name__ == "__main__":
    unittest.main()
