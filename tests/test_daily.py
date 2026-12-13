"""Tests for the daily forecast job: model version labels and which sessions a run downloads."""

import sys
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from download import SG_TIME  # noqa: E402
from pipeline.daily import MODEL_SNAPSHOT, download_end, to_records  # noqa: E402


def sgt(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=SG_TIME)


class ModelVersionTests(unittest.TestCase):
    def test_each_model_is_labelled_with_its_own_name(self):
        forecasts = pd.DataFrame({
            "date": pd.to_datetime(["2026-12-11", "2026-12-11"]), "ticker": ["D05.SI", "D05.SI"],
            "model": ["xgboost", "har"], "prediction": [20.0, 21.0],
            "target": [np.nan, np.nan], "rv_21": [18.0, 18.0], "vix": [15.0, 15.0]})
        versions = {r["model"]: r["model_version"] for r in to_records(forecasts)}
        self.assertEqual(versions, {"xgboost": f"xgboost-{MODEL_SNAPSHOT}", "har": f"har-{MODEL_SNAPSHOT}"})


class DownloadEndTests(unittest.TestCase):
    """The download end date is exclusive, so it decides whether today's session is included."""

    def test_evening_run_includes_todays_session(self):
        self.assertEqual(download_end(sgt("2026-12-12T18:23")), "2026-12-13")

    def test_run_during_trading_excludes_todays_partial_session(self):
        self.assertEqual(download_end(sgt("2026-12-12T11:03")), "2026-12-12")

    def test_morning_catch_up_run_includes_previous_session(self):
        self.assertEqual(download_end(sgt("2026-12-13T08:13")), "2026-12-13")

    def test_cutoff_is_inclusive(self):
        self.assertEqual(download_end(sgt("2026-12-12T17:30")), "2026-12-13")
        self.assertEqual(download_end(sgt("2026-12-12T17:29")), "2026-12-12")

    def test_converts_other_timezones_to_singapore_time(self):
        utc = datetime.fromisoformat("2026-12-12T10:23+00:00")  # 18:23 SGT
        self.assertEqual(download_end(utc), "2026-12-13")


if __name__ == "__main__":
    unittest.main()
