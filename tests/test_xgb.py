import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from models import xgb as xgb_model
from models import xgb_report


def make_panel(seed=0):
    """Build a small panel shaped like splits.py's output, with slowly changing volatility."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-01", "2024-12-31")
    level = 15 + 10 * np.abs(np.sin(np.arange(len(dates)) / 60))
    tables = []
    for ticker in ["AAA.SI", "BBB.SI", "Y92.SI"]:
        table = pd.DataFrame({"date": dates, "ticker": ticker})
        table["split"] = np.where(dates < "2023-01-01", "train", "validation")
        table["target"] = level * rng.uniform(0.7, 1.3, len(dates))
        for feature in xgb_model.MODELS["xgboost"]:
            table[feature] = level * rng.uniform(0.8, 1.2, len(dates))
        table["vix"] = rng.uniform(12, 35, len(dates))
        tables.append(table)
    panel = pd.concat(tables, ignore_index=True)
    panel.loc[0, "rv_1"] = np.nan  # pooled HAR can't use this row
    return panel


class XGBoostTests(unittest.TestCase):
    def test_rows_match_pooled_har(self):
        panel = make_panel()
        training, validation = xgb_model.model_rows(panel)
        self.assertNotIn("Y92.SI", set(training["ticker"]) | set(validation["ticker"]))
        self.assertTrue((training["split"] == "train").all())
        self.assertTrue((validation["split"] == "validation").all())
        expected = ((panel["split"] == "train") & (panel["ticker"] != "Y92.SI")).sum() - 1
        self.assertEqual(len(training), expected)

    def test_diebold_mariano_favours_the_better_forecast(self):
        rng = np.random.default_rng(1)
        dates = pd.bdate_range("2023-01-02", periods=300)
        target = rng.uniform(10, 30, len(dates))
        table = pd.DataFrame({"date": dates, "target": target,
                              "xgboost": target * rng.uniform(0.95, 1.05, len(dates)),
                              "har": target * rng.uniform(0.6, 1.4, len(dates))})
        gap, statistic, p_value = xgb_report.diebold_mariano(table, "xgboost", "har")
        self.assertLess(gap, 0)
        self.assertLess(statistic, -1.96)
        self.assertLess(p_value, 0.05)

    def test_training_and_report(self):
        panel = make_panel()
        training, validation = xgb_model.model_rows(panel)
        features = xgb_model.MODELS["xgboost"]
        with mock.patch.object(xgb_model, "GRID", [{"max_depth": 2, "min_child_weight": 20}]), \
                mock.patch.object(xgb_model, "MAX_ROUNDS", 30):
            qlike, _, model = xgb_model.fit_xgboost(training, validation, features)
        forecasts = xgb_model.predict_xgboost(model, validation)
        self.assertEqual(model.feature_names, features)
        self.assertTrue(np.isfinite(qlike))
        self.assertEqual(len(forecasts), len(validation))
        self.assertTrue((forecasts > 0).all())

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            scales = {"xgboost": 1.0, "xgboost_stock_sti": 1.02, "xgboost_stock": 1.05, "har": 1.1, "garch": 0.9}
            for name, scale in scales.items():
                saved = validation[["date", "ticker", "split", "target"]].copy()
                saved["model"] = name
                saved["prediction"] = forecasts * scale
                saved.to_parquet(folder / f"{name}.parquet")
            xgb_report.write_report(panel, folder, model, folder / "xgboost.md", "synthetic")
            report = (folder / "xgboost.md").read_text(encoding="utf-8")
            self.assertIn("## Significance", report)
            self.assertIn("QLIKE, calm days", report)
            for name in ["loss_functions", "qlike_by_model", "significance", "feature_groups", "qlike_by_stock",
                         "forecast_vs_realized", "feature_importance"]:
                self.assertTrue((folder / "xgboost" / f"{name}.png").exists(), name)


if __name__ == "__main__":
    unittest.main()
