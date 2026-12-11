"""Tests for z-score features, purged CV folds, the Monte Carlo simulator and the Q-learning agent."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.ml_extensions import (  # noqa: E402
    QLearningTrader, purged_folds, reward, rolling_z, simulate_rv, threshold_actions)


class RollingZTests(unittest.TestCase):
    def test_no_look_ahead(self):
        series = pd.Series(np.random.default_rng(0).normal(size=400))
        changed = series.copy()
        changed.iloc[300:] += 100  # a future shock must not move earlier z-scores
        pd.testing.assert_series_equal(rolling_z(series).iloc[:300], rolling_z(changed).iloc[:300])

    def test_needs_minimum_history(self):
        z = rolling_z(pd.Series(np.arange(200.0)))
        self.assertTrue(z.iloc[:125].isna().all())
        self.assertTrue(np.isfinite(z.iloc[125]))


class PurgedFoldTests(unittest.TestCase):
    def test_fit_targets_end_before_scored_year(self):
        dates = pd.bdate_range("2014-01-01", "2019-12-31")
        rows = pd.DataFrame({"date": dates, "target_end": dates + pd.Timedelta(days=30)})
        for year, fit, score in purged_folds(rows, years=[2016, 2018]):
            self.assertLess(fit["target_end"].max(), pd.Timestamp(year=year, month=1, day=1))
            self.assertTrue(score["date"].dt.year.eq(year).all())


class MonteCarloTests(unittest.TestCase):
    def test_constant_variance_gives_exact_rv(self):
        # alpha = beta = 0 keeps variance at omega; shocks of +/-1 make every path identical.
        rv = simulate_rv(4.0, (4.0, 0.0, 0.0), np.array([-1.0, 1.0]), np.random.default_rng(0), n_paths=50)
        np.testing.assert_allclose(rv, np.sqrt(252 * 4.0))

    def test_higher_variance_raises_probability_above_strike(self):
        shocks = np.random.default_rng(1).standard_normal(2000)
        params = (0.05, 0.05, 0.9)
        low = simulate_rv(1.0, params, shocks, np.random.default_rng(2))
        high = simulate_rv(4.0, params, shocks, np.random.default_rng(2))
        self.assertGreater((high > 20).mean(), (low > 20).mean())


class TradingTests(unittest.TestCase):
    def test_reward_signs_and_spread(self):
        r = reward(np.array([1, -1, 0]), np.array([1, 1, 1]), np.array([0.3, 0.3, 0.3]))
        np.testing.assert_allclose(r, [10 * (0.7 - 0.02), 10 * (-0.7 - 0.02), 0.0])

    def test_threshold_rule(self):
        actions = threshold_actions(np.array([0.6, 0.4, 0.52]), np.array([0.5, 0.5, 0.5]))
        np.testing.assert_array_equal(actions, [1, -1, 0])

    def test_agent_learns_to_buy_cheap_contracts_and_skips_unseen_states(self):
        states = np.zeros(200, dtype=int)  # state 0: YES always wins but is priced at 0.3
        agent = QLearningTrader(n_states=2, epochs=20).fit(states, np.ones(200), np.full(200, 0.3))
        np.testing.assert_array_equal(agent.act(np.array([0, 1])), [1, 0])


if __name__ == "__main__":
    unittest.main()
