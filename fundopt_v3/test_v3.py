import unittest

import numpy as np
import pandas as pd
import torch

from fundopt_v3.core import (
    FUND_COLUMNS,
    HOLD,
    TARGETS,
    V2_RESULTS,
    V3Environment,
    ActorCritic,
    features,
    load_forecast_audit,
    load_nav,
)


class V3Tests(unittest.TestCase):
    def synthetic_environment(self):
        dates = pd.date_range("2024-01-01", periods=4, freq="D")
        nav = pd.DataFrame(
            [[100, 100, 100], [110, 90, 100], [110, 90, 110], [120, 90, 110]],
            index=dates,
            columns=FUND_COLUMNS,
        )
        return nav, np.zeros((len(nav), 19), dtype=np.float32), np.zeros(len(nav), dtype=bool)

    def test_actor_has_five_actions(self):
        model = ActorCritic()
        self.assertEqual(model.actor[-1].out_features, 5)
        distribution, _ = model(torch.zeros(24))
        self.assertEqual(tuple(distribution.probs.shape), (5,))

    def test_hold_has_no_fees_and_natural_drift(self):
        nav, feature_values, cross = self.synthetic_environment()
        env = V3Environment(nav, feature_values, cross, 0, 3)
        initial = env.weights.copy()
        _, reward, done = env.step(HOLD)
        self.assertTrue(done)
        self.assertTrue(np.isfinite(reward))
        self.assertTrue(np.allclose(env.frame()["Cost"], 0.0))
        self.assertEqual(env.actions[0]["decision"], "HOLD")
        self.assertEqual(env.actions[0]["nonzero_trade_events"], 0)
        self.assertGreater(np.abs(env.weights - initial).sum(), 1e-6)

    def test_rebalance_applies_cap_and_fee(self):
        nav, feature_values, cross = self.synthetic_environment()
        env = V3Environment(nav, feature_values, cross, 0, 3)
        _, reward, done = env.step(3)
        self.assertTrue(done)
        self.assertTrue(np.isfinite(reward))
        action = env.actions[0]
        self.assertEqual(action["decision"], "REBALANCE")
        self.assertGreater(action["cost"], 0)
        self.assertGreater(action["turnover"], 0)
        self.assertTrue(np.allclose(env.frame()[["Growth", "Balanced", "Income"]].sum(axis=1), 1.0))

    def test_feature_construction_matches_v2(self):
        nav = load_nav()
        predictions = load_forecast_audit(V2_RESULTS / "forecast_audit.csv", nav)
        cut = int(nav.index.get_loc(pd.Timestamp("2022-09-30")))
        v3, v3_cross, _, _ = features(nav, cut, predictions)
        from ppo_v2 import features as v2_features

        v2, v2_cross, _, _ = v2_features(nav, cut, predictions)
        self.assertEqual(v3.shape, (2064, 19))
        self.assertEqual(float(np.max(np.abs(v3 - v2))), 0.0)
        self.assertTrue(np.array_equal(v3_cross, v2_cross))


if __name__ == "__main__":
    unittest.main()

