import unittest

import pandas as pd

from fundopt_v3.inference import load_runtime, run_inference


class V3InferenceTests(unittest.TestCase):
    def test_all_six_checkpoints_use_five_action_contract(self):
        for variant in ["V3 PPO + LSTM", "V3 PPO without LSTM"]:
            for seed in ["42", "73", "101"]:
                runtime = load_runtime("V3 local results", variant, seed)
                result = run_inference(runtime, "2023-01-02", mode="Saved historical continuation")
                self.assertEqual(result["observation_dim"], 24)
                self.assertEqual(len(result["policy_probabilities"]), 5)
                self.assertIn(result["selected_action"], range(5))
                self.assertAlmostEqual(sum(x["probability"] for x in result["policy_probabilities"]), 1.0, places=6)

    def test_genuine_hold_has_zero_fee(self):
        runtime = load_runtime("V3 local results", "V3 PPO + LSTM", "42")
        result = run_inference(runtime, "2023-01-02", mode="Saved historical continuation")
        self.assertEqual(result["decision"], "HOLD")
        self.assertEqual(result["selected_action"], 4)
        self.assertFalse(result["trade_required"])
        self.assertEqual(result["execution"]["estimated_fee_lkr"], 0.0)

    def test_genuine_rebalance_has_target_and_fee_preview(self):
        runtime = load_runtime("V3 local results", "V3 PPO + LSTM", "42")
        actions = pd.read_csv("v3_results/actions_v3_lstm_42.csv", parse_dates=["start_date"])
        date = actions.loc[actions.action != 4, "start_date"].iloc[0]
        result = run_inference(runtime, date, mode="Saved historical continuation")
        self.assertEqual(result["decision"], "REBALANCE")
        self.assertIn(result["selected_action"], range(4))
        self.assertTrue(result["trade_required"])
        self.assertGreater(result["execution"]["estimated_fee_lkr"], 0.0)
        self.assertAlmostEqual(sum(x["weight"] for x in result["preview_weights"].values()), 1.0)


if __name__ == "__main__":
    unittest.main()

