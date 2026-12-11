import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from inference_service import (
    InferenceError,
    TARGETS,
    available_seeds,
    available_model_sources,
    comparison,
    load_runtime,
    result_csv,
    run_inference,
)


class InferenceTests(unittest.TestCase):
    source = "My local results"

    def test_checkpoint_inventory_and_architecture(self):
        self.assertIn(self.source, available_model_sources())
        for variant in ["PPO + LSTM", "PPO without LSTM"]:
            self.assertEqual(available_seeds(self.source, variant), ["42", "73", "101"])
            runtime = load_runtime(self.source, variant, "42")
            self.assertEqual(runtime.ppo.actor[0].in_features, 24)
            if variant == "PPO + LSTM":
                self.assertIsNotNone(runtime.forecast)
            else:
                self.assertIsNone(runtime.forecast)

    def test_lstm_inference_and_observation(self):
        runtime = load_runtime(self.source, "PPO + LSTM", "42")
        result = run_inference(runtime, "2023-01-02", 1_000_000.0)
        self.assertEqual(result["observation_dim"], 24)
        self.assertEqual(len(result["forecast_rows"]), 9)
        self.assertTrue(np.isfinite(result["observation"]).all())
        self.assertAlmostEqual(sum(x["probability"] for x in result["policy_probabilities"]), 1.0, places=6)
        self.assertEqual(sorted({x["step_ahead"] for x in result["forecast_rows"]}), [1, 2, 3])
        self.assertTrue(all(np.isfinite(x["predicted_log_return"]) for x in result["forecast_rows"]))

    def test_no_lstm_disables_forecast(self):
        runtime = load_runtime(self.source, "PPO without LSTM", "42")
        result = run_inference(runtime, "2023-01-02", 1_000_000.0)
        self.assertEqual(result["forecast_rows"], [])
        self.assertIsNone(result["lstm_checkpoint"])

    def test_action_matches_saved_evaluation_at_first_test_date(self):
        for variant, tag in [("PPO + LSTM", "lstm"), ("PPO without LSTM", "no_lstm")]:
            runtime = load_runtime(self.source, variant, "42")
            result = run_inference(runtime, "2023-01-02", mode="Saved historical continuation")
            saved = pd.read_csv(Path("my_results") / f"actions_{tag}_42.csv")
            self.assertEqual(result["selected_action"], int(saved.iloc[0]["action"]))

    def test_state_and_money_conservation(self):
        runtime = load_runtime(self.source, "PPO + LSTM", "42")
        result = run_inference(runtime, "2023-01-02", 1_000_000.0)
        target = [result["target_weights"][fund]["weight"] for fund in ["Growth", "Balanced", "Income"]]
        preview = [result["preview_weights"][fund]["weight"] for fund in ["Growth", "Balanced", "Income"]]
        self.assertAlmostEqual(sum(target), 1.0)
        self.assertAlmostEqual(sum(preview), 1.0)
        self.assertIn(result["selected_action"], TARGETS)
        self.assertAlmostEqual(sum(item["amount_lkr"] for item in result["target_weights"].values()), 1_000_000.0)
        self.assertLessEqual(result["execution"]["turnover_before_cap"], 1.0)

    def test_comparison_and_export(self):
        a = load_runtime(self.source, "PPO + LSTM", "42")
        b = load_runtime(self.source, "PPO without LSTM", "42")
        results = comparison(a, b, "2023-01-02", 300_000.0, "Saved historical continuation")
        self.assertEqual(len(results), 2)
        self.assertEqual({result["variant"] for result in results}, {"PPO + LSTM", "PPO without LSTM"})
        for fund in ["Growth", "Balanced", "Income"]:
            self.assertAlmostEqual(results[0]["current_weights"][fund]["weight"], results[1]["current_weights"][fund]["weight"])
        self.assertGreater(len(result_csv(results[0])), 0)

    def test_invalid_date_is_rejected(self):
        runtime = load_runtime(self.source, "PPO + LSTM", "42")
        with self.assertRaises(InferenceError):
            run_inference(runtime, "2020-01-02")
        with self.assertRaises(InferenceError):
            run_inference(runtime, "2023-01-02", 300_000.0, "unsupported")


if __name__ == "__main__":
    unittest.main()
