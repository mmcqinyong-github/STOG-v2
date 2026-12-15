"""Protocol tests for comparable static and online forecast-combination baselines."""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np


MODULE_PATH = Path(__file__).with_name("fusion_baselines.py")
SPEC = importlib.util.spec_from_file_location("fusion_baselines", MODULE_PATH)
baseline = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(baseline)


class FusionBaselineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pred = np.array([
            [[0.0, 0.0], [2.0, 2.0]],
            [[1.0, 1.0], [1.0, 1.0]],
            [[4.0, 4.0], [-2.0, -2.0]],
        ])
        self.true = np.ones((2, 2))

    def test_static_topk_is_a_convex_combination(self) -> None:
        errors = np.array([[4.0, 1.0], [0.0, 0.0], [9.0, 9.0]])
        prediction, weights = baseline.static_topk_prediction(self.pred, errors, k=2)
        np.testing.assert_allclose(weights, [[0.5, 0.5, 0.0], [0.5, 0.5, 0.0]])
        np.testing.assert_allclose(prediction, [[0.5, 0.5], [1.5, 1.5]])

    def test_hedge_current_target_does_not_change_current_prediction(self) -> None:
        true_a = np.ones((3, 2))
        true_b = true_a.copy()
        true_b[0] = 100.0
        pred = np.stack([np.zeros((3, 2)), np.full((3, 2), 2.0)])
        pa, _ = baseline.online_expert_aggregation(pred, true_a, eta=1.0, share=0.0, scale=1.0)
        pb, _ = baseline.online_expert_aggregation(pred, true_b, eta=1.0, share=0.0, scale=1.0)
        np.testing.assert_array_equal(pa[0], pb[0])
        self.assertFalse(np.allclose(pa[1:], pb[1:]))

    def test_fixed_share_retains_positive_expert_mass(self) -> None:
        pred = np.stack([np.zeros((2, 2)), np.full((2, 2), 100.0)])
        true = np.ones((2, 2))
        _, weights = baseline.online_expert_aggregation(pred, true, eta=100.0, share=0.1, scale=1.0)
        self.assertTrue(np.all(weights > 0.0))
        np.testing.assert_allclose(weights.sum(axis=1), np.ones(2))

    def test_online_loss_scale_must_be_supplied_from_validation(self) -> None:
        pred = np.stack([np.zeros((2, 2)), np.ones((2, 2))])
        with self.assertRaises(TypeError):
            baseline.online_expert_aggregation(pred, np.ones((2, 2)), eta=1.0)

    def test_timefuse_logits_have_normalized_weights(self) -> None:
        weights = baseline.linear_softmax_weights(np.eye(2), np.array([[1.0, -1.0], [0.0, 0.0]]), np.zeros(2))
        np.testing.assert_allclose(weights.sum(axis=1), np.ones(2))
        self.assertGreater(weights[0, 0], weights[0, 1])

    def test_linear_fusor_learns_input_dependent_weights(self) -> None:
        x = np.linspace(-1.0, 1.0, 64, dtype=np.float32)[:, None]
        pred = np.stack([np.zeros((64, 1)), np.ones((64, 1))])
        true = (x > 0).astype(np.float32)
        coefficient, intercept, history = baseline.train_linear_fusor(
            x[:48], pred[:, :48], true[:48], x[48:], pred[:, 48:], true[48:],
            learning_rate=0.1, max_epochs=200, patience=30, seed=0)
        weights = baseline.linear_softmax_weights(x, coefficient, intercept)
        self.assertGreater(weights[0, 0], 0.8)
        self.assertGreater(weights[-1, 1], 0.8)
        self.assertTrue(np.isfinite(history["best_validation_mse"]))


if __name__ == "__main__":
    unittest.main()
