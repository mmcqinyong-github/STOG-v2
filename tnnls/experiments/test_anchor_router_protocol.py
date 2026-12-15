"""Regression tests for ASOR model-selection and prequential-update protocols."""
from __future__ import annotations

import importlib.util
import unittest
import warnings
from pathlib import Path

import numpy as np


MODULE_PATH = Path(__file__).with_name("run_anchor_router_v3.py")
SPEC = importlib.util.spec_from_file_location("anchor_router_v3", MODULE_PATH)
router_module = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(router_module)


class AnchorRouterProtocolTests(unittest.TestCase):
    def test_candidate_grid_contains_pure_static_fallback(self) -> None:
        initial_weights = getattr(router_module, "ONLINE_INITIAL_WEIGHTS", [])
        self.assertIn(1.0, initial_weights)

    def test_zero_learning_rate_with_unit_initial_weight_returns_static(self) -> None:
        static = np.array([[2.0, 4.0], [6.0, 8.0]], dtype=np.float64)
        anchor = np.zeros_like(static)
        true = np.ones_like(static)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            prediction, weights = router_module.online_anchor_prediction(
                static, anchor, true, scale=1.0, eta=0.0, initial=1.0
            )
        np.testing.assert_array_equal(prediction, static)
        np.testing.assert_array_equal(weights, np.ones(len(static)))

    def test_current_target_does_not_change_current_prediction(self) -> None:
        static = np.array([[2.0, 2.0], [4.0, 4.0], [6.0, 6.0]], dtype=np.float64)
        anchor = np.zeros_like(static)
        true_a = np.array([[0.0, 0.0], [2.0, 2.0], [2.0, 2.0]])
        true_b = np.array([[100.0, 100.0], [2.0, 2.0], [2.0, 2.0]])
        pred_a, _ = router_module.online_anchor_prediction(
            static, anchor, true_a, scale=1.0, eta=5.0, initial=0.5
        )
        pred_b, _ = router_module.online_anchor_prediction(
            static, anchor, true_b, scale=1.0, eta=5.0, initial=0.5
        )
        np.testing.assert_array_equal(pred_a[0], pred_b[0])
        self.assertFalse(np.allclose(pred_a[1:], pred_b[1:]))


if __name__ == "__main__":
    unittest.main()
