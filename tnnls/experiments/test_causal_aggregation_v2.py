# [v2] Added when auditing TNNLS v1: explicit d=1 equivalence tests for both
# all-expert and two-expert delayed updaters, plus the original causal tests.
"""Regression tests for deployable label timing in online forecast aggregation."""
import unittest

import numpy as np

import fusion_baselines as fb
import run_anchor_router_v3 as ar


class CausalAggregationTests(unittest.TestCase):
    def test_delayed_aggregation_ignores_current_and_future_labels(self):
        function = getattr(fb, "delayed_online_expert_aggregation", None)
        self.assertIsNotNone(function, "a delayed-label aggregation API is required")
        rng = np.random.default_rng(7)
        pred = rng.normal(size=(3, 9, 4))
        true = rng.normal(size=(9, 4))
        changed = true.copy()
        changed[5:] += 1000.0
        original, original_weights = function(pred, true, 2.0, 0.1, scale=3.0, delay=2)
        mutated, mutated_weights = function(pred, changed, 2.0, 0.1, scale=3.0, delay=2)
        np.testing.assert_allclose(original[:6], mutated[:6], atol=0, rtol=0)
        np.testing.assert_allclose(original_weights[:6], mutated_weights[:6], atol=0, rtol=0)
        self.assertFalse(np.allclose(original[6:], mutated[6:]))

    def test_arrived_label_is_used_at_the_current_origin(self):
        pred = np.zeros((2, 3, 1))
        pred[1] = 10.0
        true = np.zeros((3, 1))
        _, weights = fb.delayed_online_expert_aggregation(
            pred, true, 100.0, 0.0, scale=1.0, delay=1)
        self.assertGreater(weights[1, 0], 0.99)

    def test_delayed_two_expert_aggregation_ignores_unarrived_labels(self):
        function = getattr(ar, "delayed_online_anchor_prediction", None)
        self.assertIsNotNone(function, "the anchored router also needs delayed labels")
        rng = np.random.default_rng(11)
        router = rng.normal(size=(9, 3))
        anchor = rng.normal(size=(9, 3))
        true = rng.normal(size=(9, 3))
        changed = true.copy()
        changed[4:] -= 5.0
        original, original_weights = function(router, anchor, true, 2.0, 3.0, 0.4, delay=3)
        mutated, mutated_weights = function(router, anchor, changed, 2.0, 3.0, 0.4, delay=3)
        np.testing.assert_allclose(original[:5], mutated[:5], atol=0, rtol=0)
        np.testing.assert_allclose(original_weights[:5], mutated_weights[:5], atol=0, rtol=0)
        self.assertFalse(np.allclose(original[5:], mutated[5:]))

    def test_causal_persistence_has_uniform_warmup_and_delayed_winner(self):
        function = getattr(fb, "causal_persistence_prediction", None)
        self.assertIsNotNone(function, "winner persistence needs an explicit warmup and delay")
        pred = np.ones((2, 5, 1))
        pred[1, 0] = 0.0
        pred[0, 1] = 0.0
        pred[1, 1] = 2.0
        true = np.zeros((5, 1))
        prediction, selected = function(pred, true, delay=2)
        np.testing.assert_allclose(prediction[:2], np.array([[0.5], [1.0]]))
        self.assertEqual(selected[2], 1)
        self.assertEqual(selected[3], 0)
        changed = true.copy()
        changed[2:] = 1000.0
        mutated, _ = function(pred, changed, delay=2)
        np.testing.assert_allclose(prediction[:3], mutated[:3], atol=0, rtol=0)

    def test_delay_one_matches_ordinary_prequential_all_expert(self):
        rng = np.random.default_rng(5)
        pred = rng.normal(size=(3, 7, 2))
        true = rng.normal(size=(7, 2))
        for share in (0.0, 0.1):
            ord_p, ord_w = fb.online_expert_aggregation(
                pred, true, eta=2.0, share=share, scale=3.0)
            del_p, del_w = fb.delayed_online_expert_aggregation(
                pred, true, 2.0, share, scale=3.0, delay=1)
            np.testing.assert_allclose(ord_p, del_p, atol=1e-12, rtol=0)
            np.testing.assert_allclose(ord_w, del_w, atol=1e-12, rtol=0)

    def test_delay_one_matches_ordinary_prequential_two_expert(self):
        rng = np.random.default_rng(6)
        router = rng.normal(size=(8, 2))
        anchor = rng.normal(size=(8, 2))
        true = rng.normal(size=(8, 2))
        ord_p, ord_w = ar.online_anchor_prediction(
            router, anchor, true, 2.5, 5.0, 0.4)
        del_p, del_w = ar.delayed_online_anchor_prediction(
            router, anchor, true, 2.5, 5.0, 0.4, delay=1)
        np.testing.assert_allclose(ord_p, del_p, atol=1e-12, rtol=0)
        np.testing.assert_allclose(ord_w, del_w, atol=1e-12, rtol=0)


if __name__ == "__main__":
    unittest.main()
