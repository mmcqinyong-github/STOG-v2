"""Merge v3 runs and compute seed-aware moving-block paired comparisons."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "TNNLS" / "experiments" / "results" / "anchor_router_v3"
PRED = ROOT / "Experiments" / "results" / "preds_v3"
MARKETS = ["NP", "PJM", "BE", "FR", "DE"]
SEEDS = [2021, 42, 3407, 7, 12345]


def moving_block_interval(values: np.ndarray, block: int = 168, draws: int = 10000) -> tuple[float, float]:
    """Percentile interval; values is [time, seed], all paired at each origin."""
    rng = np.random.default_rng(20261215)
    n = len(values)
    starts = np.arange(0, n, block)
    boot_sum = np.zeros((draws, values.shape[1]), dtype=np.float64)
    count = 0
    for start in starts:
        length = min(block, n - start)
        idx = (rng.integers(0, n - length + 1, size=draws)[:, None] + np.arange(length)[None, :])
        boot_sum += values[idx].sum(axis=1)
        count += length
    means = boot_sum.mean(axis=1) / count
    return tuple(np.quantile(means, [0.025, 0.975]))


def main() -> None:
    frames = [pd.read_csv(RESULT / "anchor_router_metrics_dev.csv"),
              pd.read_csv(RESULT / "anchor_router_metrics.csv")]
    metrics = pd.concat(frames, ignore_index=True)
    assert not metrics.duplicated(["market", "seed", "method"]).any()
    assert set(metrics.seed) == set(SEEDS)
    assert len(metrics) == len(MARKETS) * len(SEEDS) * metrics.method.nunique()
    metrics.to_csv(RESULT / "anchor_router_metrics_all_seeds.csv", index=False)
    configs = json.loads((RESULT / "configs_dev.json").read_text()) + json.loads((RESULT / "configs.json").read_text())
    (RESULT / "configs_all_seeds.json").write_text(json.dumps(configs, indent=2), encoding="utf-8")

    summaries = []
    paired = []
    for market in MARKETS:
        with np.load(PRED / f"meta_{market}.npz") as meta:
            true = meta["test_true"]
        with np.load(PRED / f"{market}_LEAR.npz") as data:
            lear = data["test_pred"]
        se_lear = np.mean((lear - true) ** 2, axis=1)
        arrays = {}
        for method, key in [("ASOR_static", "se_static"), ("ASOR_online", "se_online"),
                            ("R_corrected_fixedK", "se_fixedk")]:
            values = []
            for seed in SEEDS:
                with np.load(RESULT / "blocks" / f"{market}_{seed}.npz") as block:
                    assert np.array_equal(block["test_true"], true)
                    values.append(block[key])
            arrays[method] = np.stack(values, axis=1)
            difference = arrays[method] - se_lear[:, None]
            low, high = moving_block_interval(difference)
            seed_differences = difference.mean(axis=0)
            paired.append({"market": market, "comparison": f"{method}-LEAR",
                           "delta_mse": float(difference.mean()),
                           "seed_delta_sd": float(seed_differences.std(ddof=1)),
                           "seed_delta_min": float(seed_differences.min()),
                           "seed_delta_max": float(seed_differences.max()),
                           "block_ci_low": float(low), "block_ci_high": float(high),
                           "block_hours": 168, "n_independent_test_windows": len(true),
                           "n_seed_repetitions": len(SEEDS), "bootstrap_draws": 10000})
        for method in ["ASOR_static", "ASOR_online"]:
            gates, online_weights, selections = [], [], []
            for seed in SEEDS:
                with np.load(RESULT / "blocks" / f"{market}_{seed}.npz") as block:
                    gates.append(block["gate_static"])
                    online_weights.append(block["weight_online"])
                    selections.append(block["topk"])
            summaries.append({"market": market, "method": method,
                              "mean_static_gate": float(np.mean(gates)),
                              "static_gate_nonzero_fraction": float(np.mean(np.asarray(gates) > 1e-6)),
                              "mean_online_router_weight": float(np.mean(online_weights)),
                              "pure_online_fallback_fraction": float(np.mean(np.asarray(online_weights) == 1.0)),
                              "lear_topk_fraction": float(np.mean(np.concatenate([s.ravel() for s in selections]) == 20))})
    pd.DataFrame(paired).to_csv(RESULT / "paired_block_bootstrap.csv", index=False)
    pd.DataFrame(summaries).to_csv(RESULT / "routing_diagnostics.csv", index=False)
    print(metrics.groupby("method").test_mse.agg(["mean", "std"]).to_string())
    print(pd.DataFrame(paired).to_string(index=False))
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()
