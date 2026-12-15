"""Time-resolved diagnostics for fixed-share gains under overlapping windows."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_anchor_router_v3 import MARKETS, load_block, mse
from fusion_baselines import online_expert_aggregation
from analyze_anchor_results import SEEDS, moving_block_interval

ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "TNNLS" / "experiments" / "results"
BASE = RESULT / "fusion_baselines"
ANCHOR = RESULT / "anchor_router_v3"


def persistence_prediction(errors: np.ndarray, pred: np.ndarray, lag: int) -> np.ndarray:
    """At t use the expert with lowest realized error at t-lag; never current error."""
    n = errors.shape[1]
    leader = np.argmin(errors, axis=0)
    output = np.empty_like(pred[0], dtype=np.float64)
    for t in range(n):
        selected = leader[max(0, t - lag)]
        output[t] = pred[selected, t]
    return output


def main() -> None:
    configs = json.loads((BASE / "configs_dev.json").read_text()) + json.loads((BASE / "configs.json").read_text())
    configs = {(row["market"], row["seed"]): row for row in configs}
    rows, intervals, early_late = [], [], []
    for market in MARKETS:
        differences = {key: [] for key in ["FixedShare-LEAR", "Hedge-LEAR", "FixedShare-ASOR_online"]}
        for seed in SEEDS:
            meta, _, val_pred, test_pred, val_true, test_true = load_block(market, seed)
            val_mse = np.mean((val_pred - val_true[None]) ** 2, axis=(1, 2))
            scale = float(np.median(np.mean((val_pred[np.argmin(val_mse)] - val_true) ** 2, axis=1)) + 1e-8)
            config = configs[(market, seed)]["online_selected"]
            prediction, weights = online_expert_aggregation(
                test_pred, test_true, config["eta"], config["share"], scale=scale)
            test_err = np.mean((test_pred - test_true[None]) ** 2, axis=2)
            previous = persistence_prediction(test_err, test_pred, 1)
            daily = persistence_prediction(test_err, test_pred, 24)
            se_fixed = np.mean((prediction - test_true) ** 2, axis=1)
            se_lear = np.mean((test_pred[-1] - test_true) ** 2, axis=1)
            with np.load(BASE / "blocks" / f"{market}_{seed}.npz") as block:
                se_hedge = block["se_Hedge"]
                assert np.allclose(se_fixed, block["se_FixedShare"], rtol=1e-5, atol=1e-5)
            with np.load(ANCHOR / "blocks" / f"{market}_{seed}.npz") as block:
                se_anchor = block["se_online"]
            differences["FixedShare-LEAR"].append(se_fixed - se_lear)
            differences["Hedge-LEAR"].append(se_hedge - se_lear)
            differences["FixedShare-ASOR_online"].append(se_fixed - se_anchor)
            leader = np.argmax(weights, axis=1)
            lag_leader = np.argmin(test_err, axis=0)
            for method, value in [("Persistence-1", mse(previous, test_true)),
                                  ("Persistence-24", mse(daily, test_true))]:
                rows.append({"market": market, "seed": seed, "method": method, "test_mse": value})
            rows.append({"market": market, "seed": seed, "method": "FixedShare_diagnostics",
                         "test_mse": float(se_fixed.mean()),
                         "effective_experts": float(np.mean(1.0 / np.sum(weights ** 2, axis=1))),
                         "mean_max_weight": float(np.max(weights, axis=1).mean()),
                         "leader_switch_fraction": float(np.mean(leader[1:] != leader[:-1])),
                         "leader_equals_previous_best": float(np.mean(leader[1:] == lag_leader[:-1]))})
            n = len(test_true)
            for segment, sl in [("first_20pct", slice(0, n // 5)), ("last_20pct", slice(4 * n // 5, n))]:
                early_late.append({"market": market, "seed": seed, "segment": segment,
                                   "fixedshare_mse": float(se_fixed[sl].mean()),
                                   "lear_mse": float(se_lear[sl].mean()),
                                   "delta_mse": float((se_fixed[sl] - se_lear[sl]).mean())})
        for comparison, parts in differences.items():
            array = np.stack(parts, axis=1)
            low, high = moving_block_interval(array)
            intervals.append({"market": market, "comparison": comparison,
                              "delta_mse": float(array.mean()), "block_ci_low": low, "block_ci_high": high,
                              "block_hours": 168, "n_independent_test_windows": array.shape[0],
                              "n_seed_repetitions": len(SEEDS), "bootstrap_draws": 10000})
    pd.DataFrame(rows).to_csv(BASE / "online_mechanism_diagnostics.csv", index=False)
    pd.DataFrame(intervals).to_csv(BASE / "paired_block_bootstrap.csv", index=False)
    pd.DataFrame(early_late).to_csv(BASE / "early_late_diagnostics.csv", index=False)
    print(pd.DataFrame(rows).groupby("method").test_mse.mean().to_string())
    print(pd.DataFrame(intervals).to_string(index=False))
    print(pd.DataFrame(early_late).groupby(["market", "segment"]).delta_mse.mean().to_string())


if __name__ == "__main__":
    main()
