"""Post hoc mechanism audit: causal winner persistence versus online aggregation.

This analysis does not alter or retune any frozen forecaster. It adds a deliberately
simple causal comparator that selects the expert with lowest realized loss in the
previous complete 24-hour window. Intervals are paired moving-block intervals;
the reported window count is the number of overlapping test windows, not an
independent-sample count.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from analyze_anchor_results import MARKETS, SEEDS, moving_block_interval
from diagnose_online_baselines import persistence_prediction
from run_anchor_router_v3 import load_block

ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "TNNLS" / "experiments" / "results"
BASE = RESULT / "fusion_baselines"
ANCHOR = RESULT / "anchor_router_v3"


def main() -> None:
    metrics: list[dict] = []
    intervals: list[dict] = []
    for market in MARKETS:
        differences: dict[str, list[np.ndarray]] = {
            "Persistence1-LEAR": [],
            "Persistence1-FixedShare": [],
            "Persistence1-Hedge": [],
            "Persistence1-ASOR_online": [],
            "Persistence24-FixedShare": [],
        }
        for seed in SEEDS:
            _, _, _, test_pred, _, test_true = load_block(market, seed)
            test_err = np.mean((test_pred - test_true[None]) ** 2, axis=2)
            predictions = {
                "Persistence1": persistence_prediction(test_err, test_pred, 1),
                "Persistence24": persistence_prediction(test_err, test_pred, 24),
            }
            with np.load(BASE / "blocks" / f"{market}_{seed}.npz") as block:
                assert np.array_equal(block["test_true"], test_true)
                se = {name: block[f"se_{name}"].astype(np.float64)
                      for name in ["LEAR", "FixedShare", "Hedge"]}
            with np.load(ANCHOR / "blocks" / f"{market}_{seed}.npz") as block:
                assert np.array_equal(block["test_true"], test_true)
                se["ASOR_online"] = block["se_online"].astype(np.float64)
            for name, prediction in predictions.items():
                error = prediction - test_true
                se[name] = np.mean(error ** 2, axis=1)
                metrics.append({
                    "market": market,
                    "seed": seed,
                    "method": name,
                    "test_mse": float(np.mean(error ** 2)),
                    "test_mae": float(np.mean(np.abs(error))),
                    "n_test_windows": len(test_true),
                })
            for name in ["LEAR", "FixedShare", "Hedge", "ASOR_online"]:
                differences[f"Persistence1-{name}"].append(se["Persistence1"] - se[name])
            differences["Persistence24-FixedShare"].append(se["Persistence24"] - se["FixedShare"])
        for comparison, parts in differences.items():
            values = np.stack(parts, axis=1)
            low, high = moving_block_interval(values)
            seed_differences = values.mean(axis=0)
            intervals.append({
                "market": market,
                "comparison": comparison,
                "delta_mse": float(values.mean()),
                "seed_delta_sd": float(seed_differences.std(ddof=1)),
                "seed_delta_min": float(seed_differences.min()),
                "seed_delta_max": float(seed_differences.max()),
                "block_ci_low": low,
                "block_ci_high": high,
                "block_hours": 168,
                "n_overlapping_test_windows": values.shape[0],
                "n_seed_repetitions": len(SEEDS),
                "bootstrap_draws": 10000,
            })
    metric_frame = pd.DataFrame(metrics)
    interval_frame = pd.DataFrame(intervals)
    metric_frame.to_csv(BASE / "persistence_metrics.csv", index=False)
    interval_frame.to_csv(BASE / "persistence_paired_block_bootstrap.csv", index=False)
    summary = metric_frame.groupby("method")[["test_mse", "test_mae"]].mean()
    summary.to_csv(BASE / "persistence_summary.csv")
    print(summary.to_string())
    print(metric_frame.groupby(["market", "method"]).test_mse.mean().unstack().to_string())
    print(interval_frame.to_string(index=False))


if __name__ == "__main__":
    main()
