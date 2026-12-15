"""Analyze completed causal evaluations without changing any fitted method.

The script consumes only the frozen causal-protocol outputs. It reports all
markets and methods, computes paired moving-block percentile intervals over
origins (seeds remain paired), and audits concentration and switching. These
intervals quantify temporal sampling uncertainty, not uncertainty from an
independent sample of markets or domains.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_anchor_results import MARKETS, SEEDS, moving_block_interval

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "TNNLS" / "experiments" / "results" / "causal_protocols"
METHODS = ["LEAR", "B1_any", "Mean", "Median", "Static_TopK",
           "R_corrected_fixedK", "ASOR_static", "ASOR_online", "Hedge",
           "FixedShare", "Persistence", "TimeFuse_lite", "Oracle"]
EXPECTED = {
    "daily": {"origins": 436, "block": 7},
    "hourly_delayed": {"origins": 10446, "block": 168},
}


def diagnostics(protocol: str, market: str) -> dict[str, float | str]:
    effective, maximum, switches, lear_share, persistence_switch = [], [], [], [], []
    agreement, router_weight, gate = [], [], []
    for seed in SEEDS:
        with np.load(OUT / "blocks" / f"{protocol}_{market}_{seed}.npz") as block:
            w = block["weight_FixedShare"].astype(np.float64)
            selected = block["selected_Persistence"]
            delay = 1 if protocol == "daily" else 24
            effective.append(1.0 / np.sum(w ** 2, axis=1))
            maximum.append(w.max(axis=1))
            leader = w.argmax(axis=1)
            switches.append(np.mean(leader[delay + 1:] != leader[delay:-1]))
            lear_share.append(np.mean(leader[delay:] == 20))
            persistence_switch.append(np.mean(selected[delay + 1:] != selected[delay:-1]))
            agreement.append(np.mean(leader[delay:] == selected[delay:]))
            router_weight.append(block["weight_ASOR_online"].astype(np.float64))
            gate.append(block["gate_ASOR_static"].astype(np.float64))
    return {
        "protocol": protocol, "market": market,
        "fixed_share_effective_experts": float(np.mean(effective)),
        "fixed_share_mean_max_weight": float(np.mean(maximum)),
        "fixed_share_leader_switch_rate": float(np.mean(switches)),
        "fixed_share_lear_leader_fraction": float(np.mean(lear_share)),
        "fixed_share_persistence_agreement": float(np.mean(agreement)),
        "persistence_winner_switch_rate": float(np.mean(persistence_switch)),
        "asor_online_router_weight": float(np.mean(router_weight)),
        "asor_static_gate": float(np.mean(gate)),
        "asor_static_gate_nonzero_fraction": float(np.mean(np.asarray(gate) > 1e-6)),
    }


def main() -> None:
    metric_path = OUT / "causal_metrics.csv"
    frame = pd.read_csv(metric_path)
    expected_rows = len(MARKETS) * len(SEEDS) * len(EXPECTED) * len(METHODS)
    assert len(frame) == expected_rows, f"Incomplete run: {len(frame)} != {expected_rows}"
    key = ["protocol", "market", "seed", "method"]
    assert not frame.duplicated(key).any()
    assert set(frame.protocol) == set(EXPECTED)
    assert set(frame.market) == set(MARKETS)
    assert set(frame.seed) == set(SEEDS)
    assert set(frame.method) == set(METHODS)
    assert np.isfinite(frame[["test_mse", "test_mae"]].to_numpy()).all()
    assert (frame.test_mse >= 0).all() and (frame.test_mae >= 0).all()
    for protocol, spec in EXPECTED.items():
        origins = frame.loc[frame.protocol == protocol, "n_test_origins"].unique()
        assert origins.tolist() == [spec["origins"]]
        assert (frame.loc[frame.protocol == protocol, "n_horizon_hours"] == 24).all()
    configs = json.loads((OUT / "causal_configs.json").read_text(encoding="utf-8"))
    assert len(configs) == len(MARKETS) * len(SEEDS) * len(EXPECTED)
    block_paths = list((OUT / "blocks").glob("*.npz"))
    assert len(block_paths) == len(MARKETS) * len(SEEDS) * len(EXPECTED)

    # Verify that each saved per-origin error reconstructs the exported metric.
    for protocol in EXPECTED:
        for market in MARKETS:
            reference_truth = None
            for seed in SEEDS:
                path = OUT / "blocks" / f"{protocol}_{market}_{seed}.npz"
                with np.load(path) as block:
                    assert len(block["origins"]) == EXPECTED[protocol]["origins"]
                    subset = frame[(frame.protocol == protocol) & (frame.market == market)
                                   & (frame.seed == seed)]
                    for method in METHODS:
                        row = subset[subset.method == method]
                        assert len(row) == 1
                        se = block[f"se_{method}"].astype(np.float64)
                        ae = block[f"ae_{method}"].astype(np.float64)
                        assert np.isclose(se.mean(), row.test_mse.iloc[0], rtol=1e-5, atol=1e-6)
                        assert np.isclose(ae.mean(), row.test_mae.iloc[0], rtol=1e-5, atol=1e-6)
                    if reference_truth is None:
                        reference_truth = block["test_true"].copy()
                    else:
                        assert np.array_equal(block["test_true"], reference_truth)

    grouped = frame.groupby(["protocol", "market", "method"], sort=False)
    summary = grouped[["test_mse", "test_mae"]].agg(["mean", "std"]).reset_index()
    summary.columns = ["_".join(x).rstrip("_") for x in summary.columns]
    lear = frame[frame.method == "LEAR"].set_index(["protocol", "market", "seed"]).test_mse
    frame["relative_mse_to_lear"] = frame.apply(
        lambda r: r.test_mse / lear.loc[(r.protocol, r.market, r.seed)] - 1.0, axis=1)
    relative = frame.groupby(["protocol", "method"], sort=False).agg(
        mean_relative_mse_to_lear=("relative_mse_to_lear", "mean"),
        mean_test_mse=("test_mse", "mean"), sd_seed_test_mse=("test_mse", "std"),
        mean_test_mae=("test_mae", "mean")).reset_index()
    summary.to_csv(OUT / "summary_by_protocol_market.csv", index=False)
    relative.to_csv(OUT / "summary_by_protocol.csv", index=False)

    comparisons = [(m, ref) for m, ref in
                   [("FixedShare", "LEAR"), ("Hedge", "LEAR"),
                    ("Persistence", "LEAR"), ("ASOR_online", "LEAR"),
                    ("ASOR_static", "LEAR"), ("R_corrected_fixedK", "LEAR"),
                    ("Static_TopK", "LEAR"), ("FixedShare", "ASOR_static"),
                    ("Hedge", "ASOR_static"), ("Persistence", "ASOR_static"),
                    ("ASOR_online", "ASOR_static")]]
    intervals = []
    for protocol, spec in EXPECTED.items():
        for market in MARKETS:
            arrays: dict[str, np.ndarray] = {}
            for seed in SEEDS:
                with np.load(OUT / "blocks" / f"{protocol}_{market}_{seed}.npz") as block:
                    for method in set(sum(([a, b] for a, b in comparisons), [])):
                        arrays.setdefault(method, []).append(block[f"se_{method}"].astype(np.float64))
            arrays = {method: np.stack(parts, axis=1) for method, parts in arrays.items()}
            for method, reference in comparisons:
                difference = arrays[method] - arrays[reference]
                low, high = moving_block_interval(difference, block=spec["block"], draws=10000)
                seed_delta = difference.mean(axis=0)
                intervals.append({
                    "protocol": protocol, "market": market,
                    "comparison": f"{method}-{reference}",
                    "delta_mse": float(difference.mean()),
                    "seed_delta_sd": float(seed_delta.std(ddof=1)),
                    "seed_delta_min": float(seed_delta.min()),
                    "seed_delta_max": float(seed_delta.max()),
                    "block_ci_low": low, "block_ci_high": high,
                    "block_origins": spec["block"], "n_test_origins": len(difference),
                    "n_seed_repetitions": len(SEEDS), "bootstrap_draws": 10000,
                })
    pd.DataFrame(intervals).to_csv(OUT / "paired_block_bootstrap.csv", index=False)
    diag = pd.DataFrame([diagnostics(p, m) for p in EXPECTED for m in MARKETS])
    diag.to_csv(OUT / "aggregation_diagnostics.csv", index=False)
    pd.DataFrame(configs).to_json(OUT / "causal_configs_validated.json", orient="records", indent=2)

    for protocol in EXPECTED:
        print(f"\n=== {protocol}: MSE averaged over five seeds ===")
        table = summary[summary.protocol == protocol].pivot(
            index="market", columns="method", values="test_mse_mean")
        print(table[METHODS].round(4).to_string())
        print(f"\n=== {protocol}: relative MSE to LEAR (%) ===")
        print(frame[frame.protocol == protocol].groupby("method").relative_mse_to_lear.mean()
              .mul(100).round(2).to_string())
    print("\nDiagnostics:\n", diag.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
