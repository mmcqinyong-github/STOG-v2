"""Evaluate frozen routers and aggregation baselines with deployable label timing.

Both protocols are computed from the same static router pass. No test metric is
used for model or hyperparameter selection. See CAUSAL_PROTOCOL.md.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_anchor_results import MARKETS, SEEDS
from fusion_baselines import (causal_persistence_prediction,
                              delayed_online_expert_aggregation,
                              static_topk_prediction)
from run_anchor_router_v3 import (ONLINE_INITIAL_WEIGHTS, POOL, PROBE_IDX,
                                  HistGradientBoostingRegressor,
                                  delayed_online_anchor_prediction,
                                  gated_anchor_prediction, load_block, mse,
                                  sparse_prediction)

ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "TNNLS" / "experiments" / "results"
ANCHOR = RESULT / "anchor_router_v3"
BASE = RESULT / "fusion_baselines"
OUT = RESULT / "causal_protocols"
PROTOCOLS = {
    "daily": {"stride": 24, "delay": 1, "block_origins": 7},
    "hourly_delayed": {"stride": 1, "delay": 24, "block_origins": 168},
}


def static_router_outputs(meta, train_err, val_pred, test_pred, val_true, config):
    """Reproduce the frozen v3 static router without reading test targets."""
    x_train = meta["feat_train"][:, PROBE_IDX]
    mean, std = x_train.mean(axis=0), x_train.std(axis=0) + 1e-8
    x_train = (x_train - mean) / std
    x_val = (meta["feat_val"][:, PROBE_IDX] - mean) / std
    x_test = (meta["feat_test"][:, PROBE_IDX] - mean) / std
    y_train = np.log(train_err + 1e-8)
    y_train -= y_train.mean(axis=1, keepdims=True)
    subset = np.random.RandomState(0).choice(
        len(x_train), size=min(20000, len(x_train)), replace=False)
    val_dynamic, test_dynamic = [], []
    for expert in range(len(POOL)):
        model = HistGradientBoostingRegressor(
            max_iter=120, max_depth=6, learning_rate=0.08, random_state=0)
        model.fit(x_train[subset], y_train[subset, expert])
        val_dynamic.append(model.predict(x_val))
        test_dynamic.append(model.predict(x_test))
    val_dynamic = np.stack(val_dynamic, axis=1)
    test_dynamic = np.stack(test_dynamic, axis=1)
    val_mse = np.mean((val_pred - val_true[None]) ** 2, axis=(1, 2))
    z_val = (np.log(val_mse) - np.log(val_mse).mean()) / (np.log(val_mse).std() + 1e-8)
    anchor = POOL.index(config["anchor"])
    static = config["static"]
    vp, _, _, _, _ = gated_anchor_prediction(
        val_pred, val_dynamic + static["lam"] * z_val[None, :], anchor,
        static["k"], static["tau"], static["amplitude"], static["delta"])
    tp, gate, _, _, _ = gated_anchor_prediction(
        test_pred, test_dynamic + static["lam"] * z_val[None, :], anchor,
        static["k"], static["tau"], static["amplitude"], static["delta"])
    fixed_val, _, _ = sparse_prediction(
        val_pred, val_dynamic + config["corrected_fixedK_lambda"] * z_val[None, :], 3, 1.0)
    fixed_test, _, _ = sparse_prediction(
        test_pred, test_dynamic + config["corrected_fixedK_lambda"] * z_val[None, :], 3, 1.0)
    return anchor, vp, tp, gate, fixed_val, fixed_test


def evaluate_protocol(name, stride, delay, meta, val_pred, test_pred, val_true,
                      test_true, anchor, router_val, router_test, gate,
                      fixed_val, fixed_test, baseline_block):
    val_idx = np.arange(0, len(val_true), stride)
    test_idx = np.arange(0, len(test_true), stride)
    vp, tp = val_pred[:, val_idx], test_pred[:, test_idx]
    vy, ty = val_true[val_idx], test_true[test_idx]
    anchor_val, anchor_test = vp[anchor], tp[anchor]
    rv, rt = router_val[val_idx], router_test[test_idx]
    val_mse = np.mean((vp - vy[None]) ** 2, axis=(1, 2))
    scale = float(np.median(np.mean((anchor_val - vy) ** 2, axis=1)) + 1e-8)

    topk_options = []
    for k in [1, 2, 3, 5, 10, len(POOL)]:
        val_combined, _ = static_topk_prediction(vp, val_mse, k)
        test_combined, _ = static_topk_prediction(tp, val_mse, k)
        topk_options.append((mse(val_combined, vy), k, test_combined))
    _, selected_k, topk_test = min(topk_options, key=lambda row: row[0])

    online = {}
    online_configs = {}
    online_weights = {}
    for family, shares in [("Hedge", [0.0]), ("FixedShare", [0.01, 0.1])]:
        options = []
        for share in shares:
            for eta in [0.1, 1.0, 10.0, 100.0]:
                val_combined, _ = delayed_online_expert_aggregation(
                    vp, vy, eta, share, scale=scale, delay=delay)
                options.append((mse(val_combined, vy), eta, share))
        _, eta, share = min(options, key=lambda row: row[0])
        online[family], online_weights[family] = delayed_online_expert_aggregation(
            tp, ty, eta, share, scale=scale, delay=delay)
        online_configs[family] = {"eta": eta, "share": share}

    anchor_options = []
    for eta in [0.0, 1.0, 5.0, 10.0, 20.0]:
        for initial in ONLINE_INITIAL_WEIGHTS:
            val_combined, _ = delayed_online_anchor_prediction(
                rv, anchor_val, vy, scale, eta, initial, delay=delay)
            anchor_options.append((mse(val_combined, vy), eta, initial))
    _, anchor_eta, anchor_initial = min(anchor_options, key=lambda row: row[0])
    anchored_online, anchored_weight = delayed_online_anchor_prediction(
        rt, anchor_test, ty, scale, anchor_eta, anchor_initial, delay=delay)
    persistence, selected = causal_persistence_prediction(tp, ty, delay=delay)

    predictions = {
        "Mean": np.mean(tp, axis=0),
        "Median": np.median(tp, axis=0),
        "LEAR": tp[-1],
        "B1_any": anchor_test,
        "Static_TopK": topk_test,
        "R_corrected_fixedK": fixed_test[test_idx],
        "ASOR_static": rt,
        "ASOR_online": anchored_online,
        "Hedge": online["Hedge"],
        "FixedShare": online["FixedShare"],
        "Persistence": persistence,
        "Oracle": None,
    }
    rows = []
    block = {"test_true": ty.astype(np.float32), "origins": test_idx.astype(np.int32),
             "weight_FixedShare": online_weights["FixedShare"].astype(np.float32),
             "weight_Hedge": online_weights["Hedge"].astype(np.float32),
             "weight_ASOR_online": anchored_weight.astype(np.float32),
             "gate_ASOR_static": gate[test_idx].astype(np.float32),
             "selected_Persistence": selected.astype(np.int16)}
    test_errors = np.mean((tp - ty[None]) ** 2, axis=2)
    for method, prediction in predictions.items():
        if prediction is None:
            squared = test_errors.min(axis=0)
            # Absolute-error oracle is reported separately from the MSE oracle.
            absolute = np.min(np.mean(np.abs(tp - ty[None]), axis=2), axis=0)
        else:
            error = prediction - ty
            squared = np.mean(error ** 2, axis=1)
            absolute = np.mean(np.abs(error), axis=1)
        rows.append({"protocol": name, "method": method,
                     "test_mse": float(squared.mean()), "test_mae": float(absolute.mean()),
                     "n_test_origins": len(ty), "n_horizon_hours": ty.shape[1]})
        block[f"se_{method}"] = squared.astype(np.float32)
        block[f"ae_{method}"] = absolute.astype(np.float32)
    # The static TimeFuse-lite arm was fitted without any online test labels.
    for method in ["TimeFuse_lite"]:
        squared = baseline_block[f"se_{method}"][test_idx].astype(np.float64)
        absolute = baseline_block[f"ae_{method}"][test_idx].astype(np.float64)
        rows.append({"protocol": name, "method": method,
                     "test_mse": float(squared.mean()), "test_mae": float(absolute.mean()),
                     "n_test_origins": len(ty), "n_horizon_hours": ty.shape[1]})
        block[f"se_{method}"] = squared.astype(np.float32)
        block[f"ae_{method}"] = absolute.astype(np.float32)
    config = {"protocol": name, "stride": stride, "delay": delay,
              "scale": scale, "topk": selected_k, "online": online_configs,
              "anchor_online": {"eta": anchor_eta, "initial": anchor_initial},
              "validation_origins": len(val_idx), "test_origins": len(test_idx)}
    return rows, config, block


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "blocks").mkdir(exist_ok=True)
    configs = {(row["market"], row["seed"]): row for row in
               json.loads((ANCHOR / "configs_all_seeds.json").read_text())}
    all_rows, all_configs = [], []
    for market in MARKETS:
        for seed in SEEDS:
            started = time.time()
            meta, train_err, val_pred, test_pred, val_true, test_true = load_block(market, seed)
            anchor, rv, rt, gate, fv, ft = static_router_outputs(
                meta, train_err, val_pred, test_pred, val_true, configs[(market, seed)])
            with np.load(BASE / "blocks" / f"{market}_{seed}.npz") as baseline_block:
                for name, protocol in PROTOCOLS.items():
                    rows, config, block = evaluate_protocol(
                        name, protocol["stride"], protocol["delay"], meta,
                        val_pred, test_pred, val_true, test_true, anchor, rv, rt,
                        gate, fv, ft, baseline_block)
                    for row in rows:
                        row.update({"market": market, "seed": seed})
                    config.update({"market": market, "seed": seed,
                                   "elapsed_seconds_shared_static_pass": time.time() - started})
                    np.savez_compressed(OUT / "blocks" / f"{name}_{market}_{seed}.npz", **block)
                    all_rows.extend(rows)
                    all_configs.append(config)
                    pd.DataFrame(all_rows).to_csv(OUT / "causal_metrics.csv", index=False)
                    (OUT / "causal_configs.json").write_text(
                        json.dumps(all_configs, indent=2), encoding="utf-8")
                    print("CAUSAL_BLOCK_DONE", market, seed, name,
                          json.dumps(config), flush=True)
    frame = pd.DataFrame(all_rows)
    print(frame.groupby(["protocol", "method"])[["test_mse", "test_mae"]].mean().to_string())


if __name__ == "__main__":
    main()
