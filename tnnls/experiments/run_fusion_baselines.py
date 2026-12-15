"""Run fusion baselines on the frozen v3 prediction caches.

TimeFuse-lite uses the official linear softmax prediction map but only the 12
cached window statistics and an L-BFGS MSE implementation; it is not presented
as a reproduction of TimeFuse's published numbers or full 24-feature pipeline.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from run_anchor_router_v3 import MARKETS, OUT_DIR, PRED_DIR, load_block, mse
from fusion_baselines import (linear_softmax_weights, online_expert_aggregation,
                              static_topk_prediction, train_linear_fusor)

BASELINE_DIR = OUT_DIR.parent / "fusion_baselines"


def compute_baselines(market: str, seed: int) -> tuple[list[dict], dict]:
    started = time.time()
    meta, train_err, val_pred, test_pred, val_true, test_true = load_block(market, seed)
    val_mse = np.mean((val_pred - val_true[None]) ** 2, axis=(1, 2))
    anchor = int(np.argmin(val_mse))
    scale = float(np.median(np.mean((val_pred[anchor] - val_true) ** 2, axis=1)) + 1e-8)
    predictions = {
        "Mean": np.mean(test_pred, axis=0),
        "Median": np.median(test_pred, axis=0),
        "LEAR": test_pred[-1],
    }

    topk_options = []
    for k in [1, 2, 3, 5, 10, len(val_pred)]:
        vp, _ = static_topk_prediction(val_pred, val_mse, k)
        tp, _ = static_topk_prediction(test_pred, val_mse, k)
        topk_options.append((mse(vp, val_true), k, tp))
    _, selected_k, predictions["Static_TopK"] = min(topk_options, key=lambda item: item[0])

    online_options = []
    for share in [0.0, 0.01, 0.1]:
        for eta in [0.1, 1.0, 10.0, 100.0]:
            vp, _ = online_expert_aggregation(val_pred, val_true, eta, share, scale=scale)
            tp, _ = online_expert_aggregation(test_pred, test_true, eta, share, scale=scale)
            online_options.append((mse(vp, val_true), eta, share, tp))
    _, eta, share, online_prediction = min(online_options, key=lambda item: item[0])
    predictions["FixedShare" if share else "Hedge"] = online_prediction
    # Retain the other online family at its own independently selected setting.
    alternatives = [row for row in online_options if (row[2] > 0) != (share > 0)]
    _, alt_eta, alt_share, alt_prediction = min(alternatives, key=lambda item: item[0])
    predictions["FixedShare" if alt_share else "Hedge"] = alt_prediction

    all_features = np.concatenate([meta["feat_train"], meta["feat_val"], meta["feat_test"]])
    mean = meta["feat_train"].mean(axis=0)
    std = meta["feat_train"].std(axis=0) + 1e-8
    features = (all_features - mean) / std
    n_train = len(meta["feat_train"])
    n_val = len(meta["feat_val"])
    x_val = features[n_train:n_train + n_val]
    x_test = features[n_train + n_val:]
    split = int(0.8 * n_val)
    timefuse_options = []
    for weight_decay in [0.0, 1e-4]:
        coefficient, intercept, history = train_linear_fusor(
            x_val[:split], val_pred[:, :split], val_true[:split],
            x_val[split:], val_pred[:, split:], val_true[split:],
            weight_decay=weight_decay, max_epochs=300, patience=30, seed=0)
        weights = linear_softmax_weights(x_test, coefficient, intercept)
        prediction = np.einsum("ne,enh->nh", weights, test_pred)
        timefuse_options.append((history["best_validation_mse"], prediction, history,
                                 float(np.max(np.abs(weights.sum(axis=1) - 1)))))
    _, predictions["TimeFuse_lite"], timefuse_config, weight_error = min(
        timefuse_options, key=lambda item: item[0])

    rows = []
    block = {"test_true": test_true.astype(np.float32)}
    for method, prediction in predictions.items():
        error = prediction - test_true
        rows.append({"market": market, "seed": seed, "method": method,
                     "test_mse": float(np.mean(error ** 2)),
                     "test_mae": float(np.mean(np.abs(error))),
                     "n_test_windows": len(test_true)})
        block[f"se_{method}"] = np.mean(error ** 2, axis=1).astype(np.float32)
        block[f"ae_{method}"] = np.mean(np.abs(error), axis=1).astype(np.float32)
    config = {"market": market, "seed": seed, "topk": selected_k,
              "online_selected": {"eta": eta, "share": share},
              "online_alternative": {"eta": alt_eta, "share": alt_share},
              "timefuse_lite": timefuse_config, "timefuse_weight_sum_error": weight_error,
              "n_validation_fit": split, "n_validation_early_stop": n_val - split,
              "elapsed_seconds": time.time() - started}
    np.savez_compressed(BASELINE_DIR / "blocks" / f"{market}_{seed}.npz", **block)
    return rows, config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[2021])
    parser.add_argument("--markets", nargs="+", default=MARKETS)
    args = parser.parse_args()
    (BASELINE_DIR / "blocks").mkdir(parents=True, exist_ok=True)
    rows, configs = [], []
    for seed in args.seeds:
        for market in args.markets:
            block_rows, config = compute_baselines(market, seed)
            rows.extend(block_rows)
            configs.append(config)
            pd.DataFrame(rows).to_csv(BASELINE_DIR / "baseline_metrics.csv", index=False)
            (BASELINE_DIR / "configs.json").write_text(json.dumps(configs, indent=2), encoding="utf-8")
            print("BASELINE_BLOCK_DONE", json.dumps(config), flush=True)
            print(pd.DataFrame(block_rows)[["method", "test_mse", "test_mae"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
