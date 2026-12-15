"""Validation-safe anchored spectral operator routing on cached V3 predictions.

Development seed: 2021. The remaining seeds must be run only after the algorithm
and candidate grid are frozen. Base learners are not retrained. The router is
fit on training windows only; all hyperparameters are selected on validation.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[2]
PRED_DIR = ROOT / "Experiments" / "results" / "preds_v3"
OUT_DIR = ROOT / "TNNLS" / "experiments" / "results" / "anchor_router_v3"
MARKETS = ["NP", "PJM", "BE", "FR", "DE"]
DEEP_IDS = ["M01", "M03", "M14", "M17", "M18", "M31", "M47", "M50", "M52",
            "M55", "M63", "M89", "M117", "M220", "M233", "N01", "N07", "N08", "N10"]
POOL = DEEP_IDS + ["MSTL", "LEAR"]
PROBE_IDX = [7, 10, 3, 11, 8]
ONLINE_INITIAL_WEIGHTS = [0.25, 0.5, 0.75, 1.0]


def load_block(market: str, seed: int):
    meta = np.load(PRED_DIR / f"meta_{market}.npz")
    val_true, test_true = meta["val_true"], meta["test_true"]
    val_pred = np.empty((len(POOL), *val_true.shape), np.float32)
    test_pred = np.empty((len(POOL), *test_true.shape), np.float32)
    train_err = []
    for i, expert in enumerate(POOL):
        suffix = "" if expert in ("MSTL", "LEAR") else f"_{seed}"
        with np.load(PRED_DIR / f"{market}_{expert}{suffix}.npz") as data:
            val_pred[i] = data["val_pred"]
            test_pred[i] = data["test_pred"]
            train_err.append(data["train_err"])
    return meta, np.stack(train_err, axis=1), val_pred, test_pred, val_true, test_true


def sparse_prediction(pred, score, k, tau):
    top = np.argsort(score, axis=1)[:, :k]
    selected_score = np.take_along_axis(score, top, axis=1)
    logw = -selected_score / tau
    logw -= logsumexp(logw, axis=1, keepdims=True)
    weights = np.exp(logw)
    ordered = np.transpose(pred, (1, 0, 2))
    selected = ordered[np.arange(score.shape[0])[:, None], top]
    return np.einsum("nk,nkh->nh", weights, selected), top, weights


def gated_anchor_prediction(pred, score, anchor, k, tau, amplitude, delta):
    router, top, weights = sparse_prediction(pred, score, k, tau)
    advantage = score[:, anchor] - score.min(axis=1)
    gate = amplitude * expit((advantage - delta) / 0.5)
    final = (1.0 - gate[:, None]) * pred[anchor] + gate[:, None] * router
    return final, gate, router, top, weights


def online_anchor_prediction(router, anchor_pred, true, scale, eta, initial=0.5):
    """Prequential two-expert aggregation; no current/future target is used."""
    n = router.shape[0]
    if initial == 1.0:
        return router.copy(), np.ones(n, np.float64)
    if initial == 0.0:
        return anchor_pred.copy(), np.zeros(n, np.float64)
    result = np.empty_like(router)
    weights = np.empty(n, np.float64)
    cumulative = np.zeros(2, np.float64)
    for t in range(n):
        logw = np.array([np.log(1.0 - initial), np.log(initial)]) - eta * cumulative
        logw -= logsumexp(logw)
        w = np.exp(logw)
        weights[t] = w[1]
        result[t] = w[0] * anchor_pred[t] + w[1] * router[t]
        losses = np.array([
            np.mean((anchor_pred[t] - true[t]) ** 2),
            np.mean((router[t] - true[t]) ** 2),
        ])
        bounded = losses / (losses + scale + 1e-12)
        cumulative += bounded
    return result, weights


def delayed_online_anchor_prediction(router, anchor_pred, true, scale, eta,
                                     initial=0.5, delay=24):
    """Two-expert aggregation using only complete label blocks available at t."""
    if not isinstance(delay, (int, np.integer)) or delay < 1:
        raise ValueError("delay must be a positive integer")
    if initial == 1.0:
        return router.copy(), np.ones(len(router), np.float64)
    if initial == 0.0:
        return anchor_pred.copy(), np.zeros(len(router), np.float64)
    result = np.empty_like(router)
    weights = np.empty(len(router), np.float64)
    cumulative = np.zeros(2, np.float64)
    for t in range(len(router)):
        arrived = t - delay
        if arrived >= 0:
            losses = np.array([
                np.mean((anchor_pred[arrived] - true[arrived]) ** 2),
                np.mean((router[arrived] - true[arrived]) ** 2),
            ])
            bounded = losses / (losses + scale + 1e-12)
            cumulative += bounded
        logw = np.array([np.log(1.0 - initial), np.log(initial)]) - eta * cumulative
        logw -= logsumexp(logw)
        w = np.exp(logw)
        weights[t] = w[1]
        result[t] = w[0] * anchor_pred[t] + w[1] * router[t]
    return result, weights


def mse(pred, true):
    return float(np.mean((pred - true) ** 2))


def compute_block(market, seed):
    started = time.time()
    meta, train_err, val_pred, test_pred, val_true, test_true = load_block(market, seed)
    val_err = ((val_pred - val_true[None]) ** 2).mean(axis=2)
    test_err = ((test_pred - test_true[None]) ** 2).mean(axis=2)
    val_mse = val_err.mean(axis=1)
    anchor = int(np.argmin(val_mse))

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
    z_val = (np.log(val_mse) - np.log(val_mse).mean()) / (np.log(val_mse).std() + 1e-8)

    candidates = []
    # Anchor-only candidates make standing still an explicit model-selection option.
    for lam in [0.0, 0.5, 1.0, 2.0]:
        val_score = val_dynamic + lam * z_val[None, :]
        test_score = test_dynamic + lam * z_val[None, :]
        for k in [1, 3, 5]:
            for tau in [0.5, 1.0]:
                for amplitude in [0.0, 0.25, 0.5, 0.75, 1.0]:
                    for delta in [-0.5, 0.0, 0.5]:
                        vp, vg, vr, _, _ = gated_anchor_prediction(
                            val_pred, val_score, anchor, k, tau, amplitude, delta)
                        candidates.append({
                            "lam": lam, "k": k, "tau": tau, "amplitude": amplitude,
                            "delta": delta, "val_mse": mse(vp, val_true),
                            "val_gate_mean": float(vg.mean()),
                        })
    best = min(candidates, key=lambda row: row["val_mse"])
    lam, k, tau = best["lam"], best["k"], best["tau"]
    val_score = val_dynamic + lam * z_val[None, :]
    test_score = test_dynamic + lam * z_val[None, :]
    vp, vg, vr, _, _ = gated_anchor_prediction(
        val_pred, val_score, anchor, k, tau, best["amplitude"], best["delta"])
    tp, tg, tr, top, top_weights = gated_anchor_prediction(
        test_pred, test_score, anchor, k, tau, best["amplitude"], best["delta"])

    # The online stage is also tuned without test targets.
    scale = float(np.median(np.mean((val_pred[anchor] - val_true) ** 2, axis=1)) + 1e-8)
    online_candidates = []
    for eta in [0.0, 1.0, 5.0, 10.0, 20.0]:
        for initial in ONLINE_INITIAL_WEIGHTS:
            op, ow = online_anchor_prediction(vp, val_pred[anchor], val_true, scale, eta, initial)
            online_candidates.append({"eta": eta, "initial": initial,
                                      "val_mse": mse(op, val_true), "val_weight": float(ow.mean())})
    online_best = min(online_candidates, key=lambda row: row["val_mse"])
    op, ow = online_anchor_prediction(tp, test_pred[anchor], test_true, scale,
                                      online_best["eta"], online_best["initial"])

    # Original fixed-K router, now with the corrected train-only scorer.
    original_candidates = []
    for lam in [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]:
        pv, _, _ = sparse_prediction(val_pred, val_dynamic + lam * z_val[None, :], 3, 1.0)
        original_candidates.append((mse(pv, val_true), lam))
    original_lam = min(original_candidates)[1]
    original_test, _, _ = sparse_prediction(test_pred, test_dynamic + original_lam * z_val[None, :], 3, 1.0)

    methods = {
        "B1_any": test_pred[anchor],
        "LEAR": test_pred[-1],
        "R_corrected_fixedK": original_test,
        "ASOR_static": tp,
        "ASOR_online": op,
        "Oracle": None,
    }
    rows = []
    for method, pred in methods.items():
        value = float(test_err.min(axis=0).mean()) if pred is None else mse(pred, test_true)
        rows.append({"market": market, "seed": seed, "method": method, "test_mse": value,
                     "anchor_expert": POOL[anchor], "n_test_windows": len(test_true)})
    config = {
        "market": market, "seed": seed, "anchor": POOL[anchor], "static": best,
        "online": online_best, "corrected_fixedK_lambda": original_lam,
        "train_windows": int(len(x_train)), "validation_windows": int(len(x_val)),
        "test_windows": int(len(x_test)), "elapsed_seconds": time.time() - started,
    }
    np.savez_compressed(
        OUT_DIR / "blocks" / f"{market}_{seed}.npz",
        test_true=test_true.astype(np.float32),
        se_anchor=np.mean((test_pred[anchor] - test_true) ** 2, axis=1).astype(np.float32),
        se_fixedk=np.mean((original_test - test_true) ** 2, axis=1).astype(np.float32),
        se_static=np.mean((tp - test_true) ** 2, axis=1).astype(np.float32),
        se_online=np.mean((op - test_true) ** 2, axis=1).astype(np.float32),
        gate_static=tg.astype(np.float32), weight_online=ow.astype(np.float32),
        topk=top.astype(np.int16), topk_weights=top_weights.astype(np.float32),
    )
    return rows, config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[2021])
    parser.add_argument("--markets", nargs="+", default=MARKETS)
    args = parser.parse_args()
    (OUT_DIR / "blocks").mkdir(parents=True, exist_ok=True)
    all_rows, all_configs = [], []
    for seed in args.seeds:
        for market in args.markets:
            rows, config = compute_block(market, seed)
            all_rows.extend(rows)
            all_configs.append(config)
            pd.DataFrame(all_rows).to_csv(OUT_DIR / "anchor_router_metrics.csv", index=False)
            (OUT_DIR / "configs.json").write_text(json.dumps(all_configs, indent=2), encoding="utf-8")
            print("BLOCK_DONE", json.dumps(config), flush=True)
            print(pd.DataFrame(rows)[["method", "test_mse"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
