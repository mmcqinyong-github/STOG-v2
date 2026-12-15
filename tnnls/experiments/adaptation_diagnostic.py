"""Linear parameter-adaptation diagnostic under the two timing protocols.

Question: does updating a shared linear backbone on arrived labels change the
conclusion about timing? The backbone is a multi-output Ridge autoregression.
Its online variant takes one projected SGD step on each label block when that
block becomes fully available. Learning rate and Ridge penalty are selected on
validation origins under the same stride and delay as each test protocol.

This is a diagnostic about parameter updating, not a replacement for the
frozen-expert aggregation comparison in the main text.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from cross_domain_timing import DATASETS, PROTOCOLS, load_series, standardize_and_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "results" / "cross_domain"
ALPHAS = [0.1, 1.0, 10.0]
LRS = [1e-5, 1e-4, 1e-3, 1e-2]


def mse(pred, true):
    return float(np.mean((pred - true) ** 2))


def online_sgd(X, Y, W0, delay, lr):
    n, H = Y.shape
    W = W0.copy()
    preds = np.empty((n, H), np.float64)
    for t in range(n):
        preds[t] = X[t] @ W
        j = t - delay
        if j >= 0:
            err = X[j] @ W - Y[j]
            W -= lr * np.outer(X[j], err) / H
    return preds


def with_bias(X):
    return np.concatenate([X, np.ones((len(X), 1), np.float32)], axis=1).astype(np.float64)


def run():
    rows, configs = [], []
    for ds in DATASETS:
        series, _ = load_series(ds)
        (Xtr, Ytr), (Xva, Yva), (Xte, Yte), meta = standardize_and_split(series)
        # Standardize features on training windows only; add bias term.
        scaler = StandardScaler().fit(Xtr)
        Xtr_s = with_bias(scaler.transform(Xtr))
        Xva_s = with_bias(scaler.transform(Xva))
        Xte_s = with_bias(scaler.transform(Xte))
        for protocol, pc in PROTOCOLS.items():
            stride, delay = pc["stride"], pc["delay"]
            v_idx = np.arange(0, len(Xva_s), stride)
            t_idx = np.arange(0, len(Xte_s), stride)
            Xv, Yv = Xva_s[v_idx], Yva[v_idx].astype(np.float64)
            Xt, Yt = Xte_s[t_idx], Yte[t_idx].astype(np.float64)
            # Ridge penalty by validation error under this protocol.
            best = None
            for alpha in ALPHAS:
                m = Ridge(alpha=alpha).fit(Xtr_s, Ytr)
                vp = m.predict(Xv)
                val = mse(vp, Yv)
                if best is None or val < best[0]:
                    best = (val, alpha, m)
            _, alpha, ridge = best
            W0 = ridge.coef_.T.astype(np.float64)  # (features, horizon)
            W0[-1] += ridge.intercept_  # fold intercept into the bias row
            frozen_val = ridge.predict(Xv)
            frozen_test = ridge.predict(Xt)
            # Online learning rate by validation error.
            lr_best = None
            for lr in LRS:
                op = online_sgd(Xv, Yv, W0, delay, lr)
                val = mse(op, Yv)
                if lr_best is None or val < lr_best[0]:
                    lr_best = (val, lr)
            _, lr = lr_best
            online_test = online_sgd(Xt, Yt, W0, delay, lr)
            frozen_mse = mse(frozen_test, Yt)
            online_mse = mse(online_test, Yt)
            rows.append({"dataset": ds, "protocol": protocol, "stride": stride, "delay": delay,
                         "n_test_origins": int(len(Yt)), "ridge_alpha": alpha, "sgd_lr": lr,
                         "frozen_mse": frozen_mse, "online_mse": online_mse,
                         "relative_change_percent": 100.0 * (online_mse / frozen_mse - 1.0),
                         "frozen_mae": float(np.mean(np.abs(frozen_test - Yt))),
                         "online_mae": float(np.mean(np.abs(online_test - Yt)))})
            configs.append({"dataset": ds, "protocol": protocol, "alpha": alpha, "lr": lr,
                            "val_mse_frozen": mse(frozen_val, Yv), "val_mse_online": lr_best[0],
                            "n_val_origins": int(len(Yv))})
            print("ADAPT_DONE", ds, protocol, "frozen", round(frozen_mse, 4),
                  "online", round(online_mse, 4), "lr", lr, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "adaptation_diagnostic.csv", index=False)
    (OUT / "adaptation_diagnostic_configs.json").write_text(json.dumps(configs, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
