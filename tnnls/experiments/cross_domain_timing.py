"""Cross-domain replication of the timing protocols on non-price series.

Purpose: test whether the ordering of frozen-expert aggregation rules changes
between block-aligned origins (stride H, feedback delay one origin) and dense
origins (stride one, feedback delay H origins) outside the electricity-price
benchmark.

Datasets (univariate target; chronological 60/10/30 split; train statistics
only): ETTm1 (oil temperature, 15 min), Weather (air temperature, 10 min),
Traffic (road occupancy, 1 h).

Experts (frozen after fitting): NaiveLast, SeasonalNaive, RidgeAR, kNN,
RandomForest, ExtraTrees, MLP. All experts share the same windows, scaling,
and split. The router, anchors, and aggregation hyperparameters are selected
on validation origins under the same stride and delay as the test protocol.
No test target is used for selection.

Outputs: results/cross_domain/{cross_domain_metrics.csv,
cross_domain_configs.json, intervals.csv, summary.csv, blocks/*.npz}
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor

from fusion_baselines import delayed_online_expert_aggregation, causal_persistence_prediction, static_topk_prediction
from run_anchor_router_v3 import (ONLINE_INITIAL_WEIGHTS, delayed_online_anchor_prediction,
                                  gated_anchor_prediction, mse, sparse_prediction)

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT.parent / "Experiments" / "dataset" / "Long-term multivariate dataset"
OUT = ROOT / "experiments" / "results" / "cross_domain"
PREDS = OUT / "preds"
BLOCKS = OUT / "blocks"

L, H = 168, 24
SPLITS = (0.60, 0.10, 0.30)
SEEDS = [2021, 42, 3407, 7, 12345]
MAX_TRAIN = 20000
EXPERTS = ["NaiveLast", "SeasonalNaive", "RidgeAR", "kNN", "RandomForest", "ExtraTrees", "MLP"]
DATASETS = {
    "ETTm1": {"file": "ETT-small/ETTm1.csv", "target": "OT", "period": 96, "resolution": "15 min", "domain": "oil temperature"},
    "Weather": {"file": "weather/weather.csv", "target": "T (degC)", "period": 144, "resolution": "10 min", "domain": "air temperature"},
    "Traffic": {"file": "traffic/traffic.csv", "target": "OT", "period": 24, "resolution": "1 h", "domain": "road occupancy"},
}
PROTOCOLS = {
    "block_aligned": {"stride": H, "delay": 1, "block_origins": 7},
    "dense_delayed": {"stride": 1, "delay": H, "block_origins": 168},
}
METHODS = ["RidgeAR", "Mean", "Median", "B1_any", "Static_TopK", "R_fixedK", "ASOR_static",
           "ASOR_online", "Hedge", "FixedShare", "Persistence", "Oracle"]


def load_series(name: str) -> tuple[np.ndarray, int]:
    cfg = DATASETS[name]
    df = pd.read_csv(DATA_ROOT / cfg["file"])
    s = pd.to_numeric(df[cfg["target"]], errors="coerce").to_numpy(np.float64)
    if not np.isfinite(s).all():
        raise ValueError(f"{name}: non-finite target values")
    return s, cfg["period"]


def standardize_and_split(series: np.ndarray):
    n = len(series)
    n_train = int(n * SPLITS[0])
    n_val = int(n * SPLITS[1])
    mu, sigma = series[:n_train].mean(), series[:n_train].std() + 1e-8
    z = (series - mu) / sigma
    segments = {"train": (0, n_train), "val": (n_train, n_train + n_val), "test": (n_train + n_val, n)}

    def make(seg):
        a, b = segments[seg]
        X, Y = [], []
        for o in range(a + L - 1, b - H):
            X.append(z[o - L + 1:o + 1])
            Y.append(z[o + 1:o + 1 + H])
        return np.asarray(X, np.float32), np.asarray(Y, np.float32)

    return make("train"), make("val"), make("test"), {"mean": float(mu), "std": float(sigma),
                                                       "n_total": n, "split": SPLITS,
                                                       "train_len": int(len(make("train")[0])),
                                                       "val_len": int(len(make("val")[0])),
                                                       "test_len": int(len(make("test")[0]))}


def window_features(X: np.ndarray, period: int) -> np.ndarray:
    """Five current-window statistics (no target information)."""
    X = X.astype(np.float64)
    n, Lw = X.shape
    mean = X.mean(axis=1)
    std = X.std(axis=1) + 1e-12
    Xc = X - mean[:, None]
    sk = (Xc ** 3).mean(axis=1) / std ** 3
    ku = (Xc ** 4).mean(axis=1) / std ** 4 - 3.0
    var = (Xc ** 2).mean(axis=1) + 1e-12

    def acf(lag):
        if lag == 0:
            return np.ones(X.shape[0])
        return (Xc[:, :-lag] * Xc[:, lag:]).mean(axis=1) / var

    P = np.abs(np.fft.rfft(Xc, axis=1)) ** 2
    freqs = np.fft.rfftfreq(Lw)
    Psum = P[:, 1:].sum(axis=1) + 1e-12
    lf = np.log(freqs[1:] + 1e-12)
    lP = np.log(P[:, 1:] + 1e-12)
    lf_c = lf - lf.mean()
    spec_decay = (lP * lf_c).sum(axis=1) / ((lf_c ** 2).sum() + 1e-12)
    k = int(round(Lw / period))
    idx = sorted({i for i in [k - 1, k, k + 1, 2 * k] if 0 < i < P.shape[1]})
    season_strength = P[:, idx].sum(axis=1) / Psum
    p = 12
    acfs = np.stack([acf(l) for l in range(p)], axis=1)
    acfs[:, 0] = 1.0
    ii, jj = np.indices((p, p))
    ev = np.linalg.eigvalsh(acfs[:, np.abs(ii - jj)])
    cond_number = ev[:, -1] / np.clip(ev[:, 0], 1e-8, None)
    bc = (sk ** 2 + 1.0) / np.clip(ku + 3.0, 1e-3, None)
    regime_overlap = 1.0 - np.clip(bc / (5.0 / 9.0), 0.0, 1.0)
    return np.stack([spec_decay, cond_number, ku, regime_overlap, season_strength], axis=1).astype(np.float32)


def experts_fit_predict(Xtr_sub, Ytr_sub, Xval, Yval, Xtest, period, seed):
    """Fit the generic expert pool on the training windows; return predictions."""
    preds = {}
    preds["NaiveLast"] = np.repeat(Xtr_sub[:, -1:], H, axis=1)

    def seasonal(X):
        return X[:, L - period: L - period + H]

    preds["SeasonalNaive"] = seasonal(Xtr_sub)
    preds_val = {"NaiveLast": np.repeat(Xval[:, -1:], H, axis=1), "SeasonalNaive": seasonal(Xval)}
    preds_test = {"NaiveLast": np.repeat(Xtest[:, -1:], H, axis=1), "SeasonalNaive": seasonal(Xtest)}

    # Ridge autoregression; alpha selected on validation MSE.
    ridge_opts = []
    for alpha in [0.1, 1.0, 10.0]:
        m = Ridge(alpha=alpha).fit(Xtr_sub, Ytr_sub)
        ridge_opts.append((mse(m.predict(Xval).astype(np.float64), Yval.astype(np.float64)), alpha, m))
    _, ridge_alpha, ridge = min(ridge_opts, key=lambda t: t[0])
    preds["RidgeAR"] = ridge.predict(Xtr_sub).astype(np.float32)
    preds_val["RidgeAR"] = ridge.predict(Xval).astype(np.float32)
    preds_test["RidgeAR"] = ridge.predict(Xtest).astype(np.float32)

    knn = KNeighborsRegressor(n_neighbors=15, weights="distance", n_jobs=-1).fit(Xtr_sub[:, -48:], Ytr_sub)
    preds["kNN"] = knn.predict(Xtr_sub[:, -48:]).astype(np.float32)
    preds_val["kNN"] = knn.predict(Xval[:, -48:]).astype(np.float32)
    preds_test["kNN"] = knn.predict(Xtest[:, -48:]).astype(np.float32)

    rf = RandomForestRegressor(n_estimators=100, max_depth=14, min_samples_leaf=4,
                               max_features=0.33, n_jobs=-1, random_state=seed)
    rf.fit(Xtr_sub, Ytr_sub)
    preds["RandomForest"] = rf.predict(Xtr_sub).astype(np.float32)
    preds_val["RandomForest"] = rf.predict(Xval).astype(np.float32)
    preds_test["RandomForest"] = rf.predict(Xtest).astype(np.float32)

    et = ExtraTreesRegressor(n_estimators=120, max_depth=16, min_samples_leaf=3,
                             max_features=0.5, n_jobs=-1, random_state=seed)
    et.fit(Xtr_sub, Ytr_sub)
    preds["ExtraTrees"] = et.predict(Xtr_sub).astype(np.float32)
    preds_val["ExtraTrees"] = et.predict(Xval).astype(np.float32)
    preds_test["ExtraTrees"] = et.predict(Xtest).astype(np.float32)

    mlp = MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                       alpha=1e-4, batch_size=256, learning_rate_init=1e-3, max_iter=80,
                       early_stopping=True, n_iter_no_change=8, random_state=seed)
    mlp.fit(Xtr_sub, Ytr_sub)
    preds["MLP"] = mlp.predict(Xtr_sub).astype(np.float32)
    preds_val["MLP"] = mlp.predict(Xval).astype(np.float32)
    preds_test["MLP"] = mlp.predict(Xtest).astype(np.float32)

    return preds, preds_val, preds_test, {"ridge_alpha": ridge_alpha}


def cache_predictions(name: str, seed: int, force: bool = False):
    path = PREDS / f"{name}_{seed}.npz"
    if path.exists() and not force:
        return
    started = time.time()
    series, period = load_series(name)
    (Xtr, Ytr), (Xval, Yval), (Xtest, Ytest), meta = standardize_and_split(series)
    rng = np.random.RandomState(0)
    sub = rng.choice(len(Xtr), size=min(MAX_TRAIN, len(Xtr)), replace=False)
    sub.sort()
    Xtr_sub, Ytr_sub = Xtr[sub], Ytr[sub]
    tr_pred, val_pred, test_pred, extra = experts_fit_predict(Xtr_sub, Ytr_sub, Xval, Yval, Xtest, period, seed)
    train_err = np.stack([np.mean((tr_pred[e].astype(np.float64) - Ytr_sub.astype(np.float64)) ** 2, axis=1)
                          for e in EXPERTS], axis=1).astype(np.float32)
    stack = lambda d: np.stack([d[e] for e in EXPERTS], axis=0).astype(np.float32)
    feat_sub = window_features(Xtr_sub, period)
    feat_val = window_features(Xval, period)
    feat_test = window_features(Xtest, period)
    PREDS.mkdir(parents=True, exist_ok=True)
    np.savez(path, train_err=train_err, val_pred=stack(val_pred), test_pred=stack(test_pred),
             val_true=Yval, test_true=Ytest, feat_sub=feat_sub, feat_val=feat_val,
             feat_test=feat_test, experts=np.array(EXPERTS))
    info = {"dataset": name, "seed": seed, "period": period, "resolution": meta["resolution"] if "resolution" in meta else DATASETS[name]["resolution"],
            "split": meta, "n_train_fit": int(len(sub)), "ridge_alpha": extra["ridge_alpha"],
            "elapsed_seconds": round(time.time() - started, 1)}
    info_path = PREDS / f"{name}_{seed}.json"
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("PREDS_DONE", name, seed, info["elapsed_seconds"], flush=True)


def router_scores(train_err, feat_sub, feat_val, feat_test):
    """Per-expert HGB regressors on centered log training error."""
    X = feat_sub.astype(np.float64)
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xs = (X - mu) / sd
    Xv = (feat_val.astype(np.float64) - mu) / sd
    Xt = (feat_test.astype(np.float64) - mu) / sd
    y = np.log(train_err.astype(np.float64) + 1e-8)
    y = y - y.mean(axis=1, keepdims=True)
    rng = np.random.RandomState(0)
    sub = rng.choice(len(Xs), size=min(20000, len(Xs)), replace=False)
    dv, dt = [], []
    for e in range(y.shape[1]):
        m = HistGradientBoostingRegressor(max_iter=120, max_depth=6, learning_rate=0.08, random_state=0)
        m.fit(Xs[sub], y[sub, e])
        dv.append(m.predict(Xv))
        dt.append(m.predict(Xt))
    return np.stack(dv, axis=1), np.stack(dt, axis=1)


def evaluate_protocol(ds, seed, protocol, stride, delay, val_pred, test_pred, val_true,
                      test_true, router_val, router_test):
    val_idx = np.arange(0, len(val_true), stride)
    test_idx = np.arange(0, len(test_true), stride)
    vp, tp = val_pred[:, val_idx], test_pred[:, test_idx]
    vy, ty = val_true[val_idx], test_true[test_idx]
    val_err = np.mean((vp - vy[None]) ** 2, axis=2)
    test_err = np.mean((tp - ty[None]) ** 2, axis=2)
    val_mse = val_err.mean(axis=1)
    anchor = int(np.argmin(val_mse))
    anchor_val, anchor_test = vp[anchor], tp[anchor]
    rv, rt = router_val[val_idx], router_test[test_idx]

    scale = float(np.median(np.mean((anchor_val - vy) ** 2, axis=1)) + 1e-8)
    z_val = (np.log(val_mse) - np.log(val_mse).mean()) / (np.log(val_mse).std() + 1e-8)

    topk_options = []
    for k in [1, 2, 3, 5, len(EXPERTS)]:
        vcomb, _ = static_topk_prediction(vp, val_mse, k)
        tcomb, _ = static_topk_prediction(tp, val_mse, k)
        topk_options.append((mse(vcomb, vy), k, tcomb))
    _, selected_k, topk_test = min(topk_options, key=lambda row: row[0])

    online = {}
    online_configs = {}
    online_weights = {}
    for family, shares in [("Hedge", [0.0]), ("FixedShare", [0.01, 0.1])]:
        options = []
        for share in shares:
            for eta in [0.1, 1.0, 10.0, 100.0]:
                vcomb, _ = delayed_online_expert_aggregation(vp, vy, eta, share, scale=scale, delay=delay)
                options.append((mse(vcomb, vy), eta, share))
        _, eta, share = min(options, key=lambda row: row[0])
        online[family], online_weights[family] = delayed_online_expert_aggregation(
            tp, ty, eta, share, scale=scale, delay=delay)
        online_configs[family] = {"eta": eta, "share": share}

    # Fixed-K router (K=3, tau=1, only lambda searched).
    fixed_opts = []
    for lam in [0.0, 0.5, 1.0, 2.0]:
        pv, _, _ = sparse_prediction(vp, router_val[val_idx] + lam * z_val[None, :], 3, 1.0)
        fixed_opts.append((mse(pv, vy), lam))
    fixed_lam = min(fixed_opts)[1]
    fixed_val, _, _ = sparse_prediction(vp, router_val[val_idx] + fixed_lam * z_val[None, :], 3, 1.0)
    fixed_test, _, _ = sparse_prediction(tp, router_test[test_idx] + fixed_lam * z_val[None, :], 3, 1.0)

    # Anchored sparse router grid.
    candidates = []
    for lam in [0.0, 0.5, 1.0, 2.0]:
        for k in [1, 3, 5]:
            for tau in [0.5, 1.0]:
                for amp in [0.0, 0.5, 1.0]:
                    for delta in [-0.5, 0.0, 0.5]:
                        pv, vg, _, _, _ = gated_anchor_prediction(
                            vp, router_val[val_idx] + lam * z_val[None, :], anchor, k, tau, amp, delta)
                        candidates.append({"lam": lam, "k": k, "tau": tau, "amplitude": amp,
                                           "delta": delta, "val_mse": mse(pv, vy),
                                           "val_gate_mean": float(vg.mean())})
    best = min(candidates, key=lambda row: row["val_mse"])
    vp_anchor, _, _, _, _ = gated_anchor_prediction(
        vp, router_val[val_idx] + best["lam"] * z_val[None, :], anchor, best["k"], best["tau"],
        best["amplitude"], best["delta"])
    tp_anchor, _, _, _, _ = gated_anchor_prediction(
        tp, router_test[test_idx] + best["lam"] * z_val[None, :], anchor, best["k"], best["tau"],
        best["amplitude"], best["delta"])

    online_opts = []
    for eta in [0.0, 1.0, 5.0, 10.0, 20.0]:
        for initial in ONLINE_INITIAL_WEIGHTS:
            val_op, _ = delayed_online_anchor_prediction(
                vp_anchor, anchor_val, vy, scale, eta, initial, delay=delay)
            online_opts.append((mse(val_op, vy), eta, initial))
    _, anchor_eta, anchor_initial = min(online_opts, key=lambda row: row[0])
    anchored_online, _ = delayed_online_anchor_prediction(
        tp_anchor, anchor_test, ty, scale, anchor_eta, anchor_initial, delay=delay)

    persistence, _ = causal_persistence_prediction(tp, ty, delay=delay)

    predictions = {
        "RidgeAR": tp[anchor] if EXPERTS[anchor] == "RidgeAR" else tp[EXPERTS.index("RidgeAR")],
        "B1_any": anchor_test,
        "Mean": np.mean(tp, axis=0),
        "Median": np.median(tp, axis=0),
        "Static_TopK": topk_test,
        "R_fixedK": fixed_test,
        "ASOR_static": tp_anchor,
        "ASOR_online": anchored_online,
        "Hedge": online["Hedge"],
        "FixedShare": online["FixedShare"],
        "Persistence": persistence,
        "Oracle": None,
    }
    rows = []
    se = {}
    for method in METHODS:
        if method == "Oracle":
            squared = test_err.min(axis=0)
            absolute = np.min(np.mean(np.abs(tp - ty[None]), axis=2), axis=0)
        else:
            err = predictions[method] - ty
            squared = np.mean(err ** 2, axis=1)
            absolute = np.mean(np.abs(err), axis=1)
        rows.append({"dataset": ds, "protocol": protocol, "method": method, "seed": seed,
                     "test_mse": float(squared.mean()), "test_mae": float(absolute.mean()),
                     "n_test_origins": len(ty), "n_val_origins": len(vy),
                     "resolution": DATASETS[ds]["resolution"], "domain": DATASETS[ds]["domain"]})
        se[method] = squared.astype(np.float64)
    config = {"dataset": ds, "seed": seed, "protocol": protocol, "stride": stride, "delay": delay,
              "anchor": EXPERTS[anchor], "scale": scale, "topk_k": int(selected_k),
              "fixedK_lambda": float(fixed_lam), "static": best,
              "online": online_configs,
              "anchor_online": {"eta": float(anchor_eta), "initial": float(anchor_initial)},
              "validation_origins": int(len(vy)), "test_origins": int(len(ty))}
    return rows, config, se


def run_stage_agg(datasets, seeds):
    metrics_path = OUT / "cross_domain_metrics.csv"
    config_path = OUT / "cross_domain_configs.json"
    all_rows = []
    if metrics_path.exists():
        all_rows = pd.read_csv(metrics_path).to_dict("records")
    configs = []
    if config_path.exists():
        configs = json.loads(config_path.read_text(encoding="utf-8"))

    for ds in datasets:
        seed_results = {}
        protocol_cfg = {}
        for seed in seeds:
            with np.load(PREDS / f"{ds}_{seed}.npz", allow_pickle=True) as d:
                val_pred = d["val_pred"]
                test_pred = d["test_pred"]
                val_true = d["val_true"]
                test_true = d["test_true"]
                train_err = d["train_err"]
                feat_sub, feat_val, feat_test = d["feat_sub"], d["feat_val"], d["feat_test"]
            rv, rt = router_scores(train_err, feat_sub, feat_val, feat_test)
            for protocol, cfg in PROTOCOLS.items():
                rows, config, se = evaluate_protocol(
                    ds, seed, protocol, cfg["stride"], cfg["delay"], val_pred, test_pred,
                    val_true, test_true, rv, rt)
                all_rows.extend(rows)
                configs.append(config)
                seed_results.setdefault(protocol, {})[seed] = se
                protocol_cfg.setdefault(protocol, config)
                print("AGG_DONE", ds, seed, protocol, "anchor", config["anchor"],
                      "ASOR_static", round(np.mean(se["ASOR_static"]), 4),
                      "RidgeAR", round(np.mean(se["RidgeAR"]), 4),
                      "FixedShare", round(np.mean(se["FixedShare"]), 4), flush=True)
                pd.DataFrame(all_rows).to_csv(metrics_path, index=False)
                config_path.write_text(json.dumps(configs, indent=2), encoding="utf-8")
        # Save seed-averaged per-origin squared errors for intervals.
        BLOCKS.mkdir(parents=True, exist_ok=True)
        for protocol, by_seed in seed_results.items():
            methods_present = list(next(iter(by_seed.values())).keys())
            arr = np.stack([np.stack([by_seed[s][m] for m in methods_present], axis=1) for s in seeds], axis=0)
            # shape: seeds x origins x methods
            np.savez_compressed(BLOCKS / f"{ds}_{protocol}.npz", se=arr.astype(np.float32),
                                methods=np.array(methods_present), seeds=np.array(seeds))
    print("STAGE_AGG_DONE", len(all_rows))


def block_bootstrap(se_diff, block_len, draws=10000, seed=0):
    rng = np.random.RandomState(seed)
    n = len(se_diff)
    starts = np.arange(0, n, block_len)
    means = []
    for _ in range(draws):
        idx_blocks = rng.choice(starts, size=len(starts), replace=True)
        vals = [se_diff[s:min(s + block_len, n)] for s in idx_blocks]
        means.append(np.concatenate(vals).mean())
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run_stage_intervals(datasets, seeds):
    rows = []
    for ds in datasets:
        for protocol, cfg in PROTOCOLS.items():
            path = BLOCKS / f"{ds}_{protocol}.npz"
            if not path.exists():
                continue
            with np.load(path, allow_pickle=True) as d:
                se = d["se"]  # seeds x origins x methods
                methods = list(d["methods"])
            mean_se = se.mean(axis=0)  # origins x methods
            m = {name: i for i, name in enumerate(methods)}
            for comp, a, b in [("ASOR_static-RidgeAR", "ASOR_static", "RidgeAR"),
                               ("FixedShare-RidgeAR", "FixedShare", "RidgeAR"),
                               ("ASOR_online-ASOR_static", "ASOR_online", "ASOR_static")]:
                diff = mean_se[:, m[a]] - mean_se[:, m[b]]
                low, high = block_bootstrap(diff, cfg["block_origins"], seed=2021)
                rows.append({"dataset": ds, "protocol": protocol, "comparison": comp,
                             "delta_mse": float(diff.mean()), "ci_low": low, "ci_high": high,
                             "block_len": cfg["block_origins"], "n_origins": int(len(diff))})
                print("CI", ds, protocol, comp, round(diff.mean(), 4), round(low, 4), round(high, 4), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "intervals.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["preds", "agg", "intervals", "all"], default="all")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage in ("preds", "all"):
        for ds in args.datasets:
            for seed in args.seeds:
                cache_predictions(ds, seed, force=args.force)
    if args.stage in ("agg", "all"):
        run_stage_agg(args.datasets, args.seeds)
    if args.stage in ("intervals", "all"):
        run_stage_intervals(args.datasets, args.seeds)
    print("STAGE_DONE", args.stage)


if __name__ == "__main__":
    main()
