"""Forecast-combination baselines operating on the same cached predictions.

Every online function predicts row t before observing true[t]. Loss scaling only
sets the learning-rate unit. Fixed share mixes posterior weights with the uniform
distribution, rather than adding an unnormalized floor.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def static_topk_prediction(pred: np.ndarray, validation_errors: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Equal-weight fusion of the k best validation experts."""
    selected = np.argsort(validation_errors)[:k]
    weights = np.zeros((pred.shape[1], pred.shape[0]), dtype=np.float64)
    weights[:, selected] = 1.0 / k
    prediction = np.einsum("ne,enh->nh", weights, pred)
    return prediction, weights


def online_expert_aggregation(pred: np.ndarray, true: np.ndarray, eta: float,
                              share: float = 0.0, *, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Prequential exponentially weighted aggregation with optional fixed share.

    The squared error is expressed in units of scale, which must be estimated
    from validation data. eta=0 recovers the equal-weight ensemble for every
    value of share.
    """
    n, horizon = true.shape
    experts = pred.shape[0]
    if not 0.0 <= share <= 1.0:
        raise ValueError("share must lie in [0, 1]")
    result = np.empty((n, horizon), dtype=np.float64)
    weights = np.empty((n, experts), dtype=np.float64)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be a positive validation-derived constant")
    log_weights = np.full(experts, -np.log(experts), dtype=np.float64)
    for t in range(n):
        normalized = log_weights - logsumexp(log_weights)
        w = np.exp(normalized)
        if share:
            w = (1.0 - share) * w + share / experts
        weights[t] = w
        result[t] = np.einsum("e,eh->h", w, pred[:, t])
        losses = np.mean((pred[:, t] - true[t]) ** 2, axis=1) / scale
        log_weights = np.log(w + 1e-300) - eta * losses
    return result, weights


def delayed_online_expert_aggregation(pred: np.ndarray, true: np.ndarray, eta: float,
                                      share: float, *, scale: float,
                                      delay: int) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate at origin t using only outcomes whose full horizon arrived by t.

    A label block from origin s becomes available at origin s + delay and is used
    before that origin's prediction. Origins t < delay use the uniform prior and
    no test outcome. With delay=1 this is ordinary prequential learning;
    delay=24 is required for hourly origins with a 24-hour forecast horizon.
    """
    if not isinstance(delay, (int, np.integer)) or delay < 1:
        raise ValueError("delay must be a positive integer")
    n, horizon = true.shape
    experts = pred.shape[0]
    if not 0.0 <= share <= 1.0:
        raise ValueError("share must lie in [0, 1]")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be a positive validation-derived constant")
    result = np.empty((n, horizon), dtype=np.float64)
    weights = np.empty((n, experts), dtype=np.float64)
    log_weights = np.full(experts, -np.log(experts), dtype=np.float64)
    previous_w = np.full(experts, 1.0 / experts, dtype=np.float64)
    for t in range(n):
        arrived = t - delay
        if arrived >= 0:
            losses = np.mean((pred[:, arrived] - true[arrived]) ** 2, axis=1) / scale
            log_weights = np.log(previous_w + 1e-300) - eta * losses
        normalized = log_weights - logsumexp(log_weights)
        w = np.exp(normalized)
        if share:
            w = (1.0 - share) * w + share / experts
        weights[t] = w
        result[t] = np.einsum("e,eh->h", w, pred[:, t])
        previous_w = w
    return result, weights


def causal_persistence_prediction(pred: np.ndarray, true: np.ndarray, *,
                                  delay: int) -> tuple[np.ndarray, np.ndarray]:
    """Select the last fully observed winner; average experts during warmup."""
    if not isinstance(delay, (int, np.integer)) or delay < 1:
        raise ValueError("delay must be a positive integer")
    n, horizon = true.shape
    result = np.empty((n, horizon), dtype=np.float64)
    selected = np.full(n, -1, dtype=np.int64)
    for t in range(n):
        arrived = t - delay
        if arrived >= 0:
            losses = np.mean((pred[:, arrived] - true[arrived]) ** 2, axis=1)
            selected[t] = int(np.argmin(losses))
            result[t] = pred[selected[t], t]
        else:
            result[t] = np.mean(pred[:, t], axis=0)
    return result, selected


def linear_softmax_weights(features: np.ndarray, coefficient: np.ndarray,
                           intercept: np.ndarray) -> np.ndarray:
    """The prediction map of TimeFuse's official linear softmax fusor."""
    logits = features @ coefficient + intercept
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    return weights / weights.sum(axis=1, keepdims=True)


def train_linear_fusor(train_x: np.ndarray, train_pred: np.ndarray, train_true: np.ndarray,
                       val_x: np.ndarray, val_pred: np.ndarray, val_true: np.ndarray,
                       learning_rate: float = 0.01, weight_decay: float = 0.0,
                       max_epochs: int = 400, patience: int = 40,
                       seed: int = 0) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit the linear softmax fusor with chronological validation early stopping.

    train_pred and val_pred have shape [expert, window, horizon]. Only the
    explicitly supplied fitting and internal-validation splits are consumed.
    """
    from scipy.optimize import minimize

    rng = np.random.default_rng(seed)
    features, experts, horizon = train_x.shape[1], train_pred.shape[0], train_true.shape[1]
    train_ordered = np.transpose(train_pred, (1, 0, 2)).astype(np.float64)
    val_ordered = np.transpose(val_pred, (1, 0, 2)).astype(np.float64)
    scale = float(np.mean((train_true - train_ordered.mean(axis=1)) ** 2) + 1e-8)
    train_y = train_true.astype(np.float64)
    val_y = val_true.astype(np.float64)

    def unpack(flat):
        return flat[:features * experts].reshape(features, experts), flat[features * experts:]

    def objective(flat):
        coefficient, intercept = unpack(flat)
        weights = linear_softmax_weights(train_x, coefficient, intercept)
        fused = np.einsum("ne,neh->nh", weights, train_ordered)
        error = fused - train_y
        loss = np.mean(error ** 2) / scale + weight_decay * np.sum(coefficient ** 2)
        error_prediction = np.einsum("nh,neh->ne", error, train_ordered)
        error_fused = np.sum(error * fused, axis=1, keepdims=True)
        logits_gradient = weights * (error_prediction - error_fused)
        grad_coefficient = 2.0 * train_x.T @ logits_gradient / error.size / scale
        grad_coefficient += 2.0 * weight_decay * coefficient
        grad_intercept = 2.0 * logits_gradient.sum(axis=0) / error.size / scale
        return loss, np.concatenate([grad_coefficient.ravel(), grad_intercept])

    initial = np.zeros(features * experts + experts, dtype=np.float64)
    initial[:features * experts] = rng.normal(0.0, 0.01, features * experts)
    state = {"best_loss": float("inf"), "best": initial.copy(), "stale": 0, "iterations": 0, "stop": False}

    def callback(intermediate_result):
        coefficient, intercept = unpack(intermediate_result.x)
        weights = linear_softmax_weights(val_x, coefficient, intercept)
        fused = np.einsum("ne,neh->nh", weights, val_ordered)
        validation_loss = float(np.mean((fused - val_y) ** 2))
        state["iterations"] += 1
        if validation_loss < state["best_loss"] - 1e-8:
            state["best_loss"] = validation_loss
            state["best"] = intermediate_result.x.copy()
            state["stale"] = 0
        else:
            state["stale"] += 1
        if state["stale"] >= patience:
            state["stop"] = True
            return True
        return False

    result = minimize(objective, initial, method="L-BFGS-B", jac=True, callback=callback,
                      options={"maxiter": max_epochs, "ftol": 1e-12, "gtol": 1e-7,
                               "maxls": 30, "maxcor": 20})
    coefficient, intercept = unpack(state["best"])
    return coefficient.copy(), intercept.copy(), {
        "best_validation_mse": state["best_loss"],
        "epochs": state["iterations"],
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "optimizer": "L-BFGS-B",
        "optimizer_success": bool(result.success or state["stop"]),
        "optimizer_message": str(result.message),
    }
