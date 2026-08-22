from __future__ import annotations

import numpy as np


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    error = y_pred[valid] - y_true[valid]
    if not len(error):
        raise ValueError("No finite paired values")
    return {
        "n": float(len(error)),
        "bias_c": float(np.mean(error)),
        "mae_c": float(np.mean(np.abs(error))),
        "rmse_c": float(np.sqrt(np.mean(error**2))),
        "median_abs_error_c": float(np.median(np.abs(error))),
        "p95_abs_error_c": float(np.quantile(np.abs(error), 0.95)),
        "p99_abs_error_c": float(np.quantile(np.abs(error), 0.99)),
        "max_abs_error_c": float(np.max(np.abs(error))),
    }


def interval_metrics(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> dict[str, float]:
    y_true, lower, upper = (np.asarray(x, float) for x in (y_true, lower, upper))
    valid = np.isfinite(y_true) & np.isfinite(lower) & np.isfinite(upper)
    coverage = np.mean((y_true[valid] >= lower[valid]) & (y_true[valid] <= upper[valid]))
    return {
        "coverage": float(coverage),
        "mean_width_c": float(np.mean(upper[valid] - lower[valid])),
        "p95_width_c": float(np.quantile(upper[valid] - lower[valid], 0.95)),
    }


def dynamic_metrics(y_true: np.ndarray, y_pred: np.ndarray, dt_seconds: float) -> dict[str, float]:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    true_rate = np.gradient(y_true, dt_seconds)
    pred_rate = np.gradient(y_pred, dt_seconds)
    return {
        "rate_mae_c_per_second": float(np.mean(np.abs(pred_rate - true_rate))),
        "rate_rmse_c_per_second": float(np.sqrt(np.mean((pred_rate - true_rate) ** 2))),
        "max_pred_rate_c_per_second": float(np.max(np.abs(pred_rate))),
    }


def event_metrics(predicted_fault: np.ndarray, true_fault: np.ndarray) -> dict[str, float]:
    predicted_fault = np.asarray(predicted_fault, bool)
    true_fault = np.asarray(true_fault, bool)
    if predicted_fault.shape != true_fault.shape:
        raise ValueError("predicted_fault and true_fault must have equal shape")
    tp = int(np.sum(predicted_fault & true_fault))
    fp = int(np.sum(predicted_fault & ~true_fault))
    fn = int(np.sum(~predicted_fault & true_fault))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "point_precision": float(precision),
        "point_recall": float(recall),
        "point_f1": float(2 * precision * recall / max(precision + recall, 1e-12)),
        "false_alarm_fraction": float(np.mean(predicted_fault & ~true_fault)),
    }
