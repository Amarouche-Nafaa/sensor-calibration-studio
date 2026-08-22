from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from temperature_calibration.inference import Calibrator
from temperature_calibration.io.artifacts import load_windowed

STATUS_COLORS = {
    "VALID": "#2e7d32",
    "DEGRADED": "#f9a825",
    "FAULT": "#c62828",
    "UNKNOWN": "#616161",
}


def _finite(values: Any) -> np.ndarray:
    return np.asarray(values, dtype=float)


def _safe_nan_stat(values: np.ndarray, operation: str) -> float:
    values = _finite(values)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan")
    if operation == "mean":
        return float(np.mean(values))
    if operation == "median":
        return float(np.median(values))
    if operation == "p95":
        return float(np.quantile(values, 0.95))
    if operation == "max":
        return float(np.max(values))
    raise ValueError(f"Unknown statistic: {operation}")


def _error_metrics(error: np.ndarray, prefix: str) -> dict[str, float]:
    error = _finite(error)
    error = error[np.isfinite(error)]
    if len(error) == 0:
        return {
            f"{prefix}_n": 0.0,
            f"{prefix}_bias_c": float("nan"),
            f"{prefix}_mae_c": float("nan"),
            f"{prefix}_rmse_c": float("nan"),
            f"{prefix}_error_std_c": float("nan"),
            f"{prefix}_median_abs_error_c": float("nan"),
            f"{prefix}_p95_abs_error_c": float("nan"),
            f"{prefix}_p99_abs_error_c": float("nan"),
            f"{prefix}_max_abs_error_c": float("nan"),
        }

    absolute = np.abs(error)
    return {
        f"{prefix}_n": float(len(error)),
        f"{prefix}_bias_c": float(np.mean(error)),
        f"{prefix}_mae_c": float(np.mean(absolute)),
        f"{prefix}_rmse_c": float(np.sqrt(np.mean(error**2))),
        f"{prefix}_error_std_c": float(np.std(error, ddof=1)) if len(error) > 1 else 0.0,
        f"{prefix}_median_abs_error_c": float(np.median(absolute)),
        f"{prefix}_p95_abs_error_c": float(np.quantile(absolute, 0.95)),
        f"{prefix}_p99_abs_error_c": float(np.quantile(absolute, 0.99)),
        f"{prefix}_max_abs_error_c": float(np.max(absolute)),
    }


def _group_rate(frame: pd.DataFrame, value_column: str) -> np.ndarray:
    """Calculate a rate without creating jumps between separate runs."""
    output = np.full(len(frame), np.nan, dtype=float)

    for _, group in frame.groupby("group", sort=False):
        positions = group.index.to_numpy(dtype=int)
        values = group[value_column].to_numpy(float)
        times = pd.to_datetime(group["timestamp"], utc=True).astype("int64").to_numpy() / 1e9
        valid = np.isfinite(values) & np.isfinite(times)
        if valid.sum() < 2:
            continue

        valid_positions = positions[valid]
        valid_values = values[valid]
        valid_times = times[valid]
        dt = np.diff(valid_times)
        dy = np.diff(valid_values)
        rates = np.zeros(len(valid_values), dtype=float)
        rates[1:] = dy / np.maximum(dt, 1e-9)
        rates[0] = rates[1]
        output[valid_positions] = rates

    return output


def _estimate_transition_lag(frame: pd.DataFrame, first: str, second: str) -> float:
    """Estimate transition lag from first-difference cross-correlation."""
    lags_seconds: list[float] = []

    for _, group in frame.groupby("group", sort=False):
        x = group[first].to_numpy(float)
        y = group[second].to_numpy(float)
        t = pd.to_datetime(group["timestamp"], utc=True).astype("int64").to_numpy() / 1e9
        valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(t)
        if valid.sum() < 12:
            continue

        x = x[valid]
        y = y[valid]
        t = t[valid]
        x_rate = np.gradient(x, t)
        y_rate = np.gradient(y, t)
        x_rate -= np.mean(x_rate)
        y_rate -= np.mean(y_rate)
        correlation = np.correlate(x_rate, y_rate, mode="full")
        lag_samples = np.arange(-len(x_rate) + 1, len(x_rate))
        best_lag = int(lag_samples[np.argmax(np.abs(correlation))])
        median_dt = float(np.median(np.diff(t)))
        if np.isfinite(median_dt) and median_dt > 0:
            lags_seconds.append(best_lag * median_dt)

    return float(np.median(lags_seconds)) if lags_seconds else float("nan")


def _correlation(frame: pd.DataFrame, first: str, second: str) -> float:
    first_values = frame[first].to_numpy(float)
    second_values = frame[second].to_numpy(float)
    valid = np.isfinite(first_values) & np.isfinite(second_values)
    if valid.sum() < 2:
        return float("nan")
    if np.std(first_values[valid]) == 0 or np.std(second_values[valid]) == 0:
        return float("nan")
    return float(np.corrcoef(first_values[valid], second_values[valid])[0, 1])


def _build_metrics(frame: pd.DataFrame, cheap_source: str) -> dict[str, Any]:
    reference = frame["reference_temperature_c"].to_numpy(float)
    calibrated = frame["corrected_temperature_c"].to_numpy(float)
    cheap = frame["cheap_temperature_c"].to_numpy(float)
    lower = frame["lower_95_c"].to_numpy(float)
    upper = frame["upper_95_c"].to_numpy(float)
    scale = frame["uncertainty_scale_c"].to_numpy(float)

    valid_reference = np.isfinite(reference)
    interval_valid = valid_reference & np.isfinite(lower) & np.isfinite(upper)
    covered = interval_valid & (reference >= lower) & (reference <= upper)
    interval_width = upper - lower

    status = frame["status"].astype(str)
    metrics: dict[str, Any] = {
        "n_predictions": len(frame),
        "n_valid_reference_labels": int(valid_reference.sum()),
        "cheap_value_source": cheap_source,
        "number_of_runs": int(frame["group"].nunique()),
        "missing_cheap_fraction": float(np.mean(~np.isfinite(cheap))),
        "missing_reference_fraction": float(np.mean(~valid_reference)),
        "status_counts": {str(k): int(v) for k, v in status.value_counts().items()},
        "fault_or_degraded_fraction": float(np.mean(status.isin(["FAULT", "DEGRADED"]))),
        "interval_coverage": float(np.mean(covered[interval_valid])) if interval_valid.any() else float("nan"),
        "interval_target_coverage_nominal": 0.95,
        "interval_mean_width_c": _safe_nan_stat(interval_width, "mean"),
        "interval_median_width_c": _safe_nan_stat(interval_width, "median"),
        "interval_p95_width_c": _safe_nan_stat(interval_width, "p95"),
        "uncertainty_median_scale_c": _safe_nan_stat(scale, "median"),
        "uncertainty_p95_scale_c": _safe_nan_stat(scale, "p95"),
        "calibrated_reference_correlation": _correlation(frame, "corrected_temperature_c", "reference_temperature_c"),
        "cheap_reference_correlation": _correlation(frame, "cheap_temperature_c", "reference_temperature_c"),
        "cheap_to_reference_transition_lag_seconds": _estimate_transition_lag(
            frame, "cheap_temperature_c", "reference_temperature_c"
        ),
        "calibrated_to_reference_transition_lag_seconds": _estimate_transition_lag(
            frame, "corrected_temperature_c", "reference_temperature_c"
        ),
    }

    calibrated_error = calibrated - reference
    cheap_error = cheap - reference
    metrics.update(_error_metrics(calibrated_error, "calibrated"))
    metrics.update(_error_metrics(cheap_error, "uncalibrated_cheap"))

    calibrated_mae = float(metrics["calibrated_mae_c"])
    cheap_mae = float(metrics["uncalibrated_cheap_mae_c"])
    metrics["mae_improvement_percent_vs_cheap"] = (
        float(100.0 * (cheap_mae - calibrated_mae) / cheap_mae) if np.isfinite(cheap_mae) and cheap_mae > 0 else float("nan")
    )

    calibrated_rate = frame["calibrated_rate_c_per_second"].to_numpy(float)
    reference_rate = frame["reference_rate_c_per_second"].to_numpy(float)
    metrics.update(_error_metrics(calibrated_rate - reference_rate, "dynamic_rate"))
    metrics["maximum_absolute_calibrated_rate_c_per_second"] = _safe_nan_stat(np.abs(calibrated_rate), "max")
    metrics["maximum_absolute_reference_rate_c_per_second"] = _safe_nan_stat(np.abs(reference_rate), "max")

    valid_residual = np.isfinite(calibrated_error)
    if valid_residual.any():
        residual_median = float(np.median(calibrated_error[valid_residual]))
        robust_scale = 1.4826 * float(np.median(np.abs(calibrated_error[valid_residual] - residual_median)))
        metrics["residuals_beyond_3_robust_sigma_fraction"] = (
            float(np.mean(np.abs(calibrated_error[valid_residual] - residual_median) > 3.0 * robust_scale))
            if robust_scale > 1e-9
            else 0.0
        )
    else:
        metrics["residuals_beyond_3_robust_sigma_fraction"] = float("nan")

    return metrics


def _plot_status_segments(ax, times: np.ndarray, values: np.ndarray, statuses: np.ndarray) -> None:
    if len(times) == 0:
        return

    start = 0
    for index in range(1, len(times) + 1):
        changed = index == len(times) or statuses[index] != statuses[start]
        if not changed:
            continue
        end = index
        left = max(0, start - 1)
        status = str(statuses[start])
        ax.plot(
            times[left:end],
            values[left:end],
            color=STATUS_COLORS.get(status, STATUS_COLORS["UNKNOWN"]),
            linewidth=2.2,
        )
        start = index


def _format_metric(metrics: dict[str, Any], key: str, digits: int = 4) -> str:
    value = metrics.get(key, float("nan"))
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "n/a"
    return "n/a" if not np.isfinite(value) else f"{value:.{digits}f}"


def _plot_results(frame: pd.DataFrame, output_path: Path, metrics: dict[str, Any], show: bool) -> None:
    if not show:
        import matplotlib

        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    figure = plt.figure(figsize=(18, 13), constrained_layout=True)
    grid = figure.add_gridspec(4, 1, height_ratios=[3.4, 1.5, 1.5, 1.7])
    ax_temperature = figure.add_subplot(grid[0])
    ax_error = figure.add_subplot(grid[1], sharex=ax_temperature)
    ax_uncertainty = figure.add_subplot(grid[2], sharex=ax_temperature)
    ax_summary = figure.add_subplot(grid[3])

    groups = list(frame["group"].drop_duplicates())
    for group_name in groups:
        group = frame[frame["group"] == group_name].sort_values("timestamp")
        times = pd.to_datetime(group["timestamp"], utc=True).to_numpy()

        ax_temperature.plot(
            times,
            group["reference_temperature_c"].to_numpy(float),
            color="black",
            linewidth=1.5,
            label="Reference sensor",
        )
        ax_temperature.plot(
            times,
            group["cheap_temperature_c"].to_numpy(float),
            color="#8e8e8e",
            linewidth=0.9,
            alpha=0.75,
            label="Cheap sensor",
        )
        ax_temperature.fill_between(
            times,
            group["lower_95_c"].to_numpy(float),
            group["upper_95_c"].to_numpy(float),
            color="#42a5f5",
            alpha=0.16,
            label="Prediction interval",
        )
        _plot_status_segments(
            ax_temperature,
            times,
            group["corrected_temperature_c"].to_numpy(float),
            group["status"].astype(str).to_numpy(),
        )

        ax_error.plot(times, group["error_c"].to_numpy(float), color="#1565c0", linewidth=1.0)
        ax_uncertainty.plot(times, group["uncertainty_scale_c"].to_numpy(float), color="#6a1b9a", linewidth=1.2)
        ax_uncertainty.plot(times, group["interval_width_c"].to_numpy(float), color="#ef6c00", linewidth=1.0)

    ax_temperature.set_title("Real-data temperature calibration: reference, cheap, and status-colored calibrated output")
    ax_temperature.set_ylabel("Temperature (°C)")
    ax_temperature.grid(True, alpha=0.25)

    status_handles = [
        Patch(facecolor=color, edgecolor=color, label=status)
        for status, color in STATUS_COLORS.items()
        if status in set(frame["status"].astype(str))
    ]
    ax_temperature.legend(
        handles=[
            Line2D([0], [0], color="black", label="Reference sensor"),
            Line2D([0], [0], color="#8e8e8e", label="Cheap sensor"),
            Line2D([0], [0], color="#2e7d32", linewidth=2.2, label="Calibrated VALID"),
            Patch(facecolor="#42a5f5", alpha=0.25, label="95% prediction interval"),
            *status_handles,
        ],
        loc="best",
        ncol=2,
    )

    ax_error.set_title("Calibration residual")
    ax_error.set_ylabel("Calibrated − reference (°C)")
    ax_error.axhline(0.0, color="black", linewidth=0.8)
    ax_error.grid(True, alpha=0.25)

    ax_uncertainty.set_title("Uncertainty diagnostics")
    ax_uncertainty.set_ylabel("°C")
    ax_uncertainty.plot([], [], color="#6a1b9a", label="Model scale")
    ax_uncertainty.plot([], [], color="#ef6c00", label="Interval width")
    ax_uncertainty.grid(True, alpha=0.25)
    ax_uncertainty.legend(loc="best")

    summary_lines = [
        "SCIENTIFIC SUMMARY",
        f"Predictions: {metrics['n_predictions']} | Runs: {metrics['number_of_runs']} | Valid reference labels: {metrics['n_valid_reference_labels']}",
        f"Calibrated MAE: {_format_metric(metrics, 'calibrated_mae_c')} °C | RMSE: {_format_metric(metrics, 'calibrated_rmse_c')} °C | Bias: {_format_metric(metrics, 'calibrated_bias_c')} °C",
        f"P95 absolute error: {_format_metric(metrics, 'calibrated_p95_abs_error_c')} °C | P99: {_format_metric(metrics, 'calibrated_p99_abs_error_c')} °C | Max: {_format_metric(metrics, 'calibrated_max_abs_error_c')} °C",
        f"Cheap MAE: {_format_metric(metrics, 'uncalibrated_cheap_mae_c')} °C | Improvement: {_format_metric(metrics, 'mae_improvement_percent_vs_cheap', 2)}%",
        f"Interval coverage: {_format_metric(metrics, 'interval_coverage', 3)} | Target: 0.950 | Mean width: {_format_metric(metrics, 'interval_mean_width_c')} °C",
        f"Median uncertainty scale: {_format_metric(metrics, 'uncertainty_median_scale_c')} °C | P95 scale: {_format_metric(metrics, 'uncertainty_p95_scale_c')} °C",
        f"Correlation calibrated/reference: {_format_metric(metrics, 'calibrated_reference_correlation', 4)} | Lag: {_format_metric(metrics, 'calibrated_to_reference_transition_lag_seconds', 2)} s",
        f"Dynamic-rate MAE: {_format_metric(metrics, 'dynamic_rate_mae_c')} °C/s | Fault/degraded fraction: {_format_metric(metrics, 'fault_or_degraded_fraction', 3)} | Statuses: {metrics['status_counts']}",
    ]
    ax_summary.axis("off")
    ax_summary.text(0.01, 0.95, "\n".join(summary_lines), va="top", ha="left", family="monospace", fontsize=10)

    figure.supxlabel("Time (UTC)")
    # Multi-month test partitions need coarser date ticks than matplotlib's
    # day-level default; adapt the locator to the covered time span.
    span_days = (
        pd.to_datetime(frame["timestamp"], utc=True).max()
        - pd.to_datetime(frame["timestamp"], utc=True).min()
    ).total_seconds() / 86400.0
    if span_days > 120:
        ax_temperature.xaxis.set_major_locator(matplotlib.dates.MonthLocator(interval=1))
        ax_temperature.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y-%m"))
    elif span_days > 20:
        ax_temperature.xaxis.set_major_locator(matplotlib.dates.WeekdayLocator(byweekday=0))
        ax_temperature.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y-%m-%d"))
    figure.autofmt_xdate()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(figure)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict and visualize a real-data test partition with scientific calibration metrics."
    )
    parser.add_argument("--windows", required=True, help="Path to a processed test partition .npz")
    parser.add_argument("--model", required=True, help="Hybrid model artifact directory")
    parser.add_argument("--monitor", default=None, help="Monitor artifact directory")
    parser.add_argument("--output", required=True, help="Output prediction CSV")
    parser.add_argument("--plot", default=None, help="Output PNG path")
    parser.add_argument("--metrics", default=None, help="Output JSON metrics path")
    parser.add_argument("--group", action="append", default=None, help="Optional group/run to include; repeat for multiple groups")
    parser.add_argument("--show", action="store_true", help="Open the plot in a desktop window")
    args = parser.parse_args()

    windows = load_windowed(args.windows)
    calibrator = Calibrator(Path(args.model), Path(args.monitor) if args.monitor else None)
    result = calibrator.predict(windows)

    cheap_source = "windows.raw_cheap"
    if windows.raw_cheap is not None:
        cheap = windows.raw_cheap.astype(float)
    else:
        cheap_source = "unavailable_in_window_file"
        cheap = np.full(len(windows), np.nan, dtype=float)

    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(windows.timestamps, utc=True),
            "group": windows.groups.astype(str),
            "cheap_temperature_c": cheap,
            "reference_temperature_c": windows.y.astype(float),
            "corrected_temperature_c": result.mean.astype(float),
            "uncertainty_scale_c": result.scale.astype(float),
            "lower_95_c": result.lower.astype(float),
            "upper_95_c": result.upper.astype(float),
            "status": np.asarray(result.status).astype(str),
        }
    ).reset_index(drop=True)

    for name, values in result.scores.items():
        frame[name] = np.asarray(values)

    frame["error_c"] = frame["corrected_temperature_c"] - frame["reference_temperature_c"]
    frame["interval_width_c"] = frame["upper_95_c"] - frame["lower_95_c"]
    frame["calibrated_rate_c_per_second"] = _group_rate(frame, "corrected_temperature_c")
    frame["reference_rate_c_per_second"] = _group_rate(frame, "reference_temperature_c")
    frame["cheap_rate_c_per_second"] = _group_rate(frame, "cheap_temperature_c")
    frame["rate_error_c_per_second"] = frame["calibrated_rate_c_per_second"] - frame["reference_rate_c_per_second"]

    if args.group:
        selected_groups = set(args.group)
        frame = frame[frame["group"].isin(selected_groups)].reset_index(drop=True)
        if frame.empty:
            raise ValueError(f"None of the requested groups were found: {sorted(selected_groups)}")

    metrics = _build_metrics(frame, cheap_source)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)

    plot_path = Path(args.plot) if args.plot else output_path.with_name(f"{output_path.stem}_calibration.png")
    metrics_path = Path(args.metrics) if args.metrics else output_path.with_name(f"{output_path.stem}_metrics.json")
    _plot_results(frame, plot_path, metrics, args.show)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(_json_safe(metrics), indent=2), encoding="utf-8")

    print(f"Wrote {len(frame):,} real-data predictions to {output_path}")
    print(f"Wrote visualization to {plot_path}")
    print(f"Wrote scientific metrics to {metrics_path}")


if __name__ == "__main__":
    main()
