from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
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


def _finite(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=float)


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
        positions = group.index.to_numpy()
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
    """Estimate the lag between two channels using their first differences."""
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
        if len(x) < 12:
            continue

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
    valid = np.isfinite(frame[first].to_numpy(float)) & np.isfinite(frame[second].to_numpy(float))
    if valid.sum() < 2:
        return float("nan")
    return float(np.corrcoef(frame.loc[valid, first], frame.loc[valid, second])[0, 1])


def _build_metrics(frame: pd.DataFrame, cheap_source: str) -> dict[str, object]:
    reference = frame["reference_temperature_c"].to_numpy(float)
    calibrated = frame["corrected_temperature_c"].to_numpy(float)
    cheap = frame["cheap_temperature_c"].to_numpy(float)
    lower = frame["lower_95_c"].to_numpy(float)
    upper = frame["upper_95_c"].to_numpy(float)
    scale = frame["uncertainty_scale_c"].to_numpy(float)

    valid_reference = np.isfinite(reference)
    calibrated_error = calibrated - reference
    cheap_error = cheap - reference
    interval_valid = valid_reference & np.isfinite(lower) & np.isfinite(upper)
    covered = interval_valid & (reference >= lower) & (reference <= upper)
    interval_width = upper - lower

    metrics: dict[str, object] = {
        "n_predictions": int(len(frame)),
        "n_valid_reference_labels": int(valid_reference.sum()),
        "cheap_value_source": cheap_source,
        "number_of_runs": int(frame["group"].nunique()),
        "missing_cheap_fraction": float(np.mean(~np.isfinite(cheap))),
        "status_counts": {str(k): int(v) for k, v in frame["status"].value_counts().items()},
        "fault_or_degraded_fraction": float(np.mean(frame["status"].isin(["FAULT", "DEGRADED"]))),
        "interval_coverage": float(np.mean(covered[interval_valid])) if interval_valid.any() else float("nan"),
        "interval_target_coverage_nominal": 0.95,
        "interval_mean_width_c": float(np.nanmean(interval_width)),
        "interval_median_width_c": float(np.nanmedian(interval_width)),
        "interval_p95_width_c": float(np.nanquantile(interval_width, 0.95)),
        "uncertainty_median_scale_c": float(np.nanmedian(scale)),
        "uncertainty_p95_scale_c": float(np.nanquantile(scale, 0.95)),
        "calibrated_reference_correlation": _correlation(frame, "corrected_temperature_c", "reference_temperature_c"),
        "cheap_reference_correlation": _correlation(frame, "cheap_temperature_c", "reference_temperature_c"),
        "cheap_to_reference_transition_lag_seconds": _estimate_transition_lag(frame, "cheap_temperature_c", "reference_temperature_c"),
        "calibrated_to_reference_transition_lag_seconds": _estimate_transition_lag(frame, "corrected_temperature_c", "reference_temperature_c"),
    }

    metrics.update(_error_metrics(calibrated_error, "calibrated"))
    metrics.update(_error_metrics(cheap_error, "uncalibrated_cheap"))

    calibrated_mae = float(metrics["calibrated_mae_c"])
    cheap_mae = float(metrics["uncalibrated_cheap_mae_c"])
    metrics["mae_improvement_percent_vs_cheap"] = (
        float(100.0 * (cheap_mae - calibrated_mae) / cheap_mae) if cheap_mae > 0 else float("nan")
    )

    calibrated_rate = frame["calibrated_rate_c_per_second"].to_numpy(float)
    reference_rate = frame["reference_rate_c_per_second"].to_numpy(float)
    rate_error = calibrated_rate - reference_rate
    metrics.update(_error_metrics(rate_error, "dynamic_rate"))
    metrics["maximum_absolute_calibrated_rate_c_per_second"] = float(np.nanmax(np.abs(calibrated_rate)))
    metrics["maximum_absolute_reference_rate_c_per_second"] = float(np.nanmax(np.abs(reference_rate)))

    robust_scale = 1.4826 * np.nanmedian(np.abs(calibrated_error - np.nanmedian(calibrated_error)))
    if np.isfinite(robust_scale) and robust_scale > 1e-9:
        metrics["residuals_beyond_3_robust_sigma_fraction"] = float(
            np.mean(np.abs(calibrated_error - np.nanmedian(calibrated_error)) > 3.0 * robust_scale)
        )
    else:
        metrics["residuals_beyond_3_robust_sigma_fraction"] = 0.0

    return metrics


def _plot_status_segments(ax, times, values, statuses) -> None:
    """Draw a continuous line whose color changes with monitor status."""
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


def _plot_results(frame: pd.DataFrame, output_path: Path, metrics: dict[str, object], show: bool) -> None:
    if not show:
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
    for group_index, group_name in enumerate(groups):
        group = frame[frame["group"] == group_name].sort_values("timestamp")
        times = pd.to_datetime(group["timestamp"], utc=True)
        label_suffix = "" if group_index == 0 else "_hidden"

        ax_temperature.plot(
            times,
            group["reference_temperature_c"],
            color="black",
            linewidth=1.5,
            label="Reference sensor" if group_index == 0 else label_suffix,
        )
        ax_temperature.plot(
            times,
            group["cheap_temperature_c"],
            color="#8e8e8e",
            linewidth=0.9,
            alpha=0.75,
            label="Cheap sensor" if group_index == 0 else label_suffix,
        )
        ax_temperature.fill_between(
            times,
            group["lower_95_c"].to_numpy(float),
            group["upper_95_c"].to_numpy(float),
            color="#42a5f5",
            alpha=0.16,
            label="Prediction interval" if group_index == 0 else label_suffix,
        )
        _plot_status_segments(
            ax_temperature,
            times,
            group["corrected_temperature_c"].to_numpy(float),
            group["status"].astype(str).to_numpy(),
        )

        ax_error.plot(times, group["error_c"], color="#1565c0", linewidth=1.0)
        ax_error.axhline(0.0, color="black", linewidth=0.8)
        ax_uncertainty.plot(times, group["uncertainty_scale_c"], color="#6a1b9a", linewidth=1.2, label="Model scale")
        ax_uncertainty.plot(times, group["interval_width_c"], color="#ef6c00", linewidth=1.0, label="Interval width")

    ax_temperature.set_title("Temperature calibration: reference, cheap, and status-colored calibrated output")
    ax_temperature.set_ylabel("Temperature (°C)")
    ax_temperature.grid(True, alpha=0.25)
    ax_temperature.legend(loc="best")

    status_handles = [
        Patch(facecolor=color, edgecolor=color, label=status)
        for status, color in STATUS_COLORS.items()
        if status in set(frame["status"].astype(str))
    ]
    ax_temperature.legend(
        handles=[
            Line2D([0], [0], color="black", label="Reference sensor"),
            Line2D([0], [0], color="#8e8e8e", label="Cheap sensor"),
            Line2D([0], [0], color="#1565c0", linewidth=2.2, label="Calibrated output"),
            Patch(facecolor="#42a5f5", alpha=0.25, label="Prediction interval"),
            *status_handles,
        ],
        loc="best",
        ncol=2,
    )

    ax_error.set_title("Calibration residual")
    ax_error.set_ylabel("Calibrated − reference (°C)")
    ax_error.grid(True, alpha=0.25)

    ax_uncertainty.set_title("Uncertainty diagnostics")
    ax_uncertainty.set_ylabel("°C")
    ax_uncertainty.grid(True, alpha=0.25)
    ax_uncertainty.legend(loc="best")

    summary_lines = [
        "SCIENTIFIC SUMMARY",
        f"Predictions: {metrics['n_predictions']} | Runs: {metrics['number_of_runs']} | Valid reference labels: {metrics['n_valid_reference_labels']}",
        f"Calibrated MAE: {metrics['calibrated_mae_c']:.4f} °C | RMSE: {metrics['calibrated_rmse_c']:.4f} °C | Bias: {metrics['calibrated_bias_c']:.4f} °C",
        f"P95 absolute error: {metrics['calibrated_p95_abs_error_c']:.4f} °C | P99: {metrics['calibrated_p99_abs_error_c']:.4f} °C | Max: {metrics['calibrated_max_abs_error_c']:.4f} °C",
        f"Cheap MAE: {metrics['uncalibrated_cheap_mae_c']:.4f} °C | Improvement: {metrics['mae_improvement_percent_vs_cheap']:.2f}%",
        f"Interval coverage: {metrics['interval_coverage']:.3f} | Target: {metrics['interval_target_coverage_nominal']:.2f} | Mean width: {metrics['interval_mean_width_c']:.4f} °C",
        f"Median uncertainty scale: {metrics['uncertainty_median_scale_c']:.4f} °C | P95 scale: {metrics['uncertainty_p95_scale_c']:.4f} °C",
        f"Calibrated/reference correlation: {metrics['calibrated_reference_correlation']:.4f} | Calibrated lag: {metrics['calibrated_to_reference_transition_lag_seconds']:.3f} s",
        f"Rate MAE: {metrics['dynamic_rate_mae_c']:.5f} °C/s | Fault/degraded fraction: {metrics['fault_or_degraded_fraction']:.3f} | Status counts: {metrics['status_counts']}",
    ]
    ax_summary.axis("off")
    ax_summary.text(0.01, 0.95, "\n".join(summary_lines), va="top", ha="left", family="monospace", fontsize=10)

    figure.supxlabel("Time (UTC)")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run temperature calibration inference, export predictions, and create scientific diagnostics."
    )
    parser.add_argument("--windows", required=True, help="Path to a processed partition .npz")
    parser.add_argument("--model", required=True, help="Hybrid artifact directory")
    parser.add_argument("--monitor", default=None, help="Monitor artifact directory")
    parser.add_argument("--output", required=True, help="Output prediction CSV")
    parser.add_argument("--plot", default=None, help="Output PNG path; defaults to the CSV path with .png extension")
    parser.add_argument("--metrics", default=None, help="Output JSON metrics path; defaults to <output>_metrics.json")
    parser.add_argument("--group", action="append", default=None, help="Optional run/group to visualize; repeat for multiple groups")
    parser.add_argument("--show", action="store_true", help="Also open the plot in a desktop window")
    args = parser.parse_args()

    windows = load_windowed(args.windows)
    result = Calibrator(Path(args.model), Path(args.monitor) if args.monitor else None).predict(windows)

    timestamp = pd.to_datetime(windows.timestamps, utc=True)
    cheap_values = windows.raw_cheap if windows.raw_cheap is not None else windows.x[:, -1, 0]
    cheap_source = "raw_cheap" if windows.raw_cheap is not None else "model_input_channel_fallback"

    output = pd.DataFrame(
        {
            "timestamp": timestamp,
            "group": windows.groups.astype(str),
            "cheap_temperature_c": cheap_values,
            "reference_temperature_c": windows.y,
            "corrected_temperature_c": result.mean,
            "uncertainty_scale_c": result.scale,
            "lower_95_c": result.lower,
            "upper_95_c": result.upper,
            "interval_width_c": result.upper - result.lower,
            "status": result.status.astype(str),
        }
    )
    for name, values in result.scores.items():
        output[name] = values

    output["error_c"] = output["corrected_temperature_c"] - output["reference_temperature_c"]
    output["absolute_error_c"] = np.abs(output["error_c"])
    output["interval_covered"] = (
        (output["reference_temperature_c"] >= output["lower_95_c"])
        & (output["reference_temperature_c"] <= output["upper_95_c"])
    )
    output["uncertainty_normalized_abs_error"] = output["absolute_error_c"] / output["uncertainty_scale_c"].clip(lower=1e-6)
    output["cheap_rate_c_per_second"] = _group_rate(output, "cheap_temperature_c")
    output["reference_rate_c_per_second"] = _group_rate(output, "reference_temperature_c")
    output["calibrated_rate_c_per_second"] = _group_rate(output, "corrected_temperature_c")

    if args.group:
        selected = {str(group) for group in args.group}
        output = output[output["group"].isin(selected)].copy()
        if output.empty:
            raise ValueError(f"None of the requested groups were found: {sorted(selected)}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)

    metrics = _build_metrics(output, cheap_source)
    metrics_path = Path(args.metrics) if args.metrics else output_path.with_name(f"{output_path.stem}_metrics.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2, allow_nan=True), encoding="utf-8")

    plot_path = Path(args.plot) if args.plot else output_path.with_suffix(".png")
    _plot_results(output, plot_path, metrics, args.show)

    print(f"Wrote {len(output):,} predictions to {output_path}")
    print(f"Wrote diagnostic plot to {plot_path}")
    print(f"Wrote scientific metrics to {metrics_path}")
    print(json.dumps(metrics, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()

