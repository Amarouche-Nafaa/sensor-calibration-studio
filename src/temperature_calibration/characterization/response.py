from __future__ import annotations

import numpy as np
import pandas as pd

from temperature_calibration.schemas import CharacterizationResult, ColumnSpec


def _robust_slope(values: np.ndarray, dt: float) -> np.ndarray:
    if len(values) < 3:
        return np.zeros_like(values)
    return np.gradient(values, dt)


def detect_steps(
    frame: pd.DataFrame,
    columns: ColumnSpec,
    frequency_hz: float,
    min_amplitude_c: float = 1.0,
) -> pd.DataFrame:
    rows: list[dict[str, float | str | int]] = []
    dt = 1.0 / frequency_hz
    for run_id, group in frame.groupby(columns.run, sort=False):
        group = group.sort_values(columns.timestamp).reset_index(drop=True)
        cheap = group[columns.cheap].to_numpy(float)
        ref = group[columns.reference].to_numpy(float)
        diff = np.abs(np.diff(ref, prepend=ref[0]))
        candidates = np.where(diff >= min_amplitude_c * 0.2)[0]
        for index in candidates:
            before_start = max(0, index - round(5.0 / dt))
            after_end = min(len(group), index + round(30.0 / dt))
            if after_end - before_start < 10:
                continue
            before = np.nanmedian(ref[before_start:index]) if index > before_start else ref[index]
            after = np.nanmedian(ref[min(index + 1, after_end - 1) : after_end])
            amplitude = after - before
            if abs(amplitude) < min_amplitude_c:
                continue
            rows.append(
                {
                    "run_id": str(run_id),
                    "index": int(index),
                    "timestamp": group[columns.timestamp].iloc[index],
                    "reference_before_c": float(before),
                    "reference_after_c": float(after),
                    "reference_amplitude_c": float(amplitude),
                    "cheap_value_at_step_c": float(cheap[index]),
                    "direction": "heating" if amplitude > 0 else "cooling",
                }
            )
    return pd.DataFrame(rows)


def estimate_step_time_constants(
    frame: pd.DataFrame,
    steps: pd.DataFrame,
    columns: ColumnSpec,
    frequency_hz: float,
    fraction: float = 0.6321205588,
) -> pd.DataFrame:
    dt = 1.0 / frequency_hz
    rows: list[dict[str, float | str]] = []
    for step in steps.itertuples(index=False):
        group = frame[frame[columns.run].astype(str) == str(step.run_id)].sort_values(columns.timestamp)
        ref = group[columns.reference].to_numpy(float)
        cheap = group[columns.cheap].to_numpy(float)
        start = int(step.index)
        amplitude = float(step.reference_amplitude_c)
        if start >= len(ref):
            continue
        target_ref = float(step.reference_before_c + fraction * amplitude)
        target_cheap = float(cheap[start] + fraction * (np.nanmedian(cheap[min(start + 1, len(cheap) - 1) :]) - cheap[start]))
        ref_after = np.where((ref[start:] - target_ref) * np.sign(amplitude) >= 0)[0]
        cheap_after = np.where((cheap[start:] - target_cheap) * np.sign(amplitude) >= 0)[0]
        if len(ref_after) == 0 or len(cheap_after) == 0:
            continue
        rows.append(
            {
                "run_id": str(step.run_id),
                "timestamp": step.timestamp,
                "direction": str(step.direction),
                "reference_tau_seconds": float(ref_after[0] * dt),
                "cheap_tau_seconds": float(cheap_after[0] * dt),
                "lag_difference_seconds": float((cheap_after[0] - ref_after[0]) * dt),
            }
        )
    return pd.DataFrame(rows)


def summarize_plateaus(
    frame: pd.DataFrame,
    columns: ColumnSpec,
    frequency_hz: float,
    min_duration_seconds: float = 30.0,
    slope_threshold_c_per_second: float = 0.01,
) -> pd.DataFrame:
    min_samples = max(3, round(min_duration_seconds * frequency_hz))
    rows: list[dict[str, float | str | int]] = []
    for run_id, group in frame.groupby(columns.run, sort=False):
        group = group.sort_values(columns.timestamp).reset_index(drop=True)
        ref = group[columns.reference].to_numpy(float)
        cheap = group[columns.cheap].to_numpy(float)
        slope = np.abs(_robust_slope(ref, 1.0 / frequency_hz))
        stable = slope <= slope_threshold_c_per_second
        start: int | None = None
        for i, is_stable in enumerate(np.r_[stable, False]):
            if is_stable and start is None:
                start = i
            if not is_stable and start is not None:
                if i - start >= min_samples:
                    rows.append(
                        {
                            "run_id": str(run_id),
                            "start_index": start,
                            "end_index": i - 1,
                            "duration_seconds": (i - start) / frequency_hz,
                            "reference_mean_c": float(np.nanmean(ref[start:i])),
                            "cheap_mean_c": float(np.nanmean(cheap[start:i])),
                            "bias_cheap_minus_reference_c": float(np.nanmean(cheap[start:i] - ref[start:i])),
                            "reference_std_c": float(np.nanstd(ref[start:i])),
                            "cheap_std_c": float(np.nanstd(cheap[start:i])),
                        }
                    )
                start = None
    return pd.DataFrame(rows)


def characterize(
    frame: pd.DataFrame,
    columns: ColumnSpec,
    frequency_hz: float,
    min_step_amplitude_c: float = 1.0,
    plateau_min_seconds: float = 30.0,
) -> CharacterizationResult:
    steps = detect_steps(frame, columns, frequency_hz, min_step_amplitude_c)
    time_constants = estimate_step_time_constants(frame, steps, columns, frequency_hz)
    plateaus = summarize_plateaus(frame, columns, frequency_hz, plateau_min_seconds)
    summary = pd.DataFrame(
        {
            "rows": [len(frame)],
            "runs": [frame[columns.run].nunique()],
            "cheap_mean_c": [frame[columns.cheap].mean()],
            "reference_mean_c": [frame[columns.reference].mean()],
            "raw_bias_mean_c": [(frame[columns.cheap] - frame[columns.reference]).mean()],
            "raw_mae_c": [(frame[columns.cheap] - frame[columns.reference]).abs().mean()],
            "median_cheap_tau_seconds": [time_constants.get("cheap_tau_seconds", pd.Series(dtype=float)).median()],
            "median_reference_tau_seconds": [time_constants.get("reference_tau_seconds", pd.Series(dtype=float)).median()],
        }
    )
    if not time_constants.empty:
        steps = steps.merge(time_constants, on=["run_id", "timestamp", "direction"], how="left")
    return CharacterizationResult(summary=summary, steps=steps, plateaus=plateaus)
