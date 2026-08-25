from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import correlate

from temperature_calibration.schemas import ColumnSpec, SensorFrame


@dataclass(frozen=True)
class SynchronizationResult:
    frame: pd.DataFrame
    frequency_hz: float
    estimated_lag_seconds: float


def resample_common_grid(
    sensor_frame: SensorFrame,
    frequency_hz: float,
    max_interpolation_gap_seconds: float = 2.0,
) -> pd.DataFrame:
    """Resample each input-defined run independently without creating new run IDs from gaps."""
    if frequency_hz <= 0:
        raise ValueError("frequency_hz must be positive")
    c = sensor_frame.columns
    source = sensor_frame.frame.copy()
    source[c.timestamp] = pd.to_datetime(source[c.timestamp], utc=True)
    step = pd.Timedelta(seconds=1.0 / frequency_hz)
    outputs: list[pd.DataFrame] = []
    for run_id, group in source.groupby(c.run, sort=False):
        group = group.sort_values(c.timestamp).drop_duplicates(c.timestamp, keep="last")
        if len(group) < 2:
            continue
        start, end = group[c.timestamp].iloc[0], group[c.timestamp].iloc[-1]
        grid = pd.date_range(start=start, end=end, freq=step, tz="UTC")
        indexed = group.set_index(c.timestamp)
        numeric = indexed[[col for col in [c.cheap, c.reference] if col in indexed]]
        union_index = indexed.index.union(grid).sort_values()
        interpolated = numeric.reindex(union_index).interpolate(method="time", limit_area="inside")
        resampled = interpolated.reindex(grid)
        before = pd.DataFrame(
            {col: pd.Series(True, index=indexed.index).reindex(grid).fillna(False).to_numpy() for col in numeric.columns},
            index=grid,
        )
        # Remove interpolation that spans a gap longer than the configured limit.
        original_times = indexed.index.view("int64") / 1e9
        grid_times = grid.view("int64") / 1e9
        positions = np.searchsorted(original_times, grid_times, side="left")
        valid_gap = np.ones(len(grid), dtype=bool)
        for i, pos in enumerate(positions):
            if 0 < pos < len(original_times):
                valid_gap[i] = (original_times[pos] - original_times[pos - 1]) <= max_interpolation_gap_seconds
        for col in resampled.columns:
            resampled.loc[~valid_gap, col] = np.nan
        resampled[c.run] = str(run_id)
        if c.condition in group.columns:
            resampled[c.condition] = str(group[c.condition].iloc[0])
        if c.unit in group.columns:
            resampled[c.unit] = str(group[c.unit].iloc[0])
        resampled[c.timestamp] = grid
        for col in [c.cheap, c.reference]:
            if col in before:
                resampled[f"{col}_was_observed"] = before[col].astype(int).to_numpy()
        outputs.append(resampled.reset_index(drop=True))
    if not outputs:
        raise ValueError("No run had at least two samples")
    return pd.concat(outputs, ignore_index=True).sort_values([c.run, c.timestamp]).reset_index(drop=True)


def _finite_difference(values: np.ndarray, dt: float) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if len(values) < 3:
        return np.zeros_like(values)
    return np.gradient(values, dt)


def estimate_lag_seconds(
    frame: pd.DataFrame,
    columns: ColumnSpec,
    frequency_hz: float,
    max_lag_seconds: float = 30.0,
    smoothing_window: int = 7,
) -> float:
    """Estimate cheap-minus-reference transition lag for initialization only."""
    dt = 1.0 / frequency_hz
    lag_samples: list[int] = []
    max_lag = max(1, round(max_lag_seconds * frequency_hz))
    for _, group in frame.groupby(columns.run):
        cheap = group[columns.cheap].to_numpy(float)
        ref = group[columns.reference].to_numpy(float)
        valid = np.isfinite(cheap) & np.isfinite(ref)
        if valid.sum() < 10:
            continue
        dc = _finite_difference(cheap[valid], dt)
        dr = _finite_difference(ref[valid], dt)
        if smoothing_window > 1:
            kernel = np.ones(smoothing_window) / smoothing_window
            dc = np.convolve(dc, kernel, mode="same")
            dr = np.convolve(dr, kernel, mode="same")
        dc -= np.mean(dc)
        dr -= np.mean(dr)
        corr = correlate(dc, dr, mode="full")
        lags = np.arange(-len(dc) + 1, len(dc))
        keep = np.abs(lags) <= max_lag
        if keep.any() and np.any(np.abs(corr[keep]) > 0):
            lag_samples.append(int(lags[keep][np.argmax(corr[keep])]))
    if not lag_samples:
        return 0.0
    return float(np.median(lag_samples) * dt)


def synchronize(
    sensor_frame: SensorFrame,
    frequency_hz: float,
    max_interpolation_gap_seconds: float,
    max_lag_seconds: float = 30.0,
) -> SynchronizationResult:
    frame = resample_common_grid(sensor_frame, frequency_hz, max_interpolation_gap_seconds)
    lag = estimate_lag_seconds(
        frame,
        sensor_frame.columns,
        frequency_hz=frequency_hz,
        max_lag_seconds=max_lag_seconds,
    )
    return SynchronizationResult(frame=frame, frequency_hz=frequency_hz, estimated_lag_seconds=lag)
