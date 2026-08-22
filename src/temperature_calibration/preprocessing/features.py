from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.preprocessing import StandardScaler

from temperature_calibration.schemas import ColumnSpec, WindowedDataset


@dataclass
class FeatureTransformer:
    scaler: StandardScaler | None = None
    feature_names: list[str] | None = None
    derivative_window: int = 7
    derivative_polyorder: int = 2

    def fit(self, frame: pd.DataFrame, feature_names: list[str]) -> FeatureTransformer:
        self.feature_names = feature_names
        self.scaler = StandardScaler().fit(frame[feature_names].to_numpy(float))
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        if self.scaler is None or self.feature_names is None:
            raise RuntimeError("FeatureTransformer must be fit before transform")
        return self.scaler.transform(frame[self.feature_names].to_numpy(float))

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        if self.scaler is None:
            raise RuntimeError("FeatureTransformer must be fit before inverse_transform")
        return self.scaler.inverse_transform(values)


def _causal_smooth(values: np.ndarray, window: int, polyorder: int) -> np.ndarray:
    """Causal trailing Savitzky-Golay smoothing, vectorized.

    Equivalent to the previous per-point implementation (each output point is
    the last sample of a Savitzky-Golay fit over its trailing window), but
    computed with a precomputed FIR kernel instead of a per-point Python
    loop. This is orders of magnitude faster on long real-data runs.
    """
    values = np.asarray(values, dtype=float)
    if window < 3 or len(values) < window:
        return values.copy()
    if window % 2 == 0:
        window += 1
    window = min(window, len(values) if len(values) % 2 else len(values) - 1)
    if window <= polyorder:
        return values.copy()
    # Trailing-window causal estimate = SG coefficients with pos=w-1
    # (evaluate the local polynomial at the NEWEST sample) dotted with the
    # time-reversed window. This equals the old per-point
    # savgol_filter(segment)[-1] result, computed as one convolution.
    from scipy.signal import savgol_coeffs

    coeffs = savgol_coeffs(window, polyorder, pos=window - 1)
    # smoothed[i] = dot(coeffs, values[i-w+1 : i+1][::-1]); np.convolve gives
    # exactly this at index i.
    smoothed = np.convolve(values, coeffs)
    out = np.empty_like(values)
    out[window - 1 :] = smoothed[window - 1 : len(values)]
    for i in range(min(window - 1, len(values))):
        segment = values[: i + 1][::-1]  # newest first
        local_window = len(segment)
        if local_window <= polyorder:
            out[i] = segment[0]
        else:
            if local_window % 2 == 0:
                local_window -= 1
            out[i] = np.dot(
                savgol_coeffs(local_window, polyorder, pos=local_window - 1),
                segment[:local_window],
            )
    return out


def add_features(
    frame: pd.DataFrame,
    columns: ColumnSpec,
    frequency_hz: float,
    derivative_window: int = 7,
    derivative_polyorder: int = 2,
    extra_numeric: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    if frequency_hz <= 0:
        raise ValueError("frequency_hz must be positive")
    out = frame.copy()
    dt = 1.0 / frequency_hz
    feature_names = [columns.cheap]
    extra_numeric = list(extra_numeric or [])
    if extra_numeric:
        timestamps = pd.to_datetime(out[columns.timestamp], utc=True)
        hour = timestamps.dt.hour.to_numpy(float) + timestamps.dt.minute.to_numpy(float) / 60.0
        phase = 2.0 * np.pi * hour / 24.0
        generated = {
            "time_of_day_sin": np.sin(phase),
            "time_of_day_cos": np.cos(phase),
            "is_night": ((hour < 6.0) | (hour >= 22.0)).astype(float),
            "is_day": ((hour >= 8.0) & (hour < 18.0)).astype(float),
            "is_evening": ((hour >= 18.0) & (hour < 22.0)).astype(float),
        }
        for name, values in generated.items():
            if name in extra_numeric:
                out[name] = values
    out[columns.cheap] = out[columns.cheap].astype(float)
    out["cheap_temperature_c_smooth"] = 0.0
    out["cheap_temperature_c_rate"] = 0.0
    out["cheap_temperature_c_acceleration"] = 0.0
    out["cheap_missing"] = out[columns.cheap].isna().astype(float)
    out["seconds_since_cheap_observation"] = 0.0

    for index in out.groupby(columns.run, sort=False).groups.values():
        idx = np.asarray(list(index), dtype=int)
        raw = out.loc[idx, columns.cheap].to_numpy(float)
        valid = np.isfinite(raw)
        if not valid.any():
            raw = np.zeros_like(raw)
        else:
            fill = pd.Series(raw).interpolate(limit_direction="both").to_numpy()
            raw = fill
        smooth = _causal_smooth(raw, derivative_window, derivative_polyorder)
        rate = np.gradient(smooth, dt)
        acceleration = np.gradient(rate, dt)
        out.loc[idx, "cheap_temperature_c_smooth"] = smooth
        out.loc[idx, "cheap_temperature_c_rate"] = rate
        out.loc[idx, "cheap_temperature_c_acceleration"] = acceleration
        observed = valid
        since = np.zeros(len(idx), dtype=float)
        age = 0.0
        for j, is_observed in enumerate(observed):
            if is_observed:
                age = 0.0
            else:
                age += dt
            since[j] = age
        out.loc[idx, "seconds_since_cheap_observation"] = since

    feature_names += [
        "cheap_temperature_c_smooth",
        "cheap_temperature_c_rate",
        "cheap_temperature_c_acceleration",
        "cheap_missing",
        "seconds_since_cheap_observation",
    ]
    for name in extra_numeric or []:
        if name in out.columns and pd.api.types.is_numeric_dtype(out[name]):
            out[name] = out[name].astype(float).interpolate(limit_direction="both")
            feature_names.append(name)
    out[feature_names] = out[feature_names].replace([np.inf, -np.inf], np.nan)
    out[feature_names] = out[feature_names].interpolate(limit_direction="both")
    if out[feature_names].isna().any().any():
        out[feature_names] = out[feature_names].fillna(0.0)
    return out, feature_names


def make_windows(
    frame: pd.DataFrame,
    feature_names: list[str],
    columns: ColumnSpec,
    lookback_samples: int,
    allowed_groups: set[str] | None = None,
    raw_frame: pd.DataFrame | None = None,
) -> WindowedDataset:
    if lookback_samples < 1:
        raise ValueError("lookback_samples must be >= 1")
    xs: list[np.ndarray] = []
    ys: list[float] = []
    timestamps: list[np.datetime64] = []
    groups: list[str] = []
    raw_by_group = {} if raw_frame is None else {str(k): v.sort_values(columns.timestamp).reset_index(drop=True) for k, v in raw_frame.groupby(columns.run, sort=False)}
    raw_cheap_values: list[float] = []
    for group_id, group in frame.groupby(columns.run, sort=False):
        if allowed_groups is not None and str(group_id) not in allowed_groups:
            continue
        group = group.sort_values(columns.timestamp).reset_index(drop=True)
        x = group[feature_names].to_numpy(float)
        y = group[columns.reference].to_numpy(float)
        for end in range(lookback_samples - 1, len(group)):
            start = end - lookback_samples + 1
            if not np.isfinite(x[start : end + 1]).all() or not np.isfinite(y[end]):
                continue
            xs.append(x[start : end + 1])
            ys.append(float(y[end]))
            timestamps.append(group[columns.timestamp].iloc[end].to_datetime64())
            groups.append(str(group_id))
            if raw_frame is not None:
                raw_group = raw_by_group[str(group_id)]
                raw_cheap_values.append(float(raw_group[columns.cheap].iloc[end]))
    if not xs:
        raise ValueError("No valid windows could be created")
    return WindowedDataset(
        x=np.stack(xs),
        y=np.asarray(ys, dtype=np.float32),
        timestamps=np.asarray(timestamps),
        groups=np.asarray(groups),
        feature_names=feature_names,
        raw_cheap=np.asarray(raw_cheap_values, dtype=np.float32) if raw_frame is not None else None,
    )
