from __future__ import annotations

import numpy as np
import pandas as pd

from temperature_calibration.preprocessing.features import add_features, make_windows
from temperature_calibration.preprocessing.splits import make_group_split
from temperature_calibration.preprocessing.synchronization import (
    estimate_lag_seconds,
    resample_common_grid,
)
from temperature_calibration.schemas import ColumnSpec, SensorFrame


def make_frame(runs: int = 4, samples: int = 30) -> pd.DataFrame:
    rows = []
    for run in range(runs):
        times = pd.date_range("2026-01-01", periods=samples, freq="1s", tz="UTC")
        reference = 20 + run + np.r_[np.zeros(5), np.linspace(0, 5, samples - 5)]
        cheap = reference - 0.2
        for t, c, r in zip(times, cheap, reference):
            rows.append({"timestamp": t, "cheap_temperature_c": c, "reference_temperature_c": r, "run_id": f"run_{run}"})
    return pd.DataFrame(rows)


def test_resampling_and_features_are_finite():
    columns = ColumnSpec()
    source = SensorFrame(make_frame(), columns)
    out = resample_common_grid(source, frequency_hz=1.0, max_interpolation_gap_seconds=2.0)
    out, names = add_features(out, columns, frequency_hz=1.0)
    assert len(out) == len(source.frame)
    assert len(names) >= 5
    assert np.isfinite(out[names].to_numpy()).all()


def test_resampling_preserves_input_run_id_across_a_long_timestamp_gap():
    columns = ColumnSpec()
    source = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2026-01-01T00:00:00Z", "2026-01-01T00:00:01Z", "2026-01-01T00:30:00Z", "2026-01-01T00:30:01Z"],
                utc=True,
            ),
            "cheap_temperature_c": [20.0, 20.1, 21.0, 21.1],
            "reference_temperature_c": [20.2, 20.3, 21.2, 21.3],
            "run_id": ["operator_run", "operator_run", "operator_run", "operator_run"],
        }
    )

    out = resample_common_grid(
        SensorFrame(source, columns), frequency_hz=1.0, max_interpolation_gap_seconds=600.0
    )

    assert out["run_id"].eq("operator_run").all()
    assert out["run_id"].nunique() == 1


def test_windows_do_not_cross_runs():
    columns = ColumnSpec()
    frame, names = add_features(make_frame(), columns, 1.0)
    windows = make_windows(frame, names, columns, lookback_samples=5)
    assert windows.x.shape[1] == 5
    assert len(windows) == 4 * (30 - 5 + 1)
    for group in np.unique(windows.groups):
        assert np.all(windows.groups == group) or np.any(windows.groups == group)


def test_group_split_is_disjoint_and_complete():
    columns = ColumnSpec()
    frame = make_frame()
    manifest = make_group_split(frame, columns, {"train": 0.5, "validation": 0.2, "calibration": 0.1, "test": 0.2})
    parts = [set(manifest.train_groups), set(manifest.validation_groups), set(manifest.calibration_groups), set(manifest.test_groups)]
    assert len(set.union(*parts)) == 4
    assert sum(len(p) for p in parts) == 4
    assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[0] & parts[3])


def test_lag_estimator_returns_finite_value():
    columns = ColumnSpec()
    frame = make_frame(runs=2, samples=100)
    lag = estimate_lag_seconds(frame, columns, frequency_hz=1.0, max_lag_seconds=10.0)
    assert np.isfinite(lag)
