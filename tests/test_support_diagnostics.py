from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.support_diagnostics import build_profile, score_windows


def _save_partition(path: Path, x: np.ndarray, y: np.ndarray) -> None:
    np.savez_compressed(
        path,
        x=x,
        y=y,
        timestamps=np.datetime64("2024-01-01T00:00:00", "s") + np.arange(len(x), dtype="timedelta64[s]"),
        groups=np.asarray(["run_a"] * len(x), dtype=object),
        feature_names=np.asarray(["cheap_temperature_c", "rate"], dtype=object),
    )


def test_support_profile_and_partition_summary(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    train_x = np.asarray([
        [[20.0, 0.0], [21.0, 0.1]],
        [[22.0, 0.0], [23.0, 0.1]],
    ])
    _save_partition(dataset / "train.npz", train_x, np.asarray([20.5, 22.5]))
    test_x = np.asarray([
        [[21.0, 0.05], [21.5, 0.05]],
        [[21.5, 0.05], [22.0, 0.05]],
    ])
    _save_partition(dataset / "test.npz", test_x, np.asarray([21.25, 21.75]))
    profile = build_profile(dataset)
    assert profile["n_training_windows"] == 2
    assert profile["feature_names"] == ["cheap_temperature_c", "rate"]
    assert profile["partitions"]["test"]["feature_ood_window_fraction"] == 0.0
    assert json.loads(json.dumps(profile))["schema_version"] == 1


def test_ood_flags_detect_strict_and_tail_support_breaches() -> None:
    profile = {
        "features": [
            {"name": "temperature", "min": 0.0, "max": 30.0, "q01": 10.0, "q99": 20.0},
            {"name": "rate", "min": -1.0, "max": 1.0, "q01": -0.5, "q99": 0.5},
        ]
    }
    x = np.asarray([
        [[15.0, 0.0], [16.0, 0.1]],
        [[31.0, 0.0], [31.0, 0.1]],
        [[15.0, 0.6], [16.0, 0.7]],
    ])
    flags = score_windows(x, profile)
    assert flags["ood_status"].tolist() == ["IN_SUPPORT", "OOD", "TAIL"]
    assert flags["ood_flag"].tolist() == [False, True, True]
