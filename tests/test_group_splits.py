from __future__ import annotations

import pandas as pd
import pytest

from temperature_calibration.preprocessing.splits import make_group_split
from temperature_calibration.schemas import ColumnSpec


def _frame(n_runs: int = 16, rows_per_run: int = 6) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for run_index in range(n_runs):
        condition = f"condition_{run_index // 2}"
        for sample in range(rows_per_run):
            cheap = 10.0 + run_index + 0.1 * sample
            rows.append(
                {
                    "timestamp": pd.Timestamp("2024-01-01", tz="UTC")
                    + pd.Timedelta(minutes=run_index * 20 + sample),
                    "cheap_temperature_c": cheap,
                    "reference_temperature_c": cheap - 1.0 + 0.02 * sample,
                    "run_id": f"run_{run_index:02d}",
                    "condition_id": condition,
                    "sensor_unit_id": f"unit_{run_index % 4}",
                }
            )
    return pd.DataFrame(rows)


def _columns() -> ColumnSpec:
    return ColumnSpec(
        timestamp="timestamp",
        cheap="cheap_temperature_c",
        reference="reference_temperature_c",
        run="run_id",
        condition="condition_id",
        unit="sensor_unit_id",
    )


def test_stratified_group_split_is_deterministic_disjoint_and_balanced() -> None:
    frame = _frame()
    fractions = {"train": 0.70, "validation": 0.10, "calibration": 0.10, "test": 0.10}
    first = make_group_split(frame, _columns(), fractions, seed=42, split_strategy="stratified_group")
    second = make_group_split(frame, _columns(), fractions, seed=42, split_strategy="stratified_group")

    assert first.as_dict() == second.as_dict()
    partitions = {
        "train": set(first.train_groups),
        "validation": set(first.validation_groups),
        "calibration": set(first.calibration_groups),
        "test": set(first.test_groups),
    }
    assert all(partitions.values())
    assert len(set().union(*partitions.values())) == frame["run_id"].nunique()
    for left_name, left in partitions.items():
        for right_name, right in partitions.items():
            if left_name != right_name:
                assert left.isdisjoint(right)

    overall_mean = frame["cheap_temperature_c"].mean()
    partition_means = []
    for groups in partitions.values():
        values = frame[frame["run_id"].isin(groups)]["cheap_temperature_c"]
        partition_means.append(float(values.mean()))
    assert max(abs(value - overall_mean) for value in partition_means) < 2.0
    assert first.metadata["strategy"] == "stratified_group"
    assert first.metadata["assignment_column"] == "run_id"


def test_super_group_split_keeps_all_runs_from_each_condition_together() -> None:
    frame = _frame(n_runs=16)
    fractions = {"train": 0.50, "validation": 0.1666666667, "calibration": 0.1666666667, "test": 0.1666666666}
    manifest = make_group_split(
        frame,
        _columns(),
        fractions,
        seed=7,
        group_by_column="condition_id",
        split_strategy="stratified_group",
    )
    groups = {
        "train": set(manifest.train_groups),
        "validation": set(manifest.validation_groups),
        "calibration": set(manifest.calibration_groups),
        "test": set(manifest.test_groups),
    }
    run_to_partition = {
        run: partition for partition, runs in groups.items() for run in runs
    }
    for condition, condition_frame in frame.groupby("condition_id"):
        assigned = {run_to_partition[str(run)] for run in condition_frame["run_id"].unique()}
        assert len(assigned) == 1, f"condition {condition} was split across partitions"
    assert manifest.metadata["assignment_column"] == "condition_id"


def test_legacy_random_group_strategy_remains_available() -> None:
    frame = _frame()
    fractions = {"train": 0.70, "validation": 0.10, "calibration": 0.10, "test": 0.10}
    manifest = make_group_split(frame, _columns(), fractions, seed=42, split_strategy="random_group")
    assert manifest.metadata["strategy"] == "random_group"
    assert len(manifest.train_groups) + len(manifest.validation_groups) + len(manifest.calibration_groups) + len(manifest.test_groups) == 16


def test_explicit_held_out_sensor_pair_is_test_only() -> None:
    frame = _frame(n_runs=20)
    frame["sensor_unit_id"] = frame["run_id"].map(
        lambda value: f"unit_{int(str(value).split('_')[1]) % 5}"
    )
    fractions = {"train": 0.70, "validation": 0.15, "calibration": 0.15, "test": 0.0}
    manifest = make_group_split(
        frame,
        _columns(),
        fractions,
        seed=42,
        group_by_column="run_id",
        split_strategy="stratified_group",
        held_out_group="unit_4",
        held_out_group_column="sensor_unit_id",
    )
    run_partition = {
        run: partition
        for partition, runs in {
            "train": manifest.train_groups,
            "validation": manifest.validation_groups,
            "calibration": manifest.calibration_groups,
            "test": manifest.test_groups,
        }.items()
        for run in runs
    }
    held_out_runs = set(frame.loc[frame["sensor_unit_id"] == "unit_4", "run_id"])
    assert held_out_runs
    assert all(run_partition[run] == "test" for run in held_out_runs)
    remaining_runs = set(frame["run_id"]) - held_out_runs
    assert all(run_partition[run] != "test" for run in remaining_runs)
    assert manifest.metadata["held_out_group"] == "unit_4"
    assert manifest.metadata["assignment_column"] == "run_id"
    assert manifest.metadata["held_out_group_column"] == "sensor_unit_id"
    assert set(manifest.test_groups) == held_out_runs
    assert manifest.metadata["fraction_basis"] == "non_held_out_development_runs"


def test_explicit_held_out_sensor_pair_rejects_a_nominal_test_fraction() -> None:
    frame = _frame(n_runs=20)
    frame["sensor_unit_id"] = frame["run_id"].map(
        lambda value: f"unit_{int(str(value).split('_')[1]) % 5}"
    )

    with pytest.raises(ValueError, match="test fraction to be 0"):
        make_group_split(
            frame,
            _columns(),
            {"train": 0.70, "validation": 0.10, "calibration": 0.10, "test": 0.10},
            group_by_column="run_id",
            held_out_group="unit_4",
            held_out_group_column="sensor_unit_id",
        )
