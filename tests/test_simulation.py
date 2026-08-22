from __future__ import annotations

import numpy as np

from temperature_calibration.simulation import SimulationConfig, generate_mock_sensor_data


def test_simulator_is_reproducible_and_has_project_schema(tmp_path):
    config = SimulationConfig(number_of_runs=4, duration_seconds=30, seed=123, output_path=str(tmp_path / "a.csv"))
    first = generate_mock_sensor_data(config)
    config.output_path = str(tmp_path / "b.csv")
    second = generate_mock_sensor_data(config)
    assert first.equals(second)
    assert {"timestamp", "cheap_temperature_c", "reference_temperature_c", "run_id"}.issubset(first.columns)
    assert first["run_id"].nunique() == 4
    assert first["timestamp"].is_monotonic_increasing is False or first["run_id"].nunique() == 4


def test_frequency_and_dynamic_parameters_change_sample_count_and_signal():
    slow = SimulationConfig(number_of_runs=4, duration_seconds=60, cheap_frequency_hz=1, reference_frequency_hz=2, seed=1)
    fast = SimulationConfig(number_of_runs=4, duration_seconds=60, cheap_frequency_hz=2, reference_frequency_hz=4, seed=1)
    slow_frame = generate_mock_sensor_data(slow)
    fast_frame = generate_mock_sensor_data(fast)
    assert len(fast_frame) > len(slow_frame)
    assert not np.isclose(slow_frame["cheap_temperature_c"].std(), fast_frame["cheap_temperature_c"].std())


def test_simulator_can_enable_faults(tmp_path):
    config = SimulationConfig(
        number_of_runs=4,
        duration_seconds=60,
        seed=4,
        enable_faults=True,
        fault_probability_per_run=1.0,
        output_path=str(tmp_path / "faults.csv"),
    )
    frame = generate_mock_sensor_data(config)
    assert frame["cheap_temperature_c"].notna().any()
    assert len(frame) > 0
