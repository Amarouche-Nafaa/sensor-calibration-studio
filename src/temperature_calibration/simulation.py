from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class SimulationConfig:
    """Parameters for generating development-only paired sensor data.

    The simulator has an unobserved chamber/physical temperature, an imperfect
    reference sensor, and a cheaper sensor with different dynamics and defects.
    Parameters are deliberately explicit so experiments can be reproduced.
    """

    seed: int = 42
    start_time: str = "2026-08-14T10:00:00+00:00"
    number_of_runs: int = 12
    duration_seconds: float = 900.0
    gap_between_runs_seconds: float = 30.0
    reference_frequency_hz: float = 2.0
    cheap_frequency_hz: float = 1.0
    internal_frequency_hz: float = 20.0
    timestamp_jitter_seconds: float = 0.01
    cheap_clock_offset_seconds: float = 0.25
    cheap_clock_drift_ppm: float = 20.0

    ambient_min_c: float = 5.0
    ambient_max_c: float = 45.0
    reference_time_constant_seconds: float = 0.7
    cheap_time_constant_seconds: float = 8.0
    cheap_transport_delay_seconds: float = 0.5
    chamber_time_constant_seconds: float = 4.0

    reference_bias_c: float = 0.03
    reference_gain_error: float = 0.0005
    reference_noise_std_c: float = 0.025
    reference_resolution_c: float = 0.01
    cheap_bias_c: float = 0.45
    cheap_gain_error: float = 0.012
    cheap_quadratic_error: float = 0.00025
    cheap_hysteresis_c: float = 0.20
    cheap_noise_std_c: float = 0.16
    cheap_ar_noise_std_c: float = 0.05
    cheap_resolution_c: float = 0.1
    cheap_drift_c_per_hour: float = 0.08

    reference_dropout_probability: float = 0.0002
    cheap_dropout_probability: float = 0.002
    cheap_outlier_probability: float = 0.001
    cheap_outlier_std_c: float = 2.0
    cheap_stuck_probability: float = 0.0002
    stuck_duration_seconds: float = 10.0
    enable_faults: bool = False
    fault_probability_per_run: float = 0.35

    profile: str = "mixed"
    run_temperature_span_c: float = 25.0
    seed_temperature_c: float = 20.0
    conditions: tuple[str, ...] = ("still_air", "airflow", "contact", "insulated")
    sensor_unit_ids: tuple[str, ...] = ("cheap_unit_A",)
    output_path: str = "data/raw/paired_sensor.csv"
    columns: dict[str, str] = field(
        default_factory=lambda: {
            "timestamp": "timestamp",
            "cheap": "cheap_temperature_c",
            "reference": "reference_temperature_c",
            "run": "run_id",
            "condition": "condition_id",
            "unit": "sensor_unit_id",
        }
    )

    def validate(self) -> None:
        positive = {
            "duration_seconds": self.duration_seconds,
            "reference_frequency_hz": self.reference_frequency_hz,
            "cheap_frequency_hz": self.cheap_frequency_hz,
            "internal_frequency_hz": self.internal_frequency_hz,
            "reference_time_constant_seconds": self.reference_time_constant_seconds,
            "cheap_time_constant_seconds": self.cheap_time_constant_seconds,
            "chamber_time_constant_seconds": self.chamber_time_constant_seconds,
            "cheap_resolution_c": self.cheap_resolution_c,
            "reference_resolution_c": self.reference_resolution_c,
        }
        if any(float(value) <= 0 for value in positive.values()):
            raise ValueError(f"These simulation parameters must be positive: {positive}")
        if self.number_of_runs < 4:
            raise ValueError("number_of_runs must be at least 4 for the project split")
        if self.ambient_max_c <= self.ambient_min_c:
            raise ValueError("ambient_max_c must be greater than ambient_min_c")
        if self.profile not in {"steps", "ramps", "mixed", "random_walk"}:
            raise ValueError("profile must be steps, ramps, mixed, or random_walk")
        probabilities = {
            "reference_dropout_probability": self.reference_dropout_probability,
            "cheap_dropout_probability": self.cheap_dropout_probability,
            "cheap_outlier_probability": self.cheap_outlier_probability,
            "cheap_stuck_probability": self.cheap_stuck_probability,
            "fault_probability_per_run": self.fault_probability_per_run,
        }
        if any(not 0 <= float(value) <= 1 for value in probabilities.values()):
            raise ValueError(f"Probabilities must lie in [0, 1]: {probabilities}")


def _first_order_response(input_signal: np.ndarray, dt: float, tau: float, initial: float) -> np.ndarray:
    """Simulate a stable first-order sensor/chamber response."""
    alpha = float(np.exp(-dt / max(tau, 1e-9)))
    output = np.empty_like(input_signal, dtype=float)
    state = float(initial)
    for index, value in enumerate(input_signal):
        state = alpha * state + (1.0 - alpha) * float(value)
        output[index] = state
    return output


def _profile_setpoint(time_s: np.ndarray, rng: np.random.Generator, config: SimulationConfig, run_index: int) -> np.ndarray:
    low = config.ambient_min_c + 1.5 * np.sin(run_index)
    high = min(config.ambient_max_c, low + config.run_temperature_span_c + 2.0 * np.cos(run_index))
    duration = float(time_s[-1]) if len(time_s) else config.duration_seconds
    if config.profile == "random_walk":
        noise = rng.normal(0.0, 0.08, len(time_s))
        walk = np.cumsum(noise)
        return np.clip(config.seed_temperature_c + walk, low, high)
    if config.profile == "ramps":
        midpoint = duration * 0.52
        down = np.clip((time_s - midpoint) / max(duration - midpoint, 1.0), 0, 1)
        up = np.clip(time_s / max(midpoint, 1.0), 0, 1)
        return low + (high - low) * up - (high - low) * down
    if config.profile == "steps":
        n_steps = 5
        edges = np.linspace(0.0, duration, n_steps + 1)
        values = np.linspace(low, high, n_steps)
        return np.asarray([values[min(np.searchsorted(edges[1:], t, side="right"), n_steps - 1)] for t in time_s])
    # Mixed profile: ramps, plateaus, and a small excitation ripple.
    phase = time_s / max(duration, 1.0)
    base = np.where(phase < 0.28, low + (high - low) * phase / 0.28, high)
    base = np.where(phase > 0.58, high - (high - low) * (phase - 0.58) / 0.42, base)
    ripple = 0.35 * np.sin(2.0 * np.pi * time_s / 47.0)
    return np.clip(base + ripple, low, high)


def _sample_times(duration_s: float, frequency_hz: float, rng: np.random.Generator, jitter_s: float, clock_offset_s: float = 0.0, clock_drift_ppm: float = 0.0) -> np.ndarray:
    nominal = np.arange(0.0, duration_s + 1e-9, 1.0 / frequency_hz)
    jitter = rng.normal(0.0, jitter_s, len(nominal)) if jitter_s > 0 else np.zeros(len(nominal))
    drift = nominal * clock_drift_ppm * 1e-6
    sampled = nominal + jitter + clock_offset_s + drift
    sampled = np.maximum.accumulate(sampled)
    return sampled[(sampled >= 0.0) & (sampled <= duration_s)]


def _quantize(values: np.ndarray, resolution_c: float) -> np.ndarray:
    return np.round(values / resolution_c) * resolution_c


def _apply_stuck_fault(values: np.ndarray, sample_times: np.ndarray, rng: np.random.Generator, config: SimulationConfig) -> np.ndarray:
    values = values.copy()
    if not config.enable_faults or rng.random() >= config.fault_probability_per_run:
        return values
    start = int(rng.integers(0, max(1, len(values) - 2)))
    end_time = sample_times[start] + config.stuck_duration_seconds
    end = int(np.searchsorted(sample_times, end_time, side="right"))
    values[start:end] = values[start]
    return values


def _simulate_run(run_index: int, run_start: datetime, rng: np.random.Generator, config: SimulationConfig) -> pd.DataFrame:
    internal_dt = 1.0 / config.internal_frequency_hz
    internal_time = np.arange(0.0, config.duration_seconds + internal_dt * 0.5, internal_dt)
    setpoint = _profile_setpoint(internal_time, rng, config, run_index)
    physical = _first_order_response(setpoint, internal_dt, config.chamber_time_constant_seconds, config.seed_temperature_c)
    reference_state = _first_order_response(physical, internal_dt, config.reference_time_constant_seconds, physical[0])
    delayed_physical = np.interp(
        np.maximum(internal_time - config.cheap_transport_delay_seconds, 0.0),
        internal_time,
        physical,
    )
    cheap_state = _first_order_response(delayed_physical, internal_dt, config.cheap_time_constant_seconds, physical[0])
    derivative = np.gradient(cheap_state, internal_dt)
    condition = config.conditions[run_index % len(config.conditions)]
    unit = config.sensor_unit_ids[run_index % len(config.sensor_unit_ids)]
    condition_bias = {"still_air": 0.0, "airflow": -0.12, "contact": 0.18, "insulated": 0.28}.get(condition, 0.0)
    unit_bias = 0.07 * (run_index % max(len(config.sensor_unit_ids), 1))

    ref_times = _sample_times(config.duration_seconds, config.reference_frequency_hz, rng, config.timestamp_jitter_seconds)
    cheap_times = _sample_times(
        config.duration_seconds,
        config.cheap_frequency_hz,
        rng,
        config.timestamp_jitter_seconds,
        config.cheap_clock_offset_seconds,
        config.cheap_clock_drift_ppm,
    )
    ref_clean = np.interp(ref_times, internal_time, reference_state)
    cheap_clean = np.interp(cheap_times, internal_time, cheap_state)
    cheap_derivative = np.interp(cheap_times, internal_time, derivative)
    elapsed_hours = cheap_times / 3600.0

    ref_values = (1.0 + config.reference_gain_error) * ref_clean + config.reference_bias_c
    ref_values += rng.normal(0.0, config.reference_noise_std_c, len(ref_values))
    ref_values = _quantize(ref_values, config.reference_resolution_c)
    ref_missing = rng.random(len(ref_values)) < config.reference_dropout_probability
    ref_values[ref_missing] = np.nan

    cheap_values = (
        (1.0 + config.cheap_gain_error) * cheap_clean
        + config.cheap_bias_c
        + config.cheap_quadratic_error * (cheap_clean - config.seed_temperature_c) ** 2
        + condition_bias
        + unit_bias
        + config.cheap_hysteresis_c * np.sign(cheap_derivative)
        + config.cheap_drift_c_per_hour * elapsed_hours
    )
    cheap_values += rng.normal(0.0, config.cheap_noise_std_c, len(cheap_values))
    ar_noise = np.zeros(len(cheap_values), dtype=float)
    for i in range(1, len(ar_noise)):
        ar_noise[i] = 0.85 * ar_noise[i - 1] + rng.normal(0.0, config.cheap_ar_noise_std_c)
    cheap_values += ar_noise
    outlier_mask = rng.random(len(cheap_values)) < config.cheap_outlier_probability
    cheap_values[outlier_mask] += rng.normal(0.0, config.cheap_outlier_std_c, int(outlier_mask.sum()))
    cheap_values = _apply_stuck_fault(cheap_values, cheap_times, rng, config)
    cheap_values[rng.random(len(cheap_values)) < config.cheap_dropout_probability] = np.nan
    cheap_values = _quantize(cheap_values, config.cheap_resolution_c)

    base_seconds = (run_start - datetime(1970, 1, 1, tzinfo=timezone.utc)).total_seconds()
    ref_timestamps = [datetime.fromtimestamp(base_seconds + t, tz=timezone.utc).isoformat().replace("+00:00", "Z") for t in ref_times]
    cheap_timestamps = [datetime.fromtimestamp(base_seconds + t, tz=timezone.utc).isoformat().replace("+00:00", "Z") for t in cheap_times]
    ref_frame = pd.DataFrame({"timestamp": pd.to_datetime(ref_timestamps, utc=True), "reference_temperature_c": ref_values})
    cheap_frame = pd.DataFrame({"timestamp": pd.to_datetime(cheap_timestamps, utc=True), "cheap_temperature_c": cheap_values})
    merged = pd.merge_asof(
        cheap_frame.sort_values("timestamp"),
        ref_frame.sort_values("timestamp"),
        on="timestamp",
        direction="nearest",
        tolerance=pd.Timedelta(
            seconds=max(
                0.5 / min(config.reference_frequency_hz, config.cheap_frequency_hz),
                3.0 * config.timestamp_jitter_seconds + abs(config.cheap_clock_offset_seconds) + 0.1,
            )
        ),
    )
    merged["run_id"] = f"run_{run_index + 1:03d}_{condition}"
    merged["condition_id"] = condition
    merged["sensor_unit_id"] = unit
    return merged[["timestamp", "cheap_temperature_c", "reference_temperature_c", "run_id", "condition_id", "sensor_unit_id"]]


def generate_mock_sensor_data(config: SimulationConfig | None = None, output_path: str | Path | None = None) -> pd.DataFrame:
    """Generate a realistic development dataset and optionally save it as CSV.

    This data is for software development and pipeline testing only. It cannot
    replace measurements from the actual sensor pair when reporting accuracy.
    """
    config = config or SimulationConfig()
    config.validate()
    rng = np.random.default_rng(config.seed)
    run_start = datetime.fromisoformat(config.start_time.replace("Z", "+00:00"))
    frames = []
    for run_index in range(config.number_of_runs):
        frames.append(_simulate_run(run_index, run_start, rng, config))
        run_start += timedelta(seconds=config.duration_seconds + config.gap_between_runs_seconds)
    result = pd.concat(frames, ignore_index=True)
    result["timestamp"] = pd.to_datetime(result["timestamp"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    output_path = Path(output_path or config.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result
