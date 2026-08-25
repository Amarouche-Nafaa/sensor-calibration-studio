"""Safe local launcher for the established Windows temperature training pipeline."""

from __future__ import annotations

import platform
import re
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class TemperaturePipelineRequest:
    experiment_number: str
    real_data_relative_path: str
    config_relative_path: str
    lookback_seconds: float | None = None
    model_mode: str | None = None
    epochs: int | None = None
    ensemble_size: int | None = None
    learning_rate: float | None = None
    nominal_sampling_interval_seconds: float | None = None
    random_seed: int | None = None
    timestamp_column: str | None = None
    cheap_column: str | None = None
    reference_column: str | None = None
    run_column: str | None = None
    sensor_unit_column: str | None = None
    condition_column: str | None = None
    held_out_sensor_unit: str | None = None
    development_fractions: Mapping[str, float] | None = None
    output_root: str | None = None


def _safe_relative_path(value: str, label: str) -> str:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{label} must be a safe project-relative path")
    return str(path)


def build_temperature_pipeline_command(project_root: str | Path, request: TemperaturePipelineRequest) -> list[str]:
    root = Path(project_root).resolve()
    if not request.experiment_number.strip().replace("_", "").replace("-", "").isalnum():
        raise ValueError("Experiment number may contain only letters, numbers, hyphens, and underscores")
    data_relative = _safe_relative_path(request.real_data_relative_path, "Real-data path")
    config_relative = _safe_relative_path(request.config_relative_path, "Configuration path")
    script = root / "run_pipeline_real_data.ps1"
    if not script.exists():
        raise FileNotFoundError(f"Temperature pipeline script not found: {script}")
    if not (root / "real_data" / data_relative).exists():
        raise FileNotFoundError(f"Temperature data CSV not found under real_data: {data_relative}")
    if not (root / config_relative).exists():
        raise FileNotFoundError(f"Temperature configuration not found: {config_relative}")
    command = [
        "powershell.exe",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(script),
        "-ExperimentNumber",
        request.experiment_number,
        "-RealDataRelativePath",
        data_relative,
        "-SourceConfigRelativePath",
        config_relative,
    ]
    if request.output_root:
        command.extend(["-OutputRoot", str(Path(request.output_root).expanduser().resolve())])
    return command


def stage_temperature_csv(
    project_root: str | Path,
    filename: str,
    contents: bytes,
    experiment_number: str,
) -> str:
    """Save a Streamlit-selected CSV under local real_data for the retained pipeline."""

    root = Path(project_root).resolve()
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name)
    if not safe_name.lower().endswith(".csv"):
        raise ValueError("The selected temperature dataset must be a CSV file")
    safe_experiment = re.sub(r"[^A-Za-z0-9_-]+", "_", experiment_number).strip("_")
    if not safe_experiment:
        raise ValueError("Experiment number must contain letters, numbers, hyphens, or underscores")
    destination_dir = root / "real_data" / "studio_uploads"
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / f"{safe_experiment}_{safe_name}"
    destination.write_bytes(contents)
    return str(destination.relative_to(root / "real_data"))


def studio_temperature_launch_log_path(project_root: str | Path, experiment_number: str) -> Path:
    """Return an ignored runtime log path that pipeline output cleanup cannot remove."""

    root = Path(project_root).resolve()
    safe_experiment = re.sub(r"[^A-Za-z0-9_.-]+", "_", experiment_number).strip("._")
    if not safe_experiment:
        raise ValueError("Experiment ID must contain at least one letter or number")
    return root / ".studio_runtime" / "temperature_logs" / f"ex_real_{safe_experiment}_studio_launch.log"


def write_temperature_override_config(project_root: str | Path, request: TemperaturePipelineRequest) -> TemperaturePipelineRequest:
    """Write a local derived YAML only when supported full-model controls were changed."""

    overrides_requested = any(
        value is not None
        for value in (
            request.lookback_seconds,
            request.model_mode,
            request.epochs,
            request.ensemble_size,
            request.learning_rate,
            request.nominal_sampling_interval_seconds,
            request.random_seed,
            request.timestamp_column,
            request.cheap_column,
            request.reference_column,
            request.run_column,
            request.sensor_unit_column,
            request.condition_column,
            request.held_out_sensor_unit,
            request.development_fractions,
        )
    )
    if not overrides_requested:
        return request
    root = Path(project_root).resolve()
    source_relative = _safe_relative_path(request.config_relative_path, "Configuration path")
    source = root / source_relative
    if not source.exists():
        raise FileNotFoundError(f"Temperature configuration not found: {source}")
    config = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    data = config.setdefault("data", {})
    model = config.setdefault("model", {})
    training = config.setdefault("training", {})
    model_mode = config.setdefault("model_mode", {})
    splits = config.setdefault("splits", {})
    experiment = config.setdefault("experiment", {})
    if request.lookback_seconds is not None:
        if request.lookback_seconds <= 0:
            raise ValueError("Lookback seconds must be positive")
        data["lookback_seconds"] = float(request.lookback_seconds)
    if request.model_mode is not None:
        if request.model_mode not in {"hy", "noph"}:
            raise ValueError("Temperature model mode must be 'hy' or 'noph'")
        model_mode["mode"] = request.model_mode
    if request.epochs is not None:
        if request.epochs < 1:
            raise ValueError("Epochs must be at least 1")
        training["epochs"] = int(request.epochs)
    if request.ensemble_size is not None:
        if request.ensemble_size < 1:
            raise ValueError("Ensemble size must be at least 1")
        model["ensemble_size"] = int(request.ensemble_size)
    if request.learning_rate is not None:
        if request.learning_rate <= 0:
            raise ValueError("Learning rate must be positive")
        training["learning_rate"] = float(request.learning_rate)
    if request.nominal_sampling_interval_seconds is not None:
        if request.nominal_sampling_interval_seconds <= 0:
            raise ValueError("Nominal sampling interval must be positive")
        frequency_hz = 1.0 / float(request.nominal_sampling_interval_seconds)
        data["input_frequency_hz"] = frequency_hz
        data["common_frequency_hz"] = frequency_hz
    if request.random_seed is not None:
        if request.random_seed < 0:
            raise ValueError("Random seed must be non-negative")
        experiment["seed"] = int(request.random_seed)
        training["seed"] = int(request.random_seed)
    mapped_columns = {
        "timestamp_column": request.timestamp_column,
        "cheap_column": request.cheap_column,
        "reference_column": request.reference_column,
        "run_column": request.run_column,
        "unit_column": request.sensor_unit_column,
        "condition_column": request.condition_column,
    }
    for config_key, selected_column in mapped_columns.items():
        if selected_column:
            data[config_key] = selected_column
    if request.held_out_sensor_unit is not None:
        if not request.sensor_unit_column or not request.run_column:
            raise ValueError("A held-out sensor unit requires mapped run and sensor-unit columns")
        splits["split_group_column"] = request.run_column
        splits["held_out_group_column"] = request.sensor_unit_column
        splits["held_out_group"] = str(request.held_out_sensor_unit)
        splits["split_strategy"] = "stratified_group"
    if request.development_fractions is not None:
        required = ("train", "validation", "calibration")
        if any(name not in request.development_fractions for name in required):
            raise ValueError("Development fractions require train, validation, and calibration values")
        values = {name: float(request.development_fractions[name]) for name in required}
        if any(value <= 0 for value in values.values()) or abs(sum(values.values()) - 1.0) > 1e-9:
            raise ValueError("Development fractions must be positive and sum to 1")
        for name, value in values.items():
            splits[f"{name}_fraction"] = value
        splits["test_fraction"] = 0.0
    override_dir = root / "configs" / "local_studio_overrides"
    override_dir.mkdir(parents=True, exist_ok=True)
    override = override_dir / f"temperature_{request.experiment_number}_studio.yaml"
    override.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return TemperaturePipelineRequest(
        experiment_number=request.experiment_number,
        real_data_relative_path=request.real_data_relative_path,
        config_relative_path=str(override.relative_to(root)),
        output_root=request.output_root,
    )


def launch_temperature_pipeline(
    project_root: str | Path,
    request: TemperaturePipelineRequest,
    log_path: str | Path,
) -> subprocess.Popen[bytes]:
    """Launch the local PowerShell pipeline and redirect all output to a local log."""

    if platform.system() != "Windows":
        raise RuntimeError("The established run_pipeline_real_data.ps1 workflow is currently Windows-only")
    root = Path(project_root).resolve()
    command = build_temperature_pipeline_command(root, write_temperature_override_config(root, request))
    output_log = Path(log_path)
    output_log.parent.mkdir(parents=True, exist_ok=True)
    handle = output_log.open("wb")
    try:
        process = subprocess.Popen(command, cwd=root, stdout=handle, stderr=subprocess.STDOUT)
    finally:
        handle.close()
    return process
