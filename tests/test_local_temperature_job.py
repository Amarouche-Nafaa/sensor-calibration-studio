from pathlib import Path

import pytest
import yaml

from temperature_calibration.local_temperature_job import (
    TemperaturePipelineRequest,
    build_temperature_pipeline_command,
    stage_temperature_csv,
    studio_temperature_launch_log_path,
    write_temperature_override_config,
)


def test_temperature_pipeline_command_uses_safe_relative_paths(tmp_path: Path) -> None:
    (tmp_path / "real_data" / "sample").mkdir(parents=True)
    (tmp_path / "real_data" / "sample" / "input.csv").write_text("timestamp\n", encoding="utf-8")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "model.yaml").write_text("project: {}", encoding="utf-8")
    (tmp_path / "run_pipeline_real_data.ps1").write_text("param()", encoding="utf-8")
    request = TemperaturePipelineRequest("042", "sample\\input.csv", "configs\\model.yaml")

    command = build_temperature_pipeline_command(tmp_path, request)

    assert command[0] == "powershell.exe"
    assert "-ExperimentNumber" in command
    assert "042" in command


def test_temperature_pipeline_command_rejects_path_traversal(tmp_path: Path) -> None:
    (tmp_path / "run_pipeline_real_data.ps1").write_text("param()", encoding="utf-8")
    request = TemperaturePipelineRequest("042", "..\\outside.csv", "configs\\model.yaml")

    with pytest.raises(ValueError, match="safe project-relative"):
        build_temperature_pipeline_command(tmp_path, request)


def test_temperature_override_config_persists_supported_model_controls(tmp_path: Path) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    (config_dir / "model.yaml").write_text(
        "data:\n  lookback_seconds: 1200\nmodel:\n  ensemble_size: 3\ntraining:\n  epochs: 100\n  learning_rate: 0.0005\nmodel_mode:\n  mode: hy\n",
        encoding="utf-8",
    )
    request = TemperaturePipelineRequest(
        "043",
        "sample\\input.csv",
        "configs\\model.yaml",
        lookback_seconds=1800,
        model_mode="noph",
        epochs=25,
        ensemble_size=2,
        learning_rate=0.001,
    )

    derived = write_temperature_override_config(tmp_path, request)

    content = (tmp_path / derived.config_relative_path).read_text(encoding="utf-8")
    assert "lookback_seconds: 1800.0" in content
    assert "mode: noph" in content
    assert "epochs: 25" in content


def test_temperature_override_config_applies_studio_mapping_holdout_and_development_allocation(tmp_path: Path) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    (config_dir / "model.yaml").write_text("data: {}\nsplits: {}\n", encoding="utf-8")
    request = TemperaturePipelineRequest(
        "044",
        "studio_uploads\\044_input.csv",
        "configs\\model.yaml",
        nominal_sampling_interval_seconds=60,
        random_seed=17,
        timestamp_column="time",
        cheap_column="cheap_temp",
        reference_column="reference_temp",
        run_column="segment",
        sensor_unit_column="sensor_pair",
        condition_column="deployment",
        held_out_sensor_unit="pair_b",
        development_fractions={"train": 0.6, "validation": 0.2, "calibration": 0.2},
        output_root=str(tmp_path / "studio_outputs"),
    )

    derived = write_temperature_override_config(tmp_path, request)
    config = yaml.safe_load((tmp_path / derived.config_relative_path).read_text(encoding="utf-8"))

    assert config["data"]["timestamp_column"] == "time"
    assert config["data"]["common_frequency_hz"] == pytest.approx(1 / 60)
    assert config["splits"]["held_out_group"] == "pair_b"
    assert config["splits"]["test_fraction"] == 0.0
    assert config["splits"]["calibration_fraction"] == 0.2
    assert config["experiment"]["seed"] == 17
    assert derived.output_root == str(tmp_path / "studio_outputs")


def test_stage_temperature_csv_writes_to_local_real_data_workspace(tmp_path: Path) -> None:
    relative = stage_temperature_csv(tmp_path, "source data.csv", b"timestamp\n", "045")

    assert relative == "studio_uploads\\045_source_data.csv" or relative == "studio_uploads/045_source_data.csv"
    assert (tmp_path / "real_data" / relative).read_bytes() == b"timestamp\n"


def test_studio_temperature_launch_log_is_outside_pipeline_output_root(tmp_path: Path) -> None:
    request = TemperaturePipelineRequest(
        "run 046",
        "studio_uploads\\046_input.csv",
        "configs\\model.yaml",
        output_root=str(tmp_path / "predictions"),
    )

    log_path = studio_temperature_launch_log_path(tmp_path, request.experiment_number)

    assert log_path == tmp_path / ".studio_runtime" / "temperature_logs" / "ex_real_run_046_studio_launch.log"
    assert not log_path.is_relative_to(Path(request.output_root))
