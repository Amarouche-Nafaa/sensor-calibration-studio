import json

import pandas as pd
import yaml

from temperature_calibration.deployment import DeployableScalarModel
from temperature_calibration.local_runner import run_and_save_local_job
from temperature_calibration.measurement import ColumnMapping, MeasurementSpec
from temperature_calibration.visualization import REPORT_FILENAMES, build_interactive_figures


def test_local_runner_writes_reproducibility_artifacts(tmp_path) -> None:
    rows = []
    for pair in ("p1", "p2", "p3", "p4"):
        for run in range(2):
            for sample in range(3):
                cheap = 40 + sample
                rows.append({
                    "timestamp": f"2026-01-{run + 1:02d}T00:0{sample}:00Z",
                    "cheap": cheap,
                    "reference": cheap + 1,
                    "run": f"{pair}_r{run}",
                    "pair": pair,
                    "temperature_c": 20,
                })
    frame = pd.DataFrame(rows)
    result, paths = run_and_save_local_job(
        frame,
        ColumnMapping("timestamp", "cheap", "reference", "run", pair_id="pair", context_columns=("temperature_c",)),
        MeasurementSpec("relative_humidity", "%RH", "%RH", physical_min=0, physical_max=100, holdout_strategy="pair", held_out_entity="p4"),
        tmp_path,
    )

    assert result.metrics["n_predictions"] == 6
    assert all(path.exists() for path in paths.values())
    report_paths = [paths[f"report_{name}"] for name in REPORT_FILENAMES]
    assert [path.name for path in report_paths] == list(REPORT_FILENAMES.values())
    assert all("plotly" in path.read_text(encoding="utf-8").lower() for path in report_paths)
    assert "calibrated_value" in paths["predictions"].read_text(encoding="utf-8")
    package = DeployableScalarModel.load(paths["model"])
    inference = package.apply(frame.drop(columns=["reference"]), input_column="cheap", input_unit="%RH")
    assert "calibrated_value" in inference
    assert "Compatibility signature" in paths["model_card"].read_text(encoding="utf-8")


def test_context_affine_package_requires_and_uses_context(tmp_path) -> None:
    rows = []
    for pair in ("p1", "p2", "p3", "p4"):
        for run in range(2):
            for sample in range(3):
                cheap = 30 + sample
                temperature = 10 + run
                rows.append({
                    "timestamp": f"2026-02-{run + 1:02d}T00:0{sample}:00Z",
                    "cheap": cheap,
                    "reference": cheap + 0.4 * temperature,
                    "run": f"{pair}_r{run}",
                    "pair": pair,
                    "temperature_c": temperature,
                })
    frame = pd.DataFrame(rows)
    mapping = ColumnMapping(
        "timestamp",
        "cheap",
        "reference",
        "run",
        pair_id="pair",
        context_columns=("temperature_c",),
    )
    spec = MeasurementSpec(
        "gas",
        "ppm",
        "ppm",
        holdout_strategy="pair",
        held_out_entity="p4",
        gas_species="co2",
        sensing_principle="ndir",
    )
    _, paths = run_and_save_local_job(frame, mapping, spec, tmp_path, baseline_name="context_affine")
    package = DeployableScalarModel.load(paths["model"])
    assert package.baseline_name == "context_affine"
    inferred = package.apply(frame.drop(columns=["reference"]), input_column="cheap", input_unit="ppm")
    assert inferred["calibrated_value"].notna().all()


def test_local_runner_persists_selected_execution_settings(tmp_path) -> None:
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-03-01", periods=8, freq="min", tz="UTC"),
            "cheap": [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0],
            "reference": [10.5, 11.5, 12.5, 13.5, 14.5, 15.5, 16.5, 17.5],
            "run": ["r1", "r1", "r2", "r2", "r3", "r3", "r4", "r4"],
            "pair": ["p1", "p1", "p2", "p2", "p3", "p3", "p4", "p4"],
        }
    )
    _, paths = run_and_save_local_job(
        frame,
        ColumnMapping("timestamp", "cheap", "reference", "run", pair_id="pair"),
        MeasurementSpec("temperature", "degC", "degC", holdout_strategy="pair", held_out_entity="p4"),
        tmp_path,
        execution_settings={"nominal_sampling_interval_seconds": 60, "random_seed": 17},
    )

    config = yaml.safe_load(paths["config"].read_text(encoding="utf-8"))
    assert config["execution_settings"] == {"nominal_sampling_interval_seconds": 60, "random_seed": 17}
    assert config["fractions"] == {"train": 0.7, "validation": 0.15, "calibration": 0.15, "test": 0.0}


def test_local_runner_persists_modality_configuration_and_development_allocation(tmp_path) -> None:
    rows = []
    for pair in ("p1", "p2", "p3", "p4"):
        for run in range(2):
            for sample in range(3):
                rows.append(
                    {
                        "timestamp": f"2026-04-{run + 1:02d}T00:0{sample}:00Z",
                        "cheap": 100.0 + sample,
                        "reference": 101.0 + sample,
                        "run": f"{pair}_r{run}",
                        "pair": pair,
                        "temperature_c": 20.0 + sample,
                    }
                )
    spec = MeasurementSpec(
        "pressure",
        "hPa",
        "hPa",
        physical_min=800.0,
        physical_max=1100.0,
        holdout_strategy="pair",
        held_out_entity="p4",
        pressure_type="absolute",
        pressure_dynamics="dynamic",
        nominal_sampling_interval_seconds=5.0,
        pressure_hysteresis_warning_threshold=0.25,
        recommended_context=("temperature",),
    )
    _, paths = run_and_save_local_job(
        pd.DataFrame(rows),
        ColumnMapping("timestamp", "cheap", "reference", "run", pair_id="pair", context_columns=("temperature_c",)),
        spec,
        tmp_path,
        baseline_name="context_affine",
        fractions={"train": 0.6, "validation": 0.2, "calibration": 0.2, "test": 0.0},
        seed=17,
        execution_settings={
            "exclusive_test_sensor_unit": "p4",
            "development_fraction_total": 1.0,
            "custom_reference_method": None,
        },
    )

    config = yaml.safe_load(paths["config"].read_text(encoding="utf-8"))
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert config["baseline"] == "context_affine"
    assert config["fractions"] == {"train": 0.6, "validation": 0.2, "calibration": 0.2, "test": 0.0}
    assert config["measurement"]["pressure_dynamics"] == "dynamic"
    assert config["measurement"]["pressure_hysteresis_warning_threshold"] == 0.25
    assert config["execution_settings"]["exclusive_test_sensor_unit"] == "p4"
    assert manifest["metadata"]["fraction_basis"] == "non_held_out_development_runs"


def test_interactive_figures_contain_four_separate_required_diagnostics() -> None:
    predictions = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=4, freq="min", tz="UTC"),
            "cheap": [20.0, 21.0, 22.0, 23.0],
            "reference": [20.5, 21.3, 22.4, 23.5],
            "calibrated_value": [20.4, 21.2, 22.3, 23.4],
            "residual": [-0.1, -0.1, -0.1, -0.1],
            "strict_ood": [False, False, True, False],
            "run": ["r1", "r1", "r2", "r2"],
            "pair": ["p1", "p1", "p2", "p2"],
        }
    )
    mapping = ColumnMapping("timestamp", "cheap", "reference", "run", pair_id="pair")
    spec = MeasurementSpec("temperature", "degC", "degC", holdout_strategy="run", held_out_entity="r2")
    figures = build_interactive_figures(predictions, mapping, spec)
    assert set(figures) == {"time_series", "residuals", "absolute_error", "support"}
    assert any(trace.name.startswith("Calibrated ·") for trace in figures["time_series"].data)
    assert figures["residuals"].data[0].name == "Residual"
    assert figures["absolute_error"].data[0].name == "Absolute error"
    assert figures["support"].data[0].name == "Calibrated support"
