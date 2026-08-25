import subprocess
import sys
from pathlib import Path

import pandas as pd

from scripts.export_temperature_diagnostics import REPORT_FILENAMES, write_temperature_reports


def test_full_temperature_diagnostics_write_four_standalone_html_files(tmp_path: Path) -> None:
    predictions = pd.DataFrame(
        {
            "timestamp": ["2026-01-01T00:00:00Z", "2026-01-01T00:01:00Z"],
            "group": ["run_a", "run_a"],
            "cheap_temperature_c": [20.1, 20.4],
            "reference_temperature_c": [20.0, 20.3],
            "corrected_temperature_c": [20.0, 20.2],
            "lower_95_c": [19.8, 20.0],
            "upper_95_c": [20.2, 20.4],
            "status": ["VALID", "VALID"],
            "strict_ood_flag": [False, True],
        }
    )
    source = tmp_path / "predictions.csv"
    predictions.to_csv(source, index=False)

    reports = write_temperature_reports(source, tmp_path / "08_predictions")

    assert set(reports) == set(REPORT_FILENAMES)
    for report in reports.values():
        assert report.exists()
        assert "<html" in report.read_text(encoding="utf-8").lower()


def test_full_temperature_pipeline_writes_diagnostics_and_model_bundle_under_predictions() -> None:
    script = Path("run_pipeline_real_data.ps1").read_text(encoding="utf-8")

    assert "export_temperature_diagnostics.py" in script
    assert "${ExperimentId}_interactive_time_series.html" in script
    assert "${ExperimentId}_interactive_residuals_over_time.html" in script
    assert "${ExperimentId}_interactive_absolute_error_distribution.html" in script
    assert "${ExperimentId}_interactive_training_support.html" in script
    assert "${ExperimentId}_explorer.html" in script
    assert "export_interactive_plot.py" in script
    assert 'Join-Path $PredictionsDir "model"' in script
    assert "export_temperature_model_bundle.py" in script


def test_temperature_model_bundle_contains_inference_dependencies(tmp_path: Path) -> None:
    model_dir = tmp_path / "hybrid"
    dataset_dir = tmp_path / "dataset_files"
    monitor_dir = tmp_path / "monitor"
    for directory in (model_dir, dataset_dir, monitor_dir):
        directory.mkdir()

    (model_dir / "best.pt").write_bytes(b"checkpoint")
    (model_dir / "model_config.json").write_text("{}", encoding="utf-8")
    (dataset_dir / "feature_transformer.joblib").write_bytes(b"transformer")
    (dataset_dir / "state_space.joblib").write_bytes(b"state-space")
    (dataset_dir / "split_manifest.json").write_text("{}", encoding="utf-8")
    (monitor_dir / "conformal.json").write_text("{}", encoding="utf-8")
    (monitor_dir / "monitor.json").write_text("{}", encoding="utf-8")
    configuration = tmp_path / "config.yaml"
    configuration.write_text("model: hybrid\n", encoding="utf-8")
    output = tmp_path / "08_predictions" / "model"

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/export_temperature_model_bundle.py",
            "--model-dir", str(model_dir),
            "--dataset-dir", str(dataset_dir),
            "--monitor-dir", str(monitor_dir),
            "--config", str(configuration),
            "--split-manifest", str(dataset_dir / "split_manifest.json"),
            "--output", str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Wrote portable temperature deployment bundle" in completed.stdout
    assert {
        "best.pt",
        "model_config.json",
        "feature_transformer.joblib",
        "state_space.joblib",
        "conformal.json",
        "monitor.json",
        "config.yaml",
        "split_manifest.json",
        "temperature_bundle_manifest.json",
        "MODEL_CARD.md",
    }.issubset({path.name for path in output.iterdir()})
