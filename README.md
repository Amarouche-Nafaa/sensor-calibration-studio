# Sensor Calibration Studio

**Sensor Calibration Studio** is a local-first Python application for calibrating paired low-cost sensors against a trusted reference. It supports a full causal **TCN + thermal-observer** workflow for temperature, plus lightweight paired-scalar calibration for relative humidity, pressure, named gas species, and custom scalar signals.

All CSV files, model artifacts, reports, and logs remain on the user’s computer. The repository contains **no private sensor datasets, experiment outputs, trained checkpoints, or machine-specific paths**.

## What the software provides

| Workflow | Purpose | Main outputs |
|---|---|---|
| Temperature | Full local thermal observer and causal TCN calibration with an exclusive sensor-unit test holdout | Experiment configuration, datasets, trained model, monitor, predictions, metrics, five interactive HTML diagnostics, deployable model bundle, and logs |
| Relative humidity, pressure, gas, custom scalar | Local paired-scalar identity or affine calibration with modality-aware validation | Deployable scalar model package, predictions, metrics, split manifest, model card, and four interactive HTML diagnostics |

The studio always reserves every run of one selected `sensor_unit_id` for final testing. Train, validation, and calibration allocations apply only to the remaining units and must total 100%.

## Quick start

### Windows PowerShell

```powershell
git clone https://github.com/YOUR-ACCOUNT/sensor-calibration-studio.git
cd sensor-calibration-studio
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,ui]"
python -m streamlit run .\app\calibration_studio.py
```

### macOS or Linux

```bash
git clone https://github.com/YOUR-ACCOUNT/sensor-calibration-studio.git
cd sensor-calibration-studio
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,ui]"
python -m streamlit run app/calibration_studio.py
```

Open the local address shown by Streamlit, normally `http://localhost:8501`.

## Use the local studio

1. Select a sensor modality and choose a CSV from your own computer.
2. Map the required timestamp, low-cost value, reference value, run, and `sensor_unit_id` fields.
3. Review the data-quality checks and reserve one complete sensor unit for testing.
4. For temperature, configure the full TCN/thermal model, including lookback, mode, epochs, ensemble size, learning rate, sampling interval, and seed. For the other modalities, configure the relevant paired-scalar settings.
5. Allocate the remaining sensor units across train, validation, and calibration; the three values must total 100%.
6. Enter a **local output folder that you own**. The application never pre-fills an author-specific path.
7. Run the calibration and inspect the locally saved results.

The temperature workflow stages the selected CSV locally, creates a derived configuration with your mapped columns and split choices, and starts the retained full pipeline. Its base configuration is `configs/default.yaml`; your source file is not edited.

## CSV contract

The normal studio flow requires the following user-mapped columns. Names may differ; the mapping UI records the names selected for each run.

| Required field | Purpose |
|---|---|
| Timestamp | Parseable observation time; stored and processed as UTC |
| Low-cost measurement | Raw value produced by the sensor being calibrated |
| Reference measurement | Trusted paired reference used for calibration and evaluation |
| Run / segment ID | User-defined continuous sequence boundary; model windows never cross it |
| Sensor unit ID | Complete sensor pair identifier used to choose the exclusive test unit |

Optional fields are a deployment/condition label and sensor age in days. The streamlined studio does not request environmental or operating-context columns.

## Command-line temperature workflow

The full pipeline can also be run from PowerShell after placing a local CSV under `real_data/` and selecting a configuration:

```powershell
.\run_pipeline_real_data.ps1 `
  -ExperimentNumber "temperature_run_001" `
  -RealDataRelativePath "your_folder\your_temperature_data.csv" `
  -SourceConfigRelativePath "configs\default.yaml" `
  -OutputRoot "D:\calibration_outputs\temperature_run_001"
```

The supplied `OutputRoot` keeps all generated artifacts outside the repository. Reusing an experiment ID replaces only output files for that ID within the chosen output root.

The full-temperature workflow writes the following final artifacts under `08_predictions/`. The four named reports are independent, self-contained Plotly HTML files that can be opened locally without an internet connection. The established combined explorer remains available for compatibility.

```text
08_predictions/
  ex_real_<experiment>_predictions.csv
  ex_real_<experiment>_calibration.png
  ex_real_<experiment>_metrics.json
  ex_real_<experiment>_interactive_time_series.html
  ex_real_<experiment>_interactive_residuals_over_time.html
  ex_real_<experiment>_interactive_absolute_error_distribution.html
  ex_real_<experiment>_interactive_training_support.html
  ex_real_<experiment>_explorer.html
  model/
    best.pt
    model_config.json
    feature_transformer.joblib
    state_space.joblib
    conformal.json
    monitor.json
    temperature_bundle_manifest.json
    MODEL_CARD.md
```

The `model/` bundle also includes the exact training configuration and split manifest, and records SHA-256 checksums in its manifest. It must be used with the repository’s compatible causal temperature preprocessing and validated before deployment to a different sensor pair, site, or operating range.

## Validation and development

```powershell
python -m pytest -q
python -m ruff check .
```

The test suite uses generated fixtures and does not require private field data. See [CONTRIBUTING.md](CONTRIBUTING.md) for development expectations, [SECURITY.md](SECURITY.md) for vulnerability reporting, and [docs/LOCAL_APPLICATION.md](docs/LOCAL_APPLICATION.md) for detailed local application guidance.

## Repository hygiene

Input data, model checkpoints, local results, logs, virtual environments, caches, and derived studio configurations are excluded through `.gitignore`. Keep operational sensor data and generated calibration artifacts outside version control.

## License and citation

This project is distributed under the [MIT License](LICENSE). If you use the software in academic work, see [CITATION.cff](CITATION.cff).
