# Local Calibration Studio

Sensor Calibration Studio is local-first software. It processes CSV files, trains models, writes reports, and stores logs on the user’s computer. It does not require an account, a hosted service, or a cloud upload.

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,ui]"
python -m streamlit run .\app\calibration_studio.py
```

On macOS or Linux, create and activate `.venv` with the platform-appropriate commands, then run `python -m pip install -e ".[dev,ui]"` and `python -m streamlit run app/calibration_studio.py`.

## Common workflow

The application presents the following local workflow for every modality.

1. Choose a CSV from the user’s computer.
2. Map timestamp, low-cost value, reference value, run/segment ID, and complete sensor-unit ID.
3. Inspect row counts, run counts, missing paired values, duplicate warnings, and available sensor units.
4. Reserve one complete sensor unit as the exclusive test set. Every run from that unit is excluded from development.
5. Configure the modality-specific model and allocate the remaining units across train, validation, and calibration. These three allocations must total 100%.
6. Enter a local output folder owned by the user.
7. Run calibration and inspect the local artifacts.

The input CSV does not need a measurand column. The selected modality and field mappings define its interpretation. The streamlined interface does not request environmental or operating-context columns.

## Temperature

Temperature uses the full causal **TCN and thermal-observer** workflow. Its controls actively determine the derived local configuration:

| Control | Effect |
|---|---|
| Lookback window | Amount of past causal history supplied to the TCN for each prediction |
| Hybrid or no-physics mode | Chooses the thermal-observer-plus-TCN model or the TCN-only comparison |
| Epochs, ensemble size, learning rate | Training settings for the full neural model |
| Sampling interval and seed | Input/common sampling frequency and deterministic development split behavior |
| Selected test unit and allocations | Exclusive test pair plus train/validation/calibration allocation for all other units |

When the user starts a temperature run, the application stages the selected CSV under the local ignored `real_data/studio_uploads/` directory and writes a derived YAML under the ignored `configs/local_studio_overrides/` directory. The source configuration is not edited. The established PowerShell pipeline runs locally and writes its datasets, model files, monitor, metrics, predictions, configuration copy, and log under the output folder chosen by the user.

The final `08_predictions/` directory contains the CSV, PNG, metrics JSON, the retained combined explorer, and four independent offline Plotly reports: `ex_real_<experiment>_interactive_time_series.html`, `ex_real_<experiment>_interactive_residuals_over_time.html`, `ex_real_<experiment>_interactive_absolute_error_distribution.html`, and `ex_real_<experiment>_interactive_training_support.html`. It also contains `08_predictions/model/`, a portable full-temperature package with the trained `best.pt` checkpoint, model configuration, fitted feature-transformer and state-space artifacts, conformal interval and monitor configuration, copied experiment YAML, split manifest, checksummed bundle manifest, and model card. Open each HTML file directly in a browser; use the model bundle only with this repository’s compatible causal temperature preprocessing.

## Relative humidity, pressure, gas, and custom scalar signals

These modalities use the paired-scalar calibration workflow. They write calibrated predictions, metrics, a split manifest, a job configuration, input provenance, a model card, a deployable scalar model package, and four standalone offline HTML diagnostics:

```text
interactive_time_series.html
interactive_residuals_over_time.html
interactive_absolute_error_distribution.html
interactive_training_support.html
```

| Modality | Important settings |
|---|---|
| Relative humidity | `%RH` bounds, optional bounded transform, and saturation warning margin |
| Pressure | Unit, absolute/gauge/differential semantics, static/dynamic regime, and hysteresis threshold |
| Gas concentration | Named gas species, sensing principle, unit, and external cross-sensitivity validation plan |
| Custom scalar | Exact unit, physical plausibility range, and reference-method description |

The scalar workflow supports `identity` and `static_affine` baselines. It is a per-observation model and does not use a temporal lookback window.

## Direct command-line temperature run

The full temperature workflow can also be launched directly on Windows after placing a private CSV beneath `real_data/`:

```powershell
.\run_pipeline_real_data.ps1 `
  -ExperimentNumber "temperature_run_001" `
  -RealDataRelativePath "your_folder\your_temperature_data.csv" `
  -SourceConfigRelativePath "configs\default.yaml" `
  -OutputRoot "D:\calibration_outputs\temperature_run_001"
```

Always pass a user-owned `OutputRoot`. Reusing an experiment ID replaces only that experiment’s files inside the selected output folder.

## Data and artifact handling

Private input data, staged uploads, virtual environments, caches, derived configurations, logs, model checkpoints, and output folders are ignored by Git. Do not add field data or generated model artifacts to the repository. The project’s results browser can inspect scalar jobs under a local output root without rerunning them.
