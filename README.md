# Temperature Sensor Calibration

This repository implements a leakage-resistant, dynamic calibration pipeline for a low-cost temperature sensor paired with a trusted reference. It contains classical baselines, state-space dynamics, a causal TCN residual model, uncertainty estimation, fault detection, hyperparameter search, evaluation, and automated tests.

## VS Code setup

Open the repository folder in VS Code. Create a virtual environment from the integrated terminal:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

On Windows PowerShell, use `.venv\\Scripts\\Activate.ps1` instead of the `source` command. Select the `.venv` interpreter in **Python: Select Interpreter**.

Run the complete test suite before adding real data:

```bash
pytest
```

The expected input is a CSV with at least these columns:

```text
timestamp,cheap_temperature_c,reference_temperature_c,run_id
2026-01-01T00:00:00.000Z,20.11,20.00,run_001
```

Optional columns include `condition_id`, `sensor_unit_id`, device quality flags, supply voltage, humidity, airflow, and other variables available at deployment. Place raw files under `data/raw/`; do not edit them in place.

## Execution order

1. `python scripts/validate_data.py --input data/raw/paired_sensor.csv --config configs/default.yaml`
2. `python scripts/characterize.py --input data/raw/paired_sensor.csv --config configs/default.yaml --output artifacts/characterization`
3. `python scripts/build_dataset.py --input data/raw/paired_sensor.csv --config configs/default.yaml --output data/processed/dataset.npz`
4. `python scripts/train_baselines.py --input data/processed/dataset.npz --config configs/default.yaml --output artifacts/baselines`
5. `python scripts/train_hybrid.py --input data/processed/dataset.npz --config configs/default.yaml --output artifacts/hybrid`
6. `python scripts/calibrate_monitor.py --input data/processed/dataset.npz --model artifacts/hybrid/best.pt --config configs/default.yaml --output artifacts/monitor`
7. `python scripts/evaluate.py --input data/processed/dataset.npz --model artifacts/hybrid/best.pt --config configs/default.yaml --output artifacts/evaluation`

The first implementation is intentionally explicit. Run each stage and inspect its artifacts before moving to the next stage. Do not tune on the final test runs.

## Repository structure

```text
data/raw/                 immutable sensor exports
data/interim/             synchronized/intermediate tables
data/processed/           model-ready datasets
configs/                  YAML configuration
src/temperature_calibration/
  io/                      loading and validation
  preprocessing/           synchronization, features, windows, splits
  characterization/        response time, plateaus, hysteresis
  models/                  baselines, state-space, causal TCN, hybrid
  training/                losses, loops, search, serialization
  monitoring/              uncertainty, conformal intervals, faults
  evaluation/              metrics and reports
scripts/                   command-line entry points
tests/                    unit and integration tests
artifacts/                models, metrics, plots, manifests
```

## Scientific safeguards

The pipeline uses complete-run splits rather than random windows, fits preprocessing only on training groups, keeps the model causal, preserves raw data, and reports uncertainty separately from point error. A reference sensor is treated as a measurement with uncertainty, not perfect ground truth. The final model should be selected by blocked validation across unseen thermal episodes and conditions.
