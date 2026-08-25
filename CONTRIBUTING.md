# Contributing

Contributions should preserve reproducibility and prevent leakage between sensor pairs, runs, and evaluation partitions. Create a virtual environment, install the local interface and development dependencies, and run the complete suite before opening a pull request:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,ui]"
python -m pytest -q
python -m ruff check .
```

Do not commit raw datasets, staged studio uploads, model checkpoints, experiment folders, local output folders, virtual environments, private paths, generated HTML/PNG artifacts, or derived studio configurations. Use a compact fixture in `tests/` rather than a real deployment dataset. New modalities must include a `MeasurementSpec` validation test, a representative holdout test, documented unit/bounds semantics, and clearly labeled diagnostic-only monitoring rules.

The established temperature pipeline is a regression target. Do not alter its public YAML keys, `run_pipeline_real_data.ps1` entry point, or pair-holdout behavior without an explicit compatibility test.
