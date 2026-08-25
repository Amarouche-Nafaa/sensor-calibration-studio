"""Build/refresh experiments_index.csv from saved experiment metrics.

Scans experiment_real_data/08_predictions/*_metrics.json and
experiments/09_predictions/*_metrics.json (mock tree) and writes one row per
experiment to the project-root experiments_index.csv.

Usage:
    python scripts/build_results_index.py            # rebuild full index
The pipelines call this with --append after each run for incremental updates;
a full rebuild is always safe and authoritative.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FIELDS = [
    "experiment_id",
    "tree",
    "finished_utc",
    "n_predictions",
    "mode",
    "mae_c",
    "rmse_c",
    "bias_c",
    "interval_coverage",
    "mae_improvement_percent",
    "number_of_runs",
    "status_valid",
    "status_degraded",
    "status_fault",
]

# Known ablation-mode keys, checked in order.
_MODE_KEYS = ("ablation_mode", "mode")


def _read_mode(metrics: dict, exp_id: str, tree: str) -> str:
    for key in _MODE_KEYS:
        if key in metrics:
            return str(metrics[key])
    # Fall back to the experiment's saved model configuration.
    base = ROOT / ("experiment_real_data" if tree == "real" else "experiments")
    model_cfg = base / "05_hybrid_models" / exp_id / "model_config.json"
    try:
        cfg = json.loads(model_cfg.read_text(encoding="utf-8-sig"))
        mode = cfg.get("ablation_mode")
        return str(mode) if mode else ""
    except (OSError, json.JSONDecodeError):
        return ""


def _row_from_metrics(path: Path, tree: str) -> dict | None:
    try:
        metrics = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None
    exp_id = path.name.replace("_metrics.json", "")
    statuses = metrics.get("status_counts", {}) or {}
    return {
        "experiment_id": exp_id,
        "tree": tree,
        "finished_utc": datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "n_predictions": metrics.get("n_predictions", ""),
        "mode": _read_mode(metrics, exp_id, tree),
        "mae_c": metrics.get("calibrated_mae_c", ""),
        "rmse_c": metrics.get("calibrated_rmse_c", ""),
        "bias_c": metrics.get("calibrated_bias_c", ""),
        "interval_coverage": metrics.get("interval_coverage", ""),
        "mae_improvement_percent": metrics.get("mae_improvement_percent_vs_cheap", ""),
        "number_of_runs": metrics.get("number_of_runs", ""),
        "status_valid": statuses.get("VALID", ""),
        "status_degraded": statuses.get("DEGRADED", ""),
        "status_fault": statuses.get("FAULT", ""),
    }


def collect_all() -> list[dict]:
    rows: list[dict] = []
    sources = [
        (ROOT / "experiment_real_data" / "08_predictions", "real"),
        (ROOT / "experiments" / "09_predictions", "mock"),
    ]
    for folder, tree in sources:
        if not folder.exists():
            continue
        for path in sorted(folder.glob("*_metrics.json")):
            row = _row_from_metrics(path, tree)
            if row:
                rows.append(row)
    return rows


def append_one(metrics_path: Path, tree: str, output: Path) -> None:
    row = _row_from_metrics(metrics_path, tree)
    if row is None:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    file_exists = output.exists()
    with output.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--append", type=str, default=None,
                        help="Append a single metrics JSON instead of full rebuild")
    parser.add_argument("--tree", default="real", choices=["real", "mock"])
    parser.add_argument("--output", type=str, default=None,
                        help="Destination CSV path; defaults to experiments_index.csv in the repository root")
    args = parser.parse_args()
    output = Path(args.output) if args.output else ROOT / "experiments_index.csv"

    if args.append:
        append_one(Path(args.append), args.tree, output)
        print(f"Appended {Path(args.append).name} to {output}")
        return

    rows = collect_all()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} experiments to {output}")


if __name__ == "__main__":
    main()
