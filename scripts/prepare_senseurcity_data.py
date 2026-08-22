from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = [
    "timestamp",
    "cheap_temperature_c",
    "reference_temperature_c",
    "run_id",
]
OUTPUT_COLUMNS = [
    "timestamp",
    "cheap_temperature_c",
    "reference_temperature_c",
    "run_id",
    "condition_id",
    "sensor_unit_id",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def infer_metadata(run_ids: pd.Series) -> tuple[str, str]:
    values = run_ids.astype(str).unique().tolist()
    if not values:
        raise ValueError("No run_id values were found")

    # SensEURCity run identifiers in this dataset follow:
    # <sensor_unit>_<condition>_segment_<number>, where the unit itself is
    # the first two underscore-separated tokens.
    parsed: list[tuple[str, str]] = []
    for value in values:
        match = re.match(r"^(?P<base>.+)_segment_\d+$", value)
        if match is None:
            parsed = []
            break
        base = match.group("base")
        if "_first_colocation" in base:
            unit, condition = base.split("_first_colocation", 1)
            parsed.append((unit, "first_colocation" + condition))
        else:
            parts = base.split("_")
            if len(parts) < 3:
                parsed = []
                break
            parsed.append(("_".join(parts[:2]), "_".join(parts[2:])))

    if parsed and len(set(parsed)) == 1:
        sensor_unit_id, condition_id = parsed[0]
        return condition_id, sensor_unit_id

    # Keep a deterministic fallback rather than inventing a different
    # identifier per row when a future source uses a different naming scheme.
    return "unknown_condition", "unknown_sensor_unit"


def prepare(input_path: Path, output_path: Path, manifest_path: Path) -> dict[str, object]:
    frame = pd.read_csv(input_path)
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    frame = frame[REQUIRED_COLUMNS].copy()
    frame["run_id"] = frame["run_id"].astype("string").str.strip()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
    for column in ("cheap_temperature_c", "reference_temperature_c"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")

    if frame[REQUIRED_COLUMNS].isna().any().any():
        missing_counts = frame[REQUIRED_COLUMNS].isna().sum().to_dict()
        raise ValueError(f"Missing values remain after parsing: {missing_counts}")

    duplicate_mask = frame.duplicated(subset=["run_id", "timestamp"], keep=False)
    if duplicate_mask.any():
        examples = frame.loc[duplicate_mask, ["run_id", "timestamp"]].head(5).to_dict("records")
        raise ValueError(f"Duplicate timestamps within run_id detected: {examples}")

    frame = frame.sort_values(["run_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    for run_id, group in frame.groupby("run_id", sort=False):
        if not group["timestamp"].is_monotonic_increasing:
            raise ValueError(f"Timestamps are not increasing for run_id={run_id}")

    condition_id, sensor_unit_id = infer_metadata(frame["run_id"])
    frame["condition_id"] = condition_id
    frame["sensor_unit_id"] = sensor_unit_id
    frame = frame[OUTPUT_COLUMNS]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False, date_format="%Y-%m-%dT%H:%M:%SZ", float_format="%.8f")

    run_summary = []
    for run_id, group in frame.groupby("run_id", sort=True):
        run_summary.append(
            {
                "run_id": str(run_id),
                "rows": int(len(group)),
                "start": str(group["timestamp"].iloc[0]),
                "end": str(group["timestamp"].iloc[-1]),
            }
        )

    manifest: dict[str, object] = {
        "source_file": str(input_path),
        "source_sha256": sha256(input_path),
        "output_file": str(output_path),
        "output_sha256": sha256(output_path),
        "rows": int(len(frame)),
        "runs": int(frame["run_id"].nunique()),
        "columns": OUTPUT_COLUMNS,
        "condition_id": condition_id,
        "sensor_unit_id": sensor_unit_id,
        "duplicate_run_timestamp_rows": 0,
        "missing_value_counts": {column: int(frame[column].isna().sum()) for column in OUTPUT_COLUMNS},
        "run_summary": run_summary,
        "processing": [
            "validated required columns",
            "parsed timestamps as UTC",
            "coerced temperature columns to numeric",
            "sorted rows by run_id and timestamp",
            "rejected duplicate timestamps within runs",
            "added deterministic condition_id and sensor_unit_id metadata",
        ],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a SensEURCity CSV for the temperature calibration pipeline")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    manifest = prepare(args.input, args.output, args.manifest)
    print(json.dumps({key: manifest[key] for key in ("rows", "runs", "columns", "condition_id", "sensor_unit_id")}, indent=2))


if __name__ == "__main__":
    main()
