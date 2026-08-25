"""Run the modality-aware scalar calibration path from a YAML configuration.

This command leaves the established temperature neural/thermal pipeline intact.
Use it for relative humidity, pressure, and named gas species, or for an
identity/static-affine temperature baseline that needs the common job schema.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from temperature_calibration.config import load_config
from temperature_calibration.local_runner import run_and_save_local_job
from temperature_calibration.measurement import ColumnMapping, MeasurementSpec


def _tuple(values: list[str] | None) -> tuple[str, ...]:
    return tuple(values or [])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a modality-aware scalar calibration job")
    parser.add_argument("--config", required=True, help="YAML measurement/job configuration")
    parser.add_argument("--input", required=True, help="Input CSV or Parquet table")
    parser.add_argument("--output", required=True, help="Output directory for reproducibility artifacts")
    args = parser.parse_args()

    config = load_config(args.config)
    measurement = config["measurement"]
    columns = config["columns"]
    split = config.get("splits", {})
    mapping = ColumnMapping(
        timestamp=columns["timestamp"],
        cheap_value=columns["cheap_value"],
        reference_value=columns["reference_value"],
        run_id=columns["run_id"],
        pair_id=columns.get("pair_id"),
        site_id=columns.get("site_id"),
        condition_id=columns.get("condition_id"),
        context_columns=_tuple(columns.get("context_columns")),
        sensor_age_days=columns.get("sensor_age_days"),
        time_since_calibration_days=columns.get("time_since_calibration_days"),
        maintenance_event=columns.get("maintenance_event"),
    )
    spec = MeasurementSpec(
        measurement_type=measurement["type"],
        value_unit=measurement["value_unit"],
        reference_unit=measurement.get("reference_unit", measurement["value_unit"]),
        physical_min=measurement.get("physical_min"),
        physical_max=measurement.get("physical_max"),
        transform=measurement.get("transform", "identity"),
        holdout_strategy=split.get("holdout_strategy", "run"),
        held_out_entity=split.get("held_out_entity"),
        gas_species=measurement.get("gas_species"),
        sensing_principle=measurement.get("sensing_principle"),
        pressure_type=measurement.get("pressure_type"),
        pressure_dynamics=measurement.get("pressure_dynamics", "static"),
        required_context=_tuple(measurement.get("required_context")),
        recommended_context=_tuple(measurement.get("recommended_context")),
    )
    input_path = Path(args.input)
    if input_path.suffix.lower() == ".csv":
        frame = pd.read_csv(input_path)
    elif input_path.suffix.lower() in {".parquet", ".pq"}:
        frame = pd.read_parquet(input_path)
    else:
        raise ValueError(f"Unsupported input format: {input_path.suffix}")
    _result, paths = run_and_save_local_job(
        frame,
        mapping,
        spec,
        args.output,
        baseline_name=config.get("model", {}).get("baseline", "static_affine"),
        fractions=split.get("fractions"),
        seed=int(split.get("seed", 42)),
        source_name=input_path.name,
    )
    print(f"Completed {spec.display_name} calibration; artifacts saved to {Path(args.output)}")
    print("Artifacts:")
    for name, path in paths.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
