from __future__ import annotations

import argparse
from pathlib import Path

from temperature_calibration.characterization.response import characterize
from temperature_calibration.config import load_config
from temperature_calibration.io.loaders import load_table
from temperature_calibration.preprocessing.synchronization import resample_common_grid
from temperature_calibration.schemas import ColumnSpec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    data = config.get("data", {})
    columns = ColumnSpec(
        timestamp=data.get("timestamp_column", "timestamp"),
        cheap=data.get("cheap_column", "cheap_temperature_c"),
        reference=data.get("reference_column", "reference_temperature_c"),
        run=data.get("run_column", "run_id"),
        condition=data.get("condition_column", "condition_id"),
        unit=data.get("unit_column", "sensor_unit_id"),
    )
    source = load_table(args.input, columns)
    frequency = float(data.get("common_frequency_hz") or data.get("input_frequency_hz") or 1.0)
    frame = resample_common_grid(source, frequency, float(data.get("max_interpolation_gap_seconds", 2.0)))
    result = characterize(
        frame,
        columns,
        frequency,
        min_step_amplitude_c=float(config.get("characterization", {}).get("min_step_amplitude_c", 1.0)),
        plateau_min_seconds=float(config.get("characterization", {}).get("plateau_min_seconds", 30.0)),
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    result.summary.to_csv(output / "summary.csv", index=False)
    result.steps.to_csv(output / "steps.csv", index=False)
    result.plateaus.to_csv(output / "plateaus.csv", index=False)
    print(f"Wrote characterization reports to {output}")


if __name__ == "__main__":
    main()
