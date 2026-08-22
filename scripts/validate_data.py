from __future__ import annotations

import argparse
import json
from pathlib import Path

from temperature_calibration.config import load_config
from temperature_calibration.io.loaders import load_table, validate_raw_table
from temperature_calibration.schemas import ColumnSpec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default=None)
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
    sensor_frame = load_table(args.input, columns)
    report = validate_raw_table(sensor_frame)
    print(json.dumps(report, indent=2, default=str))
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
