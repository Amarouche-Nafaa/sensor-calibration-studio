"""Apply a saved local scalar model package to a CSV without reference labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from temperature_calibration.deployment import DeployableScalarModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply a deployable local scalar calibration package")
    parser.add_argument("--model", required=True, help="deployable_scalar_model.json")
    parser.add_argument("--input", required=True, help="New CSV containing the model input column")
    parser.add_argument("--input-column", required=True, help="Column in the new CSV containing raw sensor values")
    parser.add_argument("--input-unit", required=True, help="Unit of the raw sensor column; must equal the model package unit")
    parser.add_argument("--output", required=True, help="Output CSV path")
    args = parser.parse_args()

    input_path = Path(args.input)
    if input_path.suffix.lower() != ".csv":
        raise ValueError("Only CSV inference input is currently supported")
    model = DeployableScalarModel.load(args.model)
    frame = pd.read_csv(input_path)
    output = model.apply(frame, input_column=args.input_column, input_unit=args.input_unit)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    print(f"Applied {model.measurement['measurement_type']} model package to {len(output):,} rows: {output_path}")
