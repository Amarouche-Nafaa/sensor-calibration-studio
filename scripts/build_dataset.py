from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from temperature_calibration.config import load_config
from temperature_calibration.io.loaders import load_table
from temperature_calibration.models.state_space import MultiPoleThermalModel
from temperature_calibration.preprocessing.features import (
    FeatureTransformer,
    add_features,
    make_windows,
)
from temperature_calibration.preprocessing.splits import make_group_split, save_manifest
from temperature_calibration.preprocessing.synchronization import resample_common_grid
from temperature_calibration.schemas import ColumnSpec, WindowedDataset


def _save_windowed(path: Path, data: WindowedDataset) -> None:
    np.savez_compressed(
        path,
        x=data.x,
        y=data.y,
        timestamps=data.timestamps.astype("datetime64[ns]").astype("int64"),
        groups=data.groups,
        feature_names=np.asarray(data.feature_names, dtype=object),
        **({"raw_cheap": data.raw_cheap} if data.raw_cheap is not None else {}),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    data_cfg = config.get("data", {})
    columns = ColumnSpec(
        timestamp=data_cfg.get("timestamp_column", "timestamp"),
        cheap=data_cfg.get("cheap_column", "cheap_temperature_c"),
        reference=data_cfg.get("reference_column", "reference_temperature_c"),
        run=data_cfg.get("run_column", "run_id"),
        condition=data_cfg.get("condition_column", "condition_id"),
        unit=data_cfg.get("unit_column", "sensor_unit_id"),
    )
    source = load_table(args.input, columns)
    frequency = float(data_cfg.get("common_frequency_hz") or data_cfg.get("input_frequency_hz") or 1.0)
    frame = resample_common_grid(source, frequency, float(data_cfg.get("max_interpolation_gap_seconds", 2.0)))
    extra = [str(x) for x in data_cfg.get("extra_numeric_columns", [])]
    frame, feature_names = add_features(
        frame,
        columns,
        frequency,
        derivative_window=int(data_cfg.get("derivative_window", 7)),
        derivative_polyorder=int(data_cfg.get("derivative_polyorder", 2)),
        extra_numeric=extra,
    )
    fractions = config.get("splits", {})
    # Split development groups at run level by default. A separate holdout
    # column can reserve every run from one physical pair for test only.
    group_by_column = str(fractions.get("split_group_column", "") or "").strip() or None
    held_out_group_column = str(fractions.get("held_out_group_column", "") or "").strip() or None
    split_strategy = str(fractions.get("split_strategy", "stratified_group") or "stratified_group")
    held_out_group = str(fractions.get("held_out_group", "") or "").strip() or None
    split_seed = int(config.get("project", {}).get("seed", config.get("experiment", {}).get("seed", 42)))
    manifest = make_group_split(
        frame,
        columns,
        {name: float(fractions[f"{name}_fraction"]) for name in ["train", "validation", "calibration", "test"]},
        seed=split_seed,
        group_by_column=group_by_column,
        split_strategy=split_strategy,
        held_out_group=held_out_group,
        held_out_group_column=held_out_group_column,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output_dir = output.parent / (output.stem + "_files")
    output_dir.mkdir(parents=True, exist_ok=True)
    save_manifest(manifest, output_dir / "split_manifest.json")

    transformer = FeatureTransformer(
        derivative_window=int(data_cfg.get("derivative_window", 7)),
        derivative_polyorder=int(data_cfg.get("derivative_polyorder", 2)),
    ).fit(frame[frame[columns.run].astype(str).isin(manifest.train_groups)], feature_names)
    scaled = frame.copy()
    scaled[feature_names] = transformer.transform(frame)
    joblib.dump(transformer, output_dir / "feature_transformer.joblib")

    # Fit the physical baseline only on training groups, then add its prediction causally to every run.
    train_frame = frame[frame[columns.run].astype(str).isin(manifest.train_groups)]
    state_cfg = config.get("state_space", {})
    state = MultiPoleThermalModel(
        order=int(state_cfg.get("order", 2)),
        dt=1.0 / frequency,
        process_noise=float(state_cfg.get("process_noise", 0.01)),
        measurement_noise=float(state_cfg.get("measurement_noise", 0.05)),
    ).fit(train_frame[columns.cheap].to_numpy(), train_frame[columns.reference].to_numpy())
    frame["physical_baseline_c"] = np.nan
    for _, group in frame.groupby(columns.run, sort=False):
        indices = group.index
        cheap_values = group[columns.cheap].interpolate(limit_direction="both").to_numpy()
        frame.loc[indices, "physical_baseline_c"] = state.predict(cheap_values)
    # The baseline is a model input, so standardize it using training-only statistics.
    physical_mean = float(frame.loc[frame[columns.run].astype(str).isin(manifest.train_groups), "physical_baseline_c"].mean())
    physical_std = float(frame.loc[frame[columns.run].astype(str).isin(manifest.train_groups), "physical_baseline_c"].std() or 1.0)
    scaled["physical_baseline_c"] = (frame["physical_baseline_c"] - physical_mean) / max(physical_std, 1e-8)
    feature_names_with_baseline = feature_names + ["physical_baseline_c"]

    split_groups = {
        "train": set(manifest.train_groups),
        "validation": set(manifest.validation_groups),
        "calibration": set(manifest.calibration_groups),
        "test": set(manifest.test_groups),
    }
    lookback_samples = max(1, round(float(data_cfg.get("lookback_seconds", 60.0)) * frequency))
    for name, groups in split_groups.items():
        data_split = make_windows(scaled, feature_names_with_baseline, columns, lookback_samples, groups, raw_frame=frame)
        _save_windowed(output_dir / f"{name}.npz", data_split)
    state.save(output_dir / "state_space.joblib")
    metadata = {
        "frequency_hz": frequency,
        "lookback_samples": lookback_samples,
        "feature_names": feature_names_with_baseline,
        "physical_baseline_mean": physical_mean,
        "physical_baseline_std": physical_std,
        "columns": columns.__dict__,
        "split_strategy": split_strategy,
        "split_seed": split_seed,
        "split_group_column": group_by_column or columns.run,
        "held_out_group_column": held_out_group_column,
        "held_out_group": held_out_group,
        "split_manifest": manifest.metadata,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    print(f"Wrote dataset partitions and metadata to {output_dir}")


if __name__ == "__main__":
    main()

