from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from temperature_calibration.measurement import (
    ColumnMapping,
    MeasurementSpec,
    ValidationReport,
    lifecycle_diagnostics,
    validate_measurement_frame,
)
from temperature_calibration.models.baselines import ScalarBaseline, make_scalar_baseline
from temperature_calibration.preprocessing.splits import make_group_split
from temperature_calibration.schemas import ColumnSpec, SplitManifest


@dataclass
class GenericCalibrationResult:
    normalized_frame: pd.DataFrame
    predictions: pd.DataFrame
    manifest: SplitManifest
    validation: ValidationReport
    metrics: dict[str, float | int | str]
    lifecycle: dict[str, float | int | bool | None]
    support: dict[str, float | int]
    modality_diagnostics: dict[str, float | int | bool | str | None]
    baseline: ScalarBaseline


def _transform(values: np.ndarray, spec: MeasurementSpec) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if spec.transform == "identity":
        return values
    if spec.transform == "log1p":
        if np.nanmin(values) < 0:
            raise ValueError("log1p transform requires non-negative values")
        return np.log1p(values)
    if spec.transform == "logit":
        assert spec.physical_min is not None and spec.physical_max is not None
        scaled = (values - spec.physical_min) / (spec.physical_max - spec.physical_min)
        clipped = np.clip(scaled, 1e-6, 1 - 1e-6)
        return np.log(clipped / (1 - clipped))
    raise ValueError(f"Unsupported transform {spec.transform!r}")


def _inverse_transform(values: np.ndarray, spec: MeasurementSpec) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if spec.transform == "identity":
        return values
    if spec.transform == "log1p":
        return np.expm1(values)
    if spec.transform == "logit":
        assert spec.physical_min is not None and spec.physical_max is not None
        sigmoid = 1 / (1 + np.exp(-values))
        return spec.physical_min + sigmoid * (spec.physical_max - spec.physical_min)
    raise ValueError(f"Unsupported transform {spec.transform!r}")


def _column_spec(mapping: ColumnMapping) -> ColumnSpec:
    return ColumnSpec(
        timestamp=mapping.timestamp,
        cheap=mapping.cheap_value,
        reference=mapping.reference_value,
        run=mapping.run_id,
        condition=mapping.condition_id or "condition_id",
        unit=mapping.pair_id or "sensor_unit_id",
    )


def _make_time_holdout(
    frame: pd.DataFrame,
    mapping: ColumnMapping,
    fractions: dict[str, float],
) -> SplitManifest:
    """Chronological run-level holdout for deployment-time generalization."""

    starts = (
        frame.groupby(mapping.run_id)[mapping.timestamp]
        .min()
        .sort_values()
        .index.astype(str)
        .tolist()
    )
    if len(starts) < 4:
        raise ValueError("At least four complete runs are required for a time holdout")
    raw = {name: fractions[name] * len(starts) for name in ("train", "validation", "calibration", "test")}
    counts = {name: max(1, int(np.floor(value))) for name, value in raw.items()}
    while sum(counts.values()) > len(starts):
        name = max((key for key in counts if counts[key] > 1), key=lambda key: counts[key] - raw[key])
        counts[name] -= 1
    while sum(counts.values()) < len(starts):
        name = max(counts, key=lambda key: raw[key] - counts[key])
        counts[name] += 1
    cursor = 0
    partitions: dict[str, list[str]] = {}
    for name in ("train", "validation", "calibration", "test"):
        partitions[name] = starts[cursor : cursor + counts[name]]
        cursor += counts[name]
    return SplitManifest(
        train_groups=partitions["train"],
        validation_groups=partitions["validation"],
        calibration_groups=partitions["calibration"],
        test_groups=partitions["test"],
        metadata={
            "strategy": "chronological_run",
            "assignment_column": mapping.run_id,
            "held_out_group_column": mapping.timestamp,
            "held_out_group": "latest_runs",
            "run_counts": {key: len(value) for key, value in partitions.items()},
            "target_fractions": fractions,
        },
    )


def build_manifest(
    frame: pd.DataFrame,
    mapping: ColumnMapping,
    spec: MeasurementSpec,
    fractions: dict[str, float],
    seed: int,
) -> SplitManifest:
    if spec.holdout_strategy == "time":
        return _make_time_holdout(frame, mapping, fractions)
    if spec.held_out_entity is None:
        raise ValueError(f"{spec.holdout_strategy} holdout requires held_out_entity")
    heldout_column = {
        "run": mapping.run_id,
        "pair": mapping.pair_id,
        "site": mapping.site_id,
    }[spec.holdout_strategy]
    if heldout_column is None:
        raise ValueError(f"{spec.holdout_strategy} holdout requires a mapped grouping column")
    return make_group_split(
        frame=frame,
        columns=_column_spec(mapping),
        fractions=fractions,
        seed=seed,
        group_by_column=mapping.run_id,
        split_strategy="stratified_group",
        held_out_group=spec.held_out_entity,
        held_out_group_column=heldout_column,
    )


def _modality_diagnostics(
    predictions: pd.DataFrame,
    mapping: ColumnMapping,
    spec: MeasurementSpec,
) -> dict[str, float | int | bool | str | None]:
    """Calculate sensor-type-specific diagnostics in addition to generic error metrics."""

    if spec.measurement_type == "relative_humidity":
        cheap = pd.to_numeric(predictions[mapping.cheap_value], errors="coerce")
        assert spec.physical_min is not None and spec.physical_max is not None
        saturation = (
            cheap <= spec.physical_min + spec.humidity_saturation_margin
        ) | (cheap >= spec.physical_max - spec.humidity_saturation_margin)
        return {
            "diagnostic_type": "humidity_saturation",
            "saturation_count": int(saturation.sum()),
            "saturation_fraction": float(saturation.mean()),
            "saturation_warning_margin": spec.humidity_saturation_margin,
        }
    if spec.measurement_type == "pressure":
        ordered = predictions.sort_values(mapping.timestamp).reset_index(drop=True)
        cheap = pd.to_numeric(ordered[mapping.cheap_value], errors="coerce").to_numpy(dtype=float)
        reference = pd.to_numeric(ordered[mapping.reference_value], errors="coerce").to_numpy(dtype=float)
        calibrated = pd.to_numeric(ordered["calibrated_value"], errors="coerce").to_numpy(dtype=float)
        direction = np.diff(cheap, prepend=np.nan)
        residual = calibrated - reference
        rising = residual[direction > 0]
        falling = residual[direction < 0]
        rising_bias = float(np.nanmean(rising)) if rising.size else None
        falling_bias = float(np.nanmean(falling)) if falling.size else None
        hysteresis_gap = (
            abs(rising_bias - falling_bias)
            if rising_bias is not None and falling_bias is not None
            else None
        )
        transition_valid = np.isfinite(np.diff(calibrated)) & np.isfinite(np.diff(reference))
        dynamic_transition_mae = (
            float(np.mean(np.abs(np.diff(calibrated)[transition_valid] - np.diff(reference)[transition_valid])))
            if spec.pressure_dynamics == "dynamic" and transition_valid.any()
            else None
        )
        return {
            "diagnostic_type": "pressure_hysteresis",
            "pressure_type": spec.pressure_type,
            "pressure_dynamics": spec.pressure_dynamics,
            "rising_bias": rising_bias,
            "falling_bias": falling_bias,
            "hysteresis_gap": hysteresis_gap,
            "dynamic_transition_mae": dynamic_transition_mae,
            "hysteresis_warning_threshold": spec.pressure_hysteresis_warning_threshold,
            "hysteresis_warning": bool(
                hysteresis_gap is not None
                and hysteresis_gap > spec.pressure_hysteresis_warning_threshold
            ),
        }
    if spec.measurement_type == "gas":
        missing_context = (
            int(predictions[list(mapping.context_columns)].isna().any(axis=1).sum())
            if mapping.context_columns
            else len(predictions)
        )
        context_coverage = 1.0 - (missing_context / len(predictions)) if len(predictions) else 0.0
        return {
            "diagnostic_type": "gas_context_coverage",
            "gas_species": spec.gas_species,
            "sensing_principle": spec.sensing_principle,
            "rows_missing_context": missing_context,
            "context_coverage": context_coverage,
            "minimum_context_coverage": spec.gas_min_context_coverage,
            "cross_sensitivity_warning": bool(context_coverage < spec.gas_min_context_coverage),
        }
    return {"diagnostic_type": "temperature", "physical_baseline_available": True}


def run_scalar_calibration(
    frame: pd.DataFrame,
    mapping: ColumnMapping,
    spec: MeasurementSpec,
    *,
    baseline_name: str = "static_affine",
    fractions: dict[str, float] | None = None,
    seed: int = 42,
) -> GenericCalibrationResult:
    """Run the shared lightweight scalar path for non-temperature modalities.

    The existing temperature neural/thermal pipeline remains unchanged. This
    generic path is deliberately deterministic and stores all split and
    validation metadata needed to reproduce a job before modality-specific
    temporal residual models are enabled.
    """

    fractions = fractions or (
        {"train": 0.7, "validation": 0.15, "calibration": 0.15, "test": 0.0}
        if spec.held_out_entity is not None
        else {"train": 0.7, "validation": 0.1, "calibration": 0.1, "test": 0.1}
    )
    normalized, validation = validate_measurement_frame(frame, mapping, spec)
    manifest = build_manifest(normalized, mapping, spec, fractions, seed)
    train_mask = normalized[mapping.run_id].astype(str).isin(manifest.train_groups)
    test_mask = normalized[mapping.run_id].astype(str).isin(manifest.test_groups)
    if not train_mask.any() or not test_mask.any():
        raise ValueError("The selected split contains no training or test observations")

    cheap = normalized[mapping.cheap_value].to_numpy(dtype=float)
    reference = normalized[mapping.reference_value].to_numpy(dtype=float)
    context = (
        normalized.loc[:, list(mapping.context_columns)].to_numpy(dtype=float)
        if mapping.context_columns
        else None
    )
    if baseline_name == "context_affine" and context is None:
        raise ValueError("context_affine requires at least one mapped context column")
    baseline = make_scalar_baseline(baseline_name)
    baseline.fit(
        _transform(cheap[train_mask], spec),
        _transform(reference[train_mask], spec),
        context[train_mask] if context is not None else None,
    )
    predicted = _inverse_transform(
        baseline.predict(_transform(cheap, spec), context),
        spec,
    )

    test_reference = reference[test_mask]
    test_prediction = predicted[test_mask]
    finite = np.isfinite(test_reference) & np.isfinite(test_prediction)
    if not finite.any():
        raise ValueError("No finite reference/prediction pairs were available for evaluation")
    residual = test_prediction[finite] - test_reference[finite]
    absolute_error = np.abs(residual)
    train_cheap = cheap[train_mask]
    strict_ood = (cheap[test_mask] < np.nanmin(train_cheap)) | (cheap[test_mask] > np.nanmax(train_cheap))

    predictions = normalized.loc[test_mask].copy()
    predictions["calibrated_value"] = test_prediction
    predictions["residual"] = test_prediction - test_reference
    predictions["strict_ood"] = strict_ood
    predictions["measurement_type"] = spec.measurement_type
    predictions["value_unit"] = spec.reference_unit
    lifecycle = lifecycle_diagnostics(predictions, mapping)
    modality_diagnostics = _modality_diagnostics(predictions, mapping, spec)
    metrics: dict[str, float | int | str] = {
        "measurement_type": spec.measurement_type,
        "value_unit": spec.reference_unit,
        "baseline": baseline_name,
        "n_predictions": int(finite.sum()),
        "mae": float(np.mean(absolute_error)),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "bias": float(np.mean(residual)),
    }
    support = {
        "strict_ood_count": int(strict_ood.sum()),
        "strict_ood_fraction": float(strict_ood.mean()),
        "train_cheap_min": float(np.nanmin(train_cheap)),
        "train_cheap_max": float(np.nanmax(train_cheap)),
    }
    return GenericCalibrationResult(
        normalized_frame=normalized,
        predictions=predictions,
        manifest=manifest,
        validation=validation,
        metrics=metrics,
        lifecycle=lifecycle,
        support=support,
        modality_diagnostics=modality_diagnostics,
        baseline=baseline,
    )
