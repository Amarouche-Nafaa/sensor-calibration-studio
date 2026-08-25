from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

MeasurementType = Literal["temperature", "relative_humidity", "pressure", "gas", "custom_scalar"]
TransformName = Literal["identity", "log1p", "logit"]
HoldoutStrategy = Literal["run", "pair", "site", "time"]
PressureType = Literal["absolute", "gauge", "differential"]
PressureDynamics = Literal["static", "dynamic"]

KNOWN_GASES = frozenset({"co2", "co", "no2", "o3", "so2", "voc", "formaldehyde", "methane"})
KNOWN_SENSING_PRINCIPLES = frozenset({"ndir", "electrochemical", "metal_oxide", "photoionization", "other"})


@dataclass(frozen=True)
class ColumnMapping:
    """Maps a user CSV into the calibration core without requiring a measurand column."""

    timestamp: str
    cheap_value: str
    reference_value: str
    run_id: str
    pair_id: str | None = None
    site_id: str | None = None
    condition_id: str | None = None
    context_columns: tuple[str, ...] = ()
    sensor_age_days: str | None = None
    time_since_calibration_days: str | None = None
    maintenance_event: str | None = None

    def required_columns(self, holdout_strategy: HoldoutStrategy) -> set[str]:
        columns = {self.timestamp, self.cheap_value, self.reference_value, self.run_id}
        if holdout_strategy == "pair":
            if not self.pair_id:
                raise ValueError("A pair_id column is required for pair-level holdout")
            columns.add(self.pair_id)
        if holdout_strategy == "site":
            if not self.site_id:
                raise ValueError("A site_id column is required for site-level holdout")
            columns.add(self.site_id)
        return columns


@dataclass(frozen=True)
class MeasurementSpec:
    """User-supplied semantics for one scalar calibration job.

    The selected measurement type supplies meaning and validation policy; it is
    deliberately not expected to appear as a row or column in the uploaded CSV.
    """

    measurement_type: MeasurementType
    value_unit: str
    reference_unit: str
    physical_min: float | None = None
    physical_max: float | None = None
    transform: TransformName = "identity"
    holdout_strategy: HoldoutStrategy = "run"
    held_out_entity: str | None = None
    gas_species: str | None = None
    sensing_principle: str | None = None
    pressure_type: PressureType | None = None
    pressure_dynamics: PressureDynamics = "static"
    required_context: tuple[str, ...] = ()
    recommended_context: tuple[str, ...] = ()
    nominal_sampling_interval_seconds: float | None = None
    lookback_seconds: float | None = None
    humidity_saturation_margin: float = 0.0
    pressure_hysteresis_warning_threshold: float = 0.5
    gas_min_context_coverage: float = 1.0

    def __post_init__(self) -> None:
        if not self.value_unit.strip() or not self.reference_unit.strip():
            raise ValueError("Both value_unit and reference_unit are required")
        if (
            self.physical_min is not None
            and self.physical_max is not None
            and self.physical_min >= self.physical_max
        ):
            raise ValueError("physical_min must be lower than physical_max")
        if self.transform == "logit" and (self.physical_min is None or self.physical_max is None):
            raise ValueError("logit transformation requires physical_min and physical_max")
        if self.measurement_type == "relative_humidity":
            if self.physical_min is None or self.physical_max is None:
                raise ValueError("Relative humidity requires explicit physical bounds")
            if self.physical_min > 0 or self.physical_max < 100:
                raise ValueError("Relative humidity bounds must cover the 0–100 %RH range")
        if self.measurement_type == "pressure" and self.pressure_type is None:
            raise ValueError("Pressure calibration requires pressure_type")
        if self.nominal_sampling_interval_seconds is not None and self.nominal_sampling_interval_seconds <= 0:
            raise ValueError("nominal_sampling_interval_seconds must be positive")
        if self.lookback_seconds is not None and self.lookback_seconds <= 0:
            raise ValueError("lookback_seconds must be positive")
        if self.humidity_saturation_margin < 0:
            raise ValueError("humidity_saturation_margin must be non-negative")
        if self.pressure_hysteresis_warning_threshold <= 0:
            raise ValueError("pressure_hysteresis_warning_threshold must be positive")
        if not 0 <= self.gas_min_context_coverage <= 1:
            raise ValueError("gas_min_context_coverage must be between 0 and 1")
        if self.measurement_type == "gas":
            if self.gas_species not in KNOWN_GASES:
                raise ValueError(f"gas_species must be one of {sorted(KNOWN_GASES)}")
            if self.sensing_principle not in KNOWN_SENSING_PRINCIPLES:
                raise ValueError(
                    f"sensing_principle must be one of {sorted(KNOWN_SENSING_PRINCIPLES)}"
                )

    @property
    def display_name(self) -> str:
        if self.measurement_type == "relative_humidity":
            return "Relative humidity"
        if self.measurement_type == "gas":
            return f"Gas concentration ({self.gas_species.upper() if self.gas_species else 'unknown'})"
        if self.measurement_type == "custom_scalar":
            return "Custom scalar measurement"
        return self.measurement_type.capitalize()

    def recommended_context_names(self) -> tuple[str, ...]:
        if self.measurement_type == "relative_humidity":
            return tuple(dict.fromkeys((*self.recommended_context, "temperature")))
        if self.measurement_type == "pressure":
            return tuple(dict.fromkeys((*self.recommended_context, "temperature")))
        if self.measurement_type == "gas":
            base = ("temperature", "relative_humidity", "pressure")
            return tuple(dict.fromkeys((*self.recommended_context, *base)))
        return self.recommended_context


@dataclass(frozen=True)
class ValidationReport:
    rows: int
    runs: int
    warnings: tuple[str, ...] = ()
    range_violations: int = 0
    saturation_count: int = 0
    missing_context: tuple[str, ...] = ()


def validate_measurement_frame(
    frame: pd.DataFrame,
    mapping: ColumnMapping,
    spec: MeasurementSpec,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate a user-mapped table and return a normalized, time-sorted copy."""

    missing = sorted(mapping.required_columns(spec.holdout_strategy) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required mapped columns: {missing}")

    out = frame.copy()
    out[mapping.timestamp] = pd.to_datetime(out[mapping.timestamp], utc=True, errors="coerce")
    invalid_timestamps = int(out[mapping.timestamp].isna().sum())
    if invalid_timestamps:
        raise ValueError(f"Found {invalid_timestamps} invalid timestamps")

    for column in (mapping.cheap_value, mapping.reference_value):
        out[column] = pd.to_numeric(out[column], errors="coerce")
        if out[column].notna().sum() == 0:
            raise ValueError(f"Mapped column {column!r} contains no numeric values")
    out[mapping.run_id] = out[mapping.run_id].astype(str)
    for optional in (mapping.pair_id, mapping.site_id, mapping.condition_id):
        if optional and optional in out.columns:
            out[optional] = out[optional].astype(str)

    warnings: list[str] = []
    expected_context = (*spec.required_context, *spec.recommended_context_names())

    def context_matches(semantic_name: str) -> bool:
        normalized = semantic_name.lower().replace("_", "")
        aliases = {
            "temperature": ("temperature", "temp"),
            "relativehumidity": ("relativehumidity", "humidity", "rh"),
        }.get(normalized, (normalized,))
        return any(
            any(alias in column.lower().replace("_", "") for alias in aliases)
            for column in mapping.context_columns
        )

    missing_context = tuple(name for name in expected_context if not context_matches(name))
    missing_required = tuple(name for name in spec.required_context if not context_matches(name))
    if missing_required:
        raise ValueError(f"Missing required context mappings for {spec.display_name}: {list(missing_required)}")
    if missing_context:
        warnings.append(f"Recommended context not mapped: {', '.join(missing_context)}")
    for column in mapping.context_columns:
        if column not in out.columns:
            raise ValueError(f"Mapped context column {column!r} is absent from the CSV")
        out[column] = pd.to_numeric(out[column], errors="coerce")

    values = pd.concat([out[mapping.cheap_value], out[mapping.reference_value]], ignore_index=True)
    range_violations = 0
    if spec.physical_min is not None:
        range_violations += int((values < spec.physical_min).sum())
    if spec.physical_max is not None:
        range_violations += int((values > spec.physical_max).sum())
    if range_violations:
        warnings.append(f"Found {range_violations} values outside configured physical bounds")

    saturation_count = 0
    if spec.measurement_type == "relative_humidity":
        lower = spec.physical_min + spec.humidity_saturation_margin
        upper = spec.physical_max - spec.humidity_saturation_margin
        saturation_count = int(((out[mapping.cheap_value] <= lower) | (out[mapping.cheap_value] >= upper)).sum())
        if saturation_count:
            warnings.append(f"Found {saturation_count} cheap-sensor readings at humidity saturation bounds")

    return (
        out.sort_values(mapping.timestamp).reset_index(drop=True),
        ValidationReport(
            rows=len(out),
            runs=int(out[mapping.run_id].nunique()),
            warnings=tuple(warnings),
            range_violations=range_violations,
            saturation_count=saturation_count,
            missing_context=missing_context,
        ),
    )


def lifecycle_diagnostics(
    frame: pd.DataFrame,
    mapping: ColumnMapping,
) -> dict[str, float | int | bool | None]:
    """Return optional lifecycle and residual-drift diagnostics when metadata is available."""

    residual = pd.to_numeric(frame[mapping.cheap_value], errors="coerce") - pd.to_numeric(
        frame[mapping.reference_value], errors="coerce"
    )
    result: dict[str, float | int | bool | None] = {
        "has_sensor_age": mapping.sensor_age_days in frame.columns if mapping.sensor_age_days else False,
        "has_time_since_calibration": (
            mapping.time_since_calibration_days in frame.columns
            if mapping.time_since_calibration_days
            else False
        ),
        "maintenance_events": 0,
        "residual_drift_per_day": None,
        "calibration_validity_warning": False,
    }
    if mapping.maintenance_event and mapping.maintenance_event in frame.columns:
        result["maintenance_events"] = int(frame[mapping.maintenance_event].fillna(False).astype(bool).sum())

    age_column = mapping.sensor_age_days or mapping.time_since_calibration_days
    if age_column and age_column in frame.columns:
        age = pd.to_numeric(frame[age_column], errors="coerce")
        valid = age.notna() & residual.notna()
        if valid.sum() >= 3 and age[valid].nunique() > 1:
            slope = float(np.polyfit(age[valid], residual[valid], deg=1)[0])
            result["residual_drift_per_day"] = slope
            result["calibration_validity_warning"] = bool(abs(slope) > 0.01)
    return result
