"""Portable local model packages for scalar calibration inference."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from temperature_calibration.measurement import ColumnMapping, MeasurementSpec
from temperature_calibration.models.baselines import (
    ContextAffineBaseline,
    IdentityBaseline,
    ScalarBaseline,
    StaticAffineBaseline,
)

PACKAGE_VERSION = "1.0"


@dataclass(frozen=True)
class DeployableScalarModel:
    """Serializable local model package for identity and static-affine baselines.

    The package intentionally states its expected unit and input column. It does
    not silently convert values or claim compatibility with a differently named
    measurement. Reference values are never required for inference.
    """

    package_version: str
    created_at_utc: str
    measurement: dict[str, Any]
    baseline_name: str
    baseline_parameters: dict[str, float | list[float]]
    required_input_column: str
    expected_input_unit: str
    calibrated_output_unit: str
    context_columns: tuple[str, ...]
    training_support: dict[str, float]
    compatibility_signature: str
    model_note: str

    @classmethod
    def from_training(
        cls,
        spec: MeasurementSpec,
        mapping: ColumnMapping,
        baseline_name: str,
        baseline: ScalarBaseline,
        support: dict[str, float | int],
    ) -> DeployableScalarModel:
        if isinstance(baseline, IdentityBaseline):
            parameters = {"intercept": 0.0, "slope": 1.0}
        elif isinstance(baseline, StaticAffineBaseline):
            if not baseline.fitted:
                raise ValueError("Cannot package an unfitted static-affine baseline")
            parameters = {"intercept": baseline.intercept, "slope": baseline.slope}
        elif isinstance(baseline, ContextAffineBaseline):
            if not baseline.fitted:
                raise ValueError("Cannot package an unfitted contextual affine baseline")
            parameters = {
                "intercept": baseline.intercept,
                "slope": baseline.cheap_slope,
                "context_coefficients": list(baseline.context_coefficients),
            }
        else:
            raise TypeError(
                "Only identity, static_affine, and context_affine baselines can be exported by the local generic runner"
            )
        return cls(
            package_version=PACKAGE_VERSION,
            created_at_utc=datetime.now(UTC).isoformat(),
            measurement=asdict(spec),
            baseline_name=baseline_name,
            baseline_parameters=parameters,
            required_input_column=mapping.cheap_value,
            expected_input_unit=spec.value_unit,
            calibrated_output_unit=spec.reference_unit,
            context_columns=mapping.context_columns,
            training_support={
                "cheap_min": float(support["train_cheap_min"]),
                "cheap_max": float(support["train_cheap_max"]),
            },
            compatibility_signature=(
                f"{spec.measurement_type}|{spec.value_unit}|{spec.reference_unit}|"
                f"{mapping.cheap_value}|{','.join(mapping.context_columns)}"
            ),
            model_note="Local scalar baseline package. Validate on a representative held-out deployment before operational use.",
        )

    def save(self, path: str | Path) -> Path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return output

    @classmethod
    def load(cls, path: str | Path) -> DeployableScalarModel:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("package_version") != PACKAGE_VERSION:
            raise ValueError(
                f"Unsupported package version {payload.get('package_version')!r}; expected {PACKAGE_VERSION!r}"
            )
        payload["context_columns"] = tuple(payload.get("context_columns", ()))
        return cls(**payload)

    def _transform(self, values: np.ndarray) -> np.ndarray:
        transform = self.measurement["transform"]
        values = np.asarray(values, dtype=float)
        if transform == "identity":
            return values
        if transform == "log1p":
            if np.nanmin(values) < 0:
                raise ValueError("This model uses log1p and cannot accept negative input values")
            return np.log1p(values)
        if transform == "logit":
            lower = float(self.measurement["physical_min"])
            upper = float(self.measurement["physical_max"])
            scaled = np.clip((values - lower) / (upper - lower), 1e-6, 1 - 1e-6)
            return np.log(scaled / (1 - scaled))
        raise ValueError(f"Unsupported model transform {transform!r}")

    def _inverse_transform(self, values: np.ndarray) -> np.ndarray:
        transform = self.measurement["transform"]
        values = np.asarray(values, dtype=float)
        if transform == "identity":
            output = values
        elif transform == "log1p":
            output = np.expm1(values)
        elif transform == "logit":
            lower = float(self.measurement["physical_min"])
            upper = float(self.measurement["physical_max"])
            output = lower + (1 / (1 + np.exp(-values))) * (upper - lower)
        else:
            raise ValueError(f"Unsupported model transform {transform!r}")
        lower = self.measurement.get("physical_min")
        upper = self.measurement.get("physical_max")
        if lower is not None:
            output = np.maximum(output, float(lower))
        if upper is not None:
            output = np.minimum(output, float(upper))
        return output

    def apply(self, frame: pd.DataFrame, *, input_column: str, input_unit: str) -> pd.DataFrame:
        if input_unit != self.expected_input_unit:
            raise ValueError(
                f"Input unit {input_unit!r} does not match the package unit {self.expected_input_unit!r}. "
                "Convert explicitly before inference; this software will not silently change units."
            )
        if input_column not in frame.columns:
            raise ValueError(f"Input column {input_column!r} is absent from the inference CSV")
        missing_context = [column for column in self.context_columns if column not in frame.columns]
        if missing_context:
            raise ValueError(f"Inference CSV is missing context columns expected by this package: {missing_context}")
        values = pd.to_numeric(frame[input_column], errors="coerce").to_numpy(dtype=float)
        finite = np.isfinite(values)
        transformed = np.full(values.shape, np.nan, dtype=float)
        transformed[finite] = self._transform(values[finite])
        intercept = float(self.baseline_parameters["intercept"])
        slope = float(self.baseline_parameters["slope"])
        prediction_space = intercept + slope * transformed
        if self.baseline_name == "context_affine":
            context = frame.loc[:, list(self.context_columns)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            coefficients = np.asarray(self.baseline_parameters["context_coefficients"], dtype=float)
            if context.shape[1] != len(coefficients):
                raise ValueError("Inference context-column count does not match this model package")
            prediction_space = prediction_space + context @ coefficients
            prediction_space[~np.isfinite(context).all(axis=1)] = np.nan
        prediction = self._inverse_transform(prediction_space)
        output = frame.copy()
        output["calibrated_value"] = prediction
        output["calibrated_value_unit"] = self.calibrated_output_unit
        output["strict_ood"] = (values < self.training_support["cheap_min"]) | (
            values > self.training_support["cheap_max"]
        )
        output["model_package_version"] = self.package_version
        output["model_measurement_type"] = self.measurement["measurement_type"]
        return output
