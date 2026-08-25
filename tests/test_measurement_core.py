import numpy as np
import pandas as pd
import pytest

from temperature_calibration.measurement import (
    ColumnMapping,
    MeasurementSpec,
    lifecycle_diagnostics,
    validate_measurement_frame,
)
from temperature_calibration.models.baselines import StaticAffineBaseline, make_scalar_baseline


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ts": pd.date_range("2026-01-01", periods=4, freq="h"),
            "cheap": [40.0, 50.0, 100.0, 45.0],
            "reference": [41.0, 49.0, 99.0, 46.0],
            "run": ["r1", "r1", "r2", "r2"],
            "pair": ["p1", "p1", "p2", "p2"],
            "site": ["a", "a", "b", "b"],
            "temperature_c": [20.0, 21.0, 20.0, 19.0],
            "age_days": [0, 1, 2, 3],
            "maintenance": [False, False, True, False],
        }
    )


def test_humidity_validation_requires_bounds_and_warns_when_temperature_is_not_mapped() -> None:
    spec = MeasurementSpec(
        measurement_type="relative_humidity",
        value_unit="%RH",
        reference_unit="%RH",
        physical_min=0,
        physical_max=100,
        holdout_strategy="pair",
    )
    mapping = ColumnMapping("ts", "cheap", "reference", "run", pair_id="pair")
    normalized, report = validate_measurement_frame(_frame(), mapping, spec)

    assert len(normalized) == 4
    assert report.saturation_count == 1
    assert "temperature" in report.missing_context


def test_pressure_requires_a_pressure_type() -> None:
    with pytest.raises(ValueError, match="pressure_type"):
        MeasurementSpec(
            measurement_type="pressure",
            value_unit="hPa",
            reference_unit="hPa",
        )


def test_modality_specific_configuration_ranges_are_validated() -> None:
    with pytest.raises(ValueError, match="humidity_saturation_margin"):
        MeasurementSpec(
            measurement_type="relative_humidity",
            value_unit="%RH",
            reference_unit="%RH",
            physical_min=0,
            physical_max=100,
            humidity_saturation_margin=-0.1,
        )
    with pytest.raises(ValueError, match="gas_min_context_coverage"):
        MeasurementSpec(
            measurement_type="gas",
            value_unit="ppm",
            reference_unit="ppm",
            gas_species="co2",
            sensing_principle="ndir",
            gas_min_context_coverage=1.1,
        )
    spec = MeasurementSpec(
        measurement_type="pressure",
        value_unit="hPa",
        reference_unit="hPa",
        pressure_type="absolute",
        nominal_sampling_interval_seconds=60,
        pressure_hysteresis_warning_threshold=0.25,
    )
    assert spec.nominal_sampling_interval_seconds == 60


def test_gas_requires_named_species_and_sensing_principle() -> None:
    spec = MeasurementSpec(
        measurement_type="gas",
        value_unit="ppm",
        reference_unit="ppm",
        gas_species="co2",
        sensing_principle="ndir",
        physical_min=0,
    )
    assert spec.display_name == "Gas concentration (CO2)"
    with pytest.raises(ValueError, match="gas_species"):
        MeasurementSpec(
            measurement_type="gas",
            value_unit="ppm",
            reference_unit="ppm",
            gas_species="unknown",
            sensing_principle="ndir",
        )


def test_pair_holdout_requires_explicit_pair_mapping() -> None:
    spec = MeasurementSpec("temperature", "degC", "degC", holdout_strategy="pair")
    mapping = ColumnMapping("ts", "cheap", "reference", "run")
    with pytest.raises(ValueError, match="pair_id"):
        validate_measurement_frame(_frame(), mapping, spec)


def test_lifecycle_diagnostics_and_static_affine_baseline() -> None:
    mapping = ColumnMapping(
        "ts",
        "cheap",
        "reference",
        "run",
        sensor_age_days="age_days",
        maintenance_event="maintenance",
    )
    diagnostics = lifecycle_diagnostics(_frame(), mapping)
    assert diagnostics["has_sensor_age"] is True
    assert diagnostics["maintenance_events"] == 1

    baseline = make_scalar_baseline("static_affine")
    assert isinstance(baseline, StaticAffineBaseline)
    cheap = np.array([1.0, 2.0, 3.0])
    reference = np.array([3.0, 5.0, 7.0])
    assert np.allclose(baseline.fit(cheap, reference).predict(cheap), reference)
