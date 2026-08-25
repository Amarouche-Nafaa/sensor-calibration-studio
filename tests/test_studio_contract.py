import pytest

from temperature_calibration.studio_contract import build_studio_mapping


def test_streamlined_mapping_requires_sensor_unit_for_pair_holdout() -> None:
    with pytest.raises(ValueError, match="sensor unit ID"):
        build_studio_mapping(
            timestamp="timestamp",
            cheap_value="cheap_temperature_c",
            reference_value="reference_temperature_c",
            run_id="run_id",
            sensor_unit_id=None,
        )


def test_streamlined_mapping_uses_sensor_unit_as_pair_holdout_key() -> None:
    mapping = build_studio_mapping(
        timestamp="timestamp",
        cheap_value="cheap_temperature_c",
        reference_value="reference_temperature_c",
        run_id="run_id",
        sensor_unit_id="sensor_unit_id",
        condition_id="condition_id",
        sensor_age_days="age_days",
        context_columns=("ambient_temperature_c",),
    )

    assert mapping.pair_id == "sensor_unit_id"
    assert mapping.site_id is None
    assert mapping.time_since_calibration_days is None
    assert mapping.maintenance_event is None
