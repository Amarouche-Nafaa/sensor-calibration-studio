"""Pure contract helpers shared by the local Streamlit mapping form and tests."""

from __future__ import annotations

from collections.abc import Sequence

from temperature_calibration.measurement import ColumnMapping


def build_studio_mapping(
    *,
    timestamp: str | None,
    cheap_value: str | None,
    reference_value: str | None,
    run_id: str | None,
    sensor_unit_id: str | None,
    condition_id: str | None = None,
    sensor_age_days: str | None = None,
    context_columns: Sequence[str] = (),
) -> ColumnMapping:
    """Build the streamlined local-form mapping with a required pair-holdout key."""

    required = {
        "timestamp": timestamp,
        "low-cost sensor measurement": cheap_value,
        "reference instrument measurement": reference_value,
        "run / continuous segment": run_id,
        "sensor unit ID": sensor_unit_id,
    }
    missing = [label for label, value in required.items() if not value]
    if missing:
        raise ValueError(f"Map required CSV fields before calibration: {', '.join(missing)}")
    return ColumnMapping(
        timestamp=str(timestamp),
        cheap_value=str(cheap_value),
        reference_value=str(reference_value),
        run_id=str(run_id),
        pair_id=str(sensor_unit_id),
        condition_id=condition_id,
        context_columns=tuple(context_columns),
        sensor_age_days=sensor_age_days,
    )
