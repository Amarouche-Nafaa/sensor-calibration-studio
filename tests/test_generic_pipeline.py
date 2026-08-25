import pandas as pd

from temperature_calibration.generic_pipeline import run_scalar_calibration
from temperature_calibration.measurement import ColumnMapping, MeasurementSpec


def test_generic_pressure_pipeline_uses_pair_holdout_and_emits_unit_aware_metrics() -> None:
    rows = []
    for pair, offset in (("p1", 0.0), ("p2", 1.0), ("p3", -1.0), ("p4", 0.5)):
        for run_number in range(2):
            run = f"{pair}_r{run_number}"
            for sample in range(4):
                cheap = 1000 + sample + offset
                rows.append(
                    {
                        "timestamp": pd.Timestamp("2026-01-01", tz="UTC")
                        + pd.Timedelta(hours=len(rows)),
                        "cheap": cheap,
                        "reference": 1.1 * cheap + 2,
                        "run": run,
                        "pair": pair,
                        "temperature": 20 + sample,
                    }
                )
    frame = pd.DataFrame(rows)
    mapping = ColumnMapping(
        "timestamp", "cheap", "reference", "run", pair_id="pair", context_columns=("temperature",)
    )
    spec = MeasurementSpec(
        measurement_type="pressure",
        value_unit="hPa",
        reference_unit="hPa",
        pressure_type="absolute",
        physical_min=800,
        physical_max=1200,
        holdout_strategy="pair",
        held_out_entity="p4",
    )

    result = run_scalar_calibration(frame, mapping, spec)

    assert set(result.predictions["pair"]) == {"p4"}
    assert result.metrics["measurement_type"] == "pressure"
    assert result.metrics["value_unit"] == "hPa"
    assert result.manifest.metadata["held_out_group"] == "p4"
    assert result.support["strict_ood_count"] == 0
    assert result.modality_diagnostics["diagnostic_type"] == "pressure_hysteresis"
    assert result.modality_diagnostics["pressure_type"] == "absolute"
