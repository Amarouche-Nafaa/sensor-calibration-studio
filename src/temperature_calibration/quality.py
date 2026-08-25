"""Preflight data-quality profiling for local calibration jobs."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from temperature_calibration.measurement import ColumnMapping


@dataclass(frozen=True)
class DataQualityProfile:
    rows: int
    duplicate_rows: int
    duplicate_time_within_run: int
    cheap_missing: int
    reference_missing: int
    runs: int
    stuck_cheap_transitions: int
    time_start: str | None
    time_end: str | None
    warnings: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def profile_calibration_data(frame: pd.DataFrame, mapping: ColumnMapping) -> DataQualityProfile:
    required = [mapping.timestamp, mapping.cheap_value, mapping.reference_value, mapping.run_id]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Cannot profile missing mapped columns: {missing}")
    timestamps = pd.to_datetime(frame[mapping.timestamp], utc=True, errors="coerce")
    cheap = pd.to_numeric(frame[mapping.cheap_value], errors="coerce")
    reference = pd.to_numeric(frame[mapping.reference_value], errors="coerce")
    run = frame[mapping.run_id].astype("string")
    duplicate_rows = int(frame.duplicated().sum())
    duplicate_time_within_run = int(pd.DataFrame({"run": run, "timestamp": timestamps}).duplicated().sum())
    ordered = pd.DataFrame({"run": run, "timestamp": timestamps, "cheap": cheap}).sort_values(["run", "timestamp"])
    same_as_previous = ordered.groupby("run", dropna=False)["cheap"].diff().eq(0)
    stuck_transitions = int(same_as_previous.sum())
    warnings: list[str] = []
    if duplicate_rows:
        warnings.append(f"{duplicate_rows} exact duplicate rows detected")
    if duplicate_time_within_run:
        warnings.append(f"{duplicate_time_within_run} duplicate timestamps within runs detected")
    if int(cheap.isna().sum()) or int(reference.isna().sum()):
        warnings.append("Missing numeric values are present in cheap or reference measurements")
    if stuck_transitions > max(10, int(len(frame) * 0.05)):
        warnings.append("Many consecutive identical cheap-sensor values detected; inspect for sensor sticking or quantization")
    return DataQualityProfile(
        rows=len(frame),
        duplicate_rows=duplicate_rows,
        duplicate_time_within_run=duplicate_time_within_run,
        cheap_missing=int(cheap.isna().sum()),
        reference_missing=int(reference.isna().sum()),
        runs=int(run.nunique()),
        stuck_cheap_transitions=stuck_transitions,
        time_start=timestamps.min().isoformat() if timestamps.notna().any() else None,
        time_end=timestamps.max().isoformat() if timestamps.notna().any() else None,
        warnings=tuple(warnings),
    )
