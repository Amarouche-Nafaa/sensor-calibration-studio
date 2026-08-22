from __future__ import annotations

from pathlib import Path

import pandas as pd

from temperature_calibration.schemas import ColumnSpec, SensorFrame


def load_csv(path: str | Path, columns: ColumnSpec | None = None) -> SensorFrame:
    columns = columns or ColumnSpec()
    frame = pd.read_csv(path)
    return validate_frame(SensorFrame(frame=frame, columns=columns))


def load_table(path: str | Path, columns: ColumnSpec | None = None) -> SensorFrame:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return load_csv(path, columns)
    if path.suffix.lower() in {".parquet", ".pq"}:
        columns = columns or ColumnSpec()
        return validate_frame(SensorFrame(pd.read_parquet(path), columns))
    raise ValueError(f"Unsupported input format: {path.suffix}")


def validate_frame(sensor_frame: SensorFrame) -> SensorFrame:
    out = sensor_frame.copy()
    c = out.columns
    out.require([c.timestamp, c.cheap, c.reference, c.run])
    out.frame[c.timestamp] = pd.to_datetime(out.frame[c.timestamp], utc=True, errors="coerce")
    if out.frame[c.timestamp].isna().any():
        bad = int(out.frame[c.timestamp].isna().sum())
        raise ValueError(f"Found {bad} invalid timestamps")
    for name in (c.cheap, c.reference):
        out.frame[name] = pd.to_numeric(out.frame[name], errors="coerce")
        if out.frame[name].isna().all():
            raise ValueError(f"Column {name!r} contains no numeric values")
    out.frame[c.run] = out.frame[c.run].astype(str)
    if c.condition in out.frame:
        out.frame[c.condition] = out.frame[c.condition].astype(str)
    if c.unit in out.frame:
        out.frame[c.unit] = out.frame[c.unit].astype(str)
    return out.sort()


def validate_raw_table(sensor_frame: SensorFrame, max_duplicate_fraction: float = 0.01) -> dict[str, float | int | bool]:
    frame = sensor_frame.frame
    c = sensor_frame.columns
    duplicate_fraction = float(frame[c.timestamp].duplicated().mean())
    monotonic = bool(frame[c.timestamp].is_monotonic_increasing)
    report: dict[str, float | int | bool] = {
        "rows": len(frame),
        "runs": int(frame[c.run].nunique()),
        "duplicate_fraction": duplicate_fraction,
        "monotonic_timestamps": monotonic,
        "missing_cheap": int(frame[c.cheap].isna().sum()),
        "missing_reference": int(frame[c.reference].isna().sum()),
        "valid": bool(monotonic and duplicate_fraction <= max_duplicate_fraction),
    }
    return report
