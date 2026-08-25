from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

TargetMode = Literal["reference_equivalent", "latent_temperature"]


@dataclass(frozen=True)
class ColumnSpec:
    timestamp: str = "timestamp"
    cheap: str = "cheap_temperature_c"
    reference: str = "reference_temperature_c"
    run: str = "run_id"
    condition: str = "condition_id"
    unit: str = "sensor_unit_id"


@dataclass
class SensorFrame:
    """A validated, time-indexed paired-sensor table."""

    frame: pd.DataFrame
    columns: ColumnSpec = field(default_factory=ColumnSpec)

    def copy(self) -> SensorFrame:
        return SensorFrame(self.frame.copy(), self.columns)

    def sort(self) -> SensorFrame:
        out = self.copy()
        out.frame = out.frame.sort_values(self.columns.timestamp).reset_index(drop=True)
        return out

    @property
    def timestamps(self) -> pd.Series:
        return self.frame[self.columns.timestamp]

    def require(self, names: list[str]) -> None:
        missing = [name for name in names if name not in self.frame.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")


@dataclass
class WindowedDataset:
    x: np.ndarray
    y: np.ndarray
    timestamps: np.ndarray
    groups: np.ndarray
    feature_names: list[str]
    raw_cheap: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.x.shape[0])


@dataclass
class PredictionResult:
    mean: np.ndarray
    scale: np.ndarray
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None
    status: np.ndarray | None = None
    scores: dict[str, np.ndarray] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CharacterizationResult:
    summary: pd.DataFrame
    steps: pd.DataFrame
    plateaus: pd.DataFrame
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SplitManifest:
    train_groups: list[str]
    validation_groups: list[str]
    calibration_groups: list[str]
    test_groups: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "train": self.train_groups,
            "validation": self.validation_groups,
            "calibration": self.calibration_groups,
            "test": self.test_groups,
        }
        if self.metadata:
            result["metadata"] = self.metadata
        return result
