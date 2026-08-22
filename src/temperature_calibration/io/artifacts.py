from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from temperature_calibration.schemas import WindowedDataset


def load_windowed(path: str | Path) -> WindowedDataset:
    with np.load(path, allow_pickle=True) as data:
        timestamps = data["timestamps"].astype("datetime64[ns]")
        feature_names = [str(x) for x in data["feature_names"].tolist()]
        return WindowedDataset(
            x=data["x"].astype(np.float32),
            y=data["y"].astype(np.float32),
            timestamps=timestamps,
            groups=data["groups"].astype(str),
            feature_names=feature_names,
            raw_cheap=data["raw_cheap"].astype(np.float32) if "raw_cheap" in data.files else None,
        )


def load_metadata(dataset_dir: str | Path) -> dict:
    return json.loads((Path(dataset_dir) / "metadata.json").read_text(encoding="utf-8"))
