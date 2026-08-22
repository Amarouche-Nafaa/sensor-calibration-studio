from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from temperature_calibration.schemas import ColumnSpec, SplitManifest


def make_group_split(
    frame: pd.DataFrame,
    columns: ColumnSpec,
    fractions: dict[str, float],
    seed: int = 42,
    group_by_column: str | None = None,
) -> SplitManifest:
    """Split complete groups into four disjoint partitions.

    ``group_by_column`` optionally raises the split level (e.g.
    ``condition_id``): whole super-groups are assigned to partitions, which
    guarantees that no two partitions share a value of that column. This is
    the correct setting for cross-sensor or cross-season generalization
    tests where every run of a sensor-period must stay on one side of the
    split.
    """
    required = ["train", "validation", "calibration", "test"]
    if any(key not in fractions for key in required):
        raise ValueError(f"fractions must contain {required}")
    if not np.isclose(sum(fractions.values()), 1.0):
        raise ValueError("split fractions must sum to 1")
    if group_by_column:
        missing = frame[~frame[group_by_column].astype(str).isin(["", "nan", "None"])]
        if missing.empty:
            raise ValueError(f"group_by_column '{group_by_column}' has no usable values")
    groups = (
        np.asarray(sorted(frame[group_by_column].astype(str).dropna().unique()))
        if group_by_column
        else np.asarray(sorted(frame[columns.run].astype(str).unique()))
    )
    if len(groups) < 4:
        raise ValueError(
            f"At least four complete {group_by_column or 'runs'} groups are required "
            "for four partitions"
        )
    rng = np.random.default_rng(seed)
    groups = rng.permutation(groups)
    counts = {name: max(1, round(fractions[name] * len(groups))) for name in required}
    while sum(counts.values()) > len(groups):
        largest = max(required, key=lambda key: counts[key] if counts[key] > 1 else 0)
        counts[largest] -= 1
    while sum(counts.values()) < len(groups):
        counts["train"] += 1
    cursor = 0
    partitions: dict[str, list[str]] = {}
    for name in required:
        partitions[name] = [str(x) for x in groups[cursor : cursor + counts[name]]]
        cursor += counts[name]
    if group_by_column:
        # Expand super-groups back to the run_ids that belong to them so the
        # rest of the pipeline keeps operating on run-level group labels.
        mapping = (
            frame.assign(
                _sg=frame[group_by_column].astype(str),
                _run=frame[columns.run].astype(str),
            )
            .groupby("_sg")["_run"]
            .agg(lambda s: sorted(set(s)))
            .to_dict()
        )
        partitions = {
            name: sorted({rid for sg in sgs for rid in mapping.get(sg, [])})
            for name, sgs in partitions.items()
        }
    return SplitManifest(
        train_groups=partitions["train"],
        validation_groups=partitions["validation"],
        calibration_groups=partitions["calibration"],
        test_groups=partitions["test"],
    )


def save_manifest(manifest: SplitManifest, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.as_dict(), indent=2), encoding="utf-8")


def load_manifest(path: str | Path) -> SplitManifest:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return SplitManifest(
        train_groups=list(data["train"]),
        validation_groups=list(data["validation"]),
        calibration_groups=list(data["calibration"]),
        test_groups=list(data["test"]),
    )
