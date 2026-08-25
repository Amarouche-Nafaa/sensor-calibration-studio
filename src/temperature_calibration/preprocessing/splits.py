from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from temperature_calibration.schemas import ColumnSpec, SplitManifest

_REQUIRED_PARTITIONS = ("train", "validation", "calibration", "test")


def _normalise_group_values(series: pd.Series, name: str) -> pd.Series:
    values = series.astype("string")
    invalid = values.isna() | values.str.strip().isin(("", "nan", "None", "<NA>"))
    if invalid.any():
        raise ValueError(f"Grouping column '{name}' contains missing or empty values")
    return values.str.strip()


def _allocate_counts(
    fractions: dict[str, float],
    n_units: int,
    partition_names: tuple[str, ...] = _REQUIRED_PARTITIONS,
) -> dict[str, int]:
    if n_units < len(partition_names):
        raise ValueError(
            f"Not enough groups to create {len(partition_names)} non-empty partitions"
        )
    raw = {name: float(fractions[name]) * n_units for name in partition_names}
    counts = {name: max(1, int(np.floor(value))) for name, value in raw.items()}
    while sum(counts.values()) > n_units:
        removable = [name for name in partition_names if counts[name] > 1]
        if not removable:
            raise ValueError(
                f"Not enough groups to create {len(partition_names)} non-empty partitions"
            )
        name = max(removable, key=lambda key: counts[key] - raw[key])
        counts[name] -= 1
    while sum(counts.values()) < n_units:
        name = max(partition_names, key=lambda key: raw[key] - counts[key])
        counts[name] += 1
    return counts


def _finite_numeric(series: pd.Series) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return values[np.isfinite(values)]


def _group_summary(group: pd.DataFrame, columns: ColumnSpec) -> dict[str, float]:
    cheap = _finite_numeric(group[columns.cheap])
    reference = _finite_numeric(group[columns.reference])
    cheap_delta = np.diff(cheap) if cheap.size > 1 else np.asarray([], dtype=float)

    def mean_or_zero(values: np.ndarray) -> float:
        return float(np.mean(values)) if values.size else 0.0

    def std_or_zero(values: np.ndarray) -> float:
        return float(np.std(values)) if values.size else 0.0

    def quantile_or_zero(values: np.ndarray, q: float) -> float:
        return float(np.quantile(values, q)) if values.size else 0.0

    return {
        "rows": float(len(group)),
        "cheap_mean": mean_or_zero(cheap),
        "cheap_std": std_or_zero(cheap),
        "cheap_q10": quantile_or_zero(cheap, 0.10),
        "cheap_q90": quantile_or_zero(cheap, 0.90),
        "reference_mean": mean_or_zero(reference),
        "reference_std": std_or_zero(reference),
        "reference_q10": quantile_or_zero(reference, 0.10),
        "reference_q90": quantile_or_zero(reference, 0.90),
        "absolute_rate_mean": mean_or_zero(np.abs(cheap_delta)),
    }


def _stratification_vector(summary: dict[str, float]) -> np.ndarray:
    return np.asarray(
        [
            summary["cheap_mean"],
            summary["cheap_std"],
            summary["cheap_q10"],
            summary["cheap_q90"],
            summary["reference_mean"],
            summary["reference_std"],
            summary["reference_q10"],
            summary["reference_q90"],
            summary["absolute_rate_mean"],
        ],
        dtype=float,
    )


def _stratified_assignment(
    summaries: dict[str, dict[str, float]],
    fractions: dict[str, float],
    seed: int,
    partition_names: tuple[str, ...] = _REQUIRED_PARTITIONS,
) -> dict[str, list[str]]:
    names = list(partition_names)
    units = sorted(summaries)
    counts = _allocate_counts(fractions, len(units), partition_names)
    rng = np.random.default_rng(seed)

    total_rows = sum(item["rows"] for item in summaries.values())
    global_vector = sum(
        (_stratification_vector(item) * item["rows"] for item in summaries.values()),
        start=np.zeros(9, dtype=float),
    ) / max(total_rows, 1.0)
    matrix = np.vstack([_stratification_vector(item) for item in summaries.values()])
    scale = np.nanstd(matrix, axis=0)
    scale[~np.isfinite(scale) | (scale < 1e-6)] = 1.0
    target_rows = {name: total_rows * float(fractions[name]) for name in names}

    def objective(assignment: dict[str, list[str]]) -> float:
        value = 0.0
        for name in names:
            group_values = assignment[name]
            rows = sum(summaries[unit]["rows"] for unit in group_values)
            vector_total = sum(
                (_stratification_vector(summaries[unit]) * summaries[unit]["rows"] for unit in group_values),
                start=np.zeros(9, dtype=float),
            )
            mean_vector = vector_total / max(rows, 1.0)
            row_error = abs(rows - target_rows[name]) / max(target_rows[name], 1.0)
            distribution_error = float(np.mean(np.abs((mean_vector - global_vector) / scale)))
            value += row_error + 1.25 * distribution_error
        return value

    def random_start() -> dict[str, list[str]]:
        shuffled = list(rng.permutation(np.asarray(units, dtype=object)))
        cursor = 0
        assignment: dict[str, list[str]] = {}
        for name in names:
            assignment[name] = [str(x) for x in shuffled[cursor : cursor + counts[name]]]
            cursor += counts[name]
        return assignment

    best_assignment: dict[str, list[str]] | None = None
    best_score = float("inf")
    restarts = max(8, min(24, len(units)))
    iterations = max(300, len(units) * len(units) * 3)
    for _ in range(restarts):
        current = random_start()
        current_score = objective(current)
        for _ in range(iterations):
            left_index, right_index = rng.choice(len(names), size=2, replace=False)
            left_name, right_name = names[int(left_index)], names[int(right_index)]
            left_pos = int(rng.integers(0, len(current[left_name])))
            right_pos = int(rng.integers(0, len(current[right_name])))
            current[left_name][left_pos], current[right_name][right_pos] = (
                current[right_name][right_pos],
                current[left_name][left_pos],
            )
            candidate_score = objective(current)
            if candidate_score <= current_score:
                current_score = candidate_score
            else:
                current[left_name][left_pos], current[right_name][right_pos] = (
                    current[right_name][right_pos],
                    current[left_name][left_pos],
                )
        if current_score < best_score:
            best_score = current_score
            best_assignment = {name: list(values) for name, values in current.items()}

    if best_assignment is None:
        raise RuntimeError("Unable to construct a stratified group assignment")
    return {name: sorted(values) for name, values in best_assignment.items()}


def _random_assignment(
    units: list[str],
    fractions: dict[str, float],
    seed: int,
    partition_names: tuple[str, ...] = _REQUIRED_PARTITIONS,
) -> dict[str, list[str]]:
    rng = np.random.default_rng(seed)
    shuffled = list(rng.permutation(np.asarray(units, dtype=object)))
    counts = _allocate_counts(fractions, len(shuffled), partition_names)
    cursor = 0
    result: dict[str, list[str]] = {}
    for name in partition_names:
        result[name] = sorted(str(x) for x in shuffled[cursor : cursor + counts[name]])
        cursor += counts[name]
    return result


def make_group_split(
    frame: pd.DataFrame,
    columns: ColumnSpec,
    fractions: dict[str, float],
    seed: int = 42,
    group_by_column: str | None = None,
    split_strategy: str = "stratified_group",
    held_out_group: str | None = None,
    held_out_group_column: str | None = None,
) -> SplitManifest:
    """Split complete groups into four disjoint partitions.

    The default ``stratified_group`` strategy assigns whole groups using a
    deterministic greedy objective that balances row counts and the distribution
    of cheap/reference temperature and transition summaries across partitions.
    It never separates neighboring samples from the same assignment group.

    ``group_by_column`` controls the groups used to allocate train, validation,
    and calibration, for example ``run_id``. ``held_out_group_column`` may be a
    separate super-group column such as ``sensor_unit_id``. Every split group
    belonging to ``held_out_group`` is then forced into test, so an entire pair
    can be unseen while the remaining runs still contribute to all three model-
    development partitions. If ``held_out_group_column`` is omitted, it defaults
    to ``group_by_column`` for backward compatibility. Set ``split_strategy:
    random_group`` only for legacy reproducibility checks.
    """
    if any(key not in fractions for key in _REQUIRED_PARTITIONS):
        raise ValueError(f"fractions must contain {list(_REQUIRED_PARTITIONS)}")
    explicit_holdout = held_out_group is not None
    development_partitions = ("train", "validation", "calibration")
    if explicit_holdout:
        if any(float(fractions[name]) <= 0 for name in development_partitions):
            raise ValueError("explicit held-out groups require positive train, validation, and calibration fractions")
        if not np.isclose(float(fractions["test"]), 0.0):
            raise ValueError("explicit held-out groups require test fraction to be 0; the selected group is the test set")
        if not np.isclose(sum(float(fractions[name]) for name in development_partitions), 1.0):
            raise ValueError("explicit held-out groups require train, validation, and calibration fractions to sum to 1")
    else:
        if any(float(value) <= 0 for value in fractions.values()):
            raise ValueError("split fractions must be positive")
        if not np.isclose(sum(float(fractions[name]) for name in _REQUIRED_PARTITIONS), 1.0):
            raise ValueError("split fractions must sum to 1")

    assignment_column = group_by_column or columns.run
    if assignment_column not in frame.columns:
        raise ValueError(f"Grouping column '{assignment_column}' not found in input frame")
    assignment_values = _normalise_group_values(frame[assignment_column], assignment_column)
    units = sorted(assignment_values.unique().tolist())
    if len(units) < 4:
        raise ValueError(
            f"At least four complete {assignment_column} groups are required for four partitions"
        )

    working = frame.copy()
    working["__split_unit__"] = assignment_values.to_numpy()
    summaries = {
        unit: _group_summary(working[working["__split_unit__"] == unit], columns)
        for unit in units
    }
    strategy = str(split_strategy or "stratified_group").strip().lower()
    if strategy in {"random", "random_group", "group_random"}:
        strategy = "random_group"
    elif strategy in {"stratified", "stratified_group", "balanced_group"}:
        strategy = "stratified_group"
    else:
        raise ValueError(
            "split_strategy must be 'stratified_group' or 'random_group'"
        )

    if explicit_holdout:
        holdout_column = held_out_group_column or group_by_column
        if holdout_column is None:
            raise ValueError(
                "held_out_group requires held_out_group_column or group_by_column"
            )
        if holdout_column not in frame.columns:
            raise ValueError(
                f"Held-out grouping column '{holdout_column}' not found in input frame"
            )
        held_out_group = str(held_out_group).strip()
        holdout_values = _normalise_group_values(frame[holdout_column], holdout_column)
        held_out_mask = holdout_values == held_out_group
        if not held_out_mask.any():
            raise ValueError(
                f"held_out_group '{held_out_group}' is not present in '{holdout_column}'"
            )
        held_out_units = sorted(set(assignment_values[held_out_mask].tolist()))
        remaining_units = [unit for unit in units if unit not in held_out_units]
        remaining_partition_names = development_partitions
        if len(remaining_units) < len(remaining_partition_names):
            raise ValueError(
                "At least three non-held-out split groups are required for "
                "train/validation/calibration"
            )
        remaining_fractions = {
            name: float(fractions[name]) for name in remaining_partition_names
        }
        remaining_summaries = {unit: summaries[unit] for unit in remaining_units}
        if strategy == "random_group":
            remaining_assignment = _random_assignment(
                remaining_units,
                remaining_fractions,
                seed,
                remaining_partition_names,
            )
        else:
            remaining_assignment = _stratified_assignment(
                remaining_summaries,
                remaining_fractions,
                seed,
                remaining_partition_names,
            )
        partitions = {
            name: sorted(remaining_assignment[name]) for name in remaining_partition_names
        }
        partitions["test"] = held_out_units
    elif strategy == "random_group":
        partitions = _random_assignment(units, fractions, seed)
    else:
        partitions = _stratified_assignment(summaries, fractions, seed)

    if group_by_column:
        # Expand super-groups back to run IDs so the rest of the pipeline keeps
        # operating on run-level labels while preserving super-group separation.
        run_values = _normalise_group_values(frame[columns.run], columns.run)
        mapping_frame = pd.DataFrame(
            {"__split_unit__": assignment_values, "__run__": run_values}
        )
        mapping = (
            mapping_frame.groupby("__split_unit__")["__run__"]
            .agg(lambda values: sorted(set(values)))
            .to_dict()
        )
        run_partitions = {
            name: sorted({run for unit in values for run in mapping.get(unit, [])})
            for name, values in partitions.items()
        }
    else:
        run_partitions = partitions

    partition_rows = {
        name: int(sum(summaries[unit]["rows"] for unit in units_for_partition))
        for name, units_for_partition in partitions.items()
    }
    metadata: dict[str, Any] = {
        "strategy": strategy,
        "seed": int(seed),
        "assignment_column": assignment_column,
        "held_out_group_column": held_out_group_column or (group_by_column if held_out_group else None),
        "held_out_group": held_out_group,
        "held_out_assignment_units": sorted(
            partitions["test"] if held_out_group is not None else []
        ),
        "assignment_unit_counts": {name: len(values) for name, values in partitions.items()},
        "assignment_unit_rows": partition_rows,
        "target_fractions": {name: float(fractions[name]) for name in _REQUIRED_PARTITIONS},
        "fraction_basis": (
            "non_held_out_development_runs" if explicit_holdout else "all_assignment_runs"
        ),
        "run_counts": {name: len(values) for name, values in run_partitions.items()},
    }
    return SplitManifest(
        train_groups=run_partitions["train"],
        validation_groups=run_partitions["validation"],
        calibration_groups=run_partitions["calibration"],
        test_groups=run_partitions["test"],
        metadata=metadata,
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
        metadata=dict(data.get("metadata", {})),
    )
