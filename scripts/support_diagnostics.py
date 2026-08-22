from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


TAIL_LOW = 0.01
TAIL_HIGH = 0.99
TAIL_WINDOW_FRACTION = 0.05


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(v) for v in value.tolist()]
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def load_partition(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as data:
        result = {key: data[key] for key in data.files}
    if "x" not in result or "y" not in result:
        raise ValueError(f"Partition {path} must contain x and y arrays")
    return result


def _feature_names(data: dict[str, np.ndarray]) -> list[str]:
    names = data.get("feature_names")
    if names is None:
        return [f"feature_{i}" for i in range(data["x"].shape[-1])]
    return [str(x) for x in names.tolist()]


def _finite(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return values[np.isfinite(values)]


def _summary(values: np.ndarray) -> dict[str, Any]:
    finite = _finite(values)
    if finite.size == 0:
        return {
            "n": 0,
            "min": None,
            "max": None,
            "q01": None,
            "q99": None,
            "q005": None,
            "q995": None,
            "mean": None,
            "std": None,
        }
    return {
        "n": int(finite.size),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "q01": float(np.quantile(finite, TAIL_LOW)),
        "q99": float(np.quantile(finite, TAIL_HIGH)),
        "q005": float(np.quantile(finite, 0.005)),
        "q995": float(np.quantile(finite, 0.995)),
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
    }


def _window_support_flags(x: np.ndarray, profile: dict[str, Any]) -> dict[str, np.ndarray]:
    x = np.asarray(x, dtype=float)
    if x.ndim != 3:
        raise ValueError(f"Expected x with shape [windows, time, features], got {x.shape}")
    feature_profiles = profile["features"]
    if x.shape[-1] != len(feature_profiles):
        raise ValueError(
            f"Feature count mismatch: windows have {x.shape[-1]}, profile has {len(feature_profiles)}"
        )

    strict = np.zeros(x.shape, dtype=bool)
    tail = np.zeros(x.shape, dtype=bool)
    finite = np.isfinite(x)
    for index, item in enumerate(feature_profiles):
        values = x[:, :, index]
        minimum = item.get("min")
        maximum = item.get("max")
        q01 = item.get("q01")
        q99 = item.get("q99")
        if minimum is not None and maximum is not None:
            strict[:, :, index] = finite[:, :, index] & (
                (values < float(minimum)) | (values > float(maximum))
            )
        if q01 is not None and q99 is not None:
            tail[:, :, index] = finite[:, :, index] & (
                (values < float(q01)) | (values > float(q99))
            )

    finite_count = finite.sum(axis=(1, 2)).astype(float)
    tail_count = tail.sum(axis=(1, 2)).astype(float)
    tail_fraction = np.divide(
        tail_count,
        finite_count,
        out=np.zeros_like(tail_count),
        where=finite_count > 0,
    )
    strict_window = strict.any(axis=(1, 2))
    tail_window = tail_fraction >= TAIL_WINDOW_FRACTION
    feature_count = (strict | tail).any(axis=1).sum(axis=1)
    ood = strict_window | tail_window
    status = np.full(len(x), "IN_SUPPORT", dtype=object)
    status[tail_window & ~strict_window] = "TAIL"
    status[strict_window] = "OOD"
    return {
        "ood_flag": ood,
        "ood_status": status,
        "strict_ood_flag": strict_window,
        "tail_ood_flag": tail_window,
        "ood_feature_count": feature_count.astype(int),
        "ood_tail_scalar_fraction": tail_fraction,
        "finite_scalar_count": finite_count.astype(int),
    }


def score_windows(x: np.ndarray, profile: dict[str, Any]) -> dict[str, np.ndarray]:
    return _window_support_flags(x, profile)


def _partition_diagnostics(
    data: dict[str, np.ndarray],
    profile: dict[str, Any],
) -> dict[str, Any]:
    flags = score_windows(data["x"], profile)
    y = np.asarray(data["y"], dtype=float)
    finite_y = np.isfinite(y)
    target = profile["target"]
    target_strict = np.zeros(len(y), dtype=bool)
    target_tail = np.zeros(len(y), dtype=bool)
    if target.get("min") is not None and target.get("max") is not None:
        target_strict = finite_y & ((y < target["min"]) | (y > target["max"]))
    if target.get("q01") is not None and target.get("q99") is not None:
        target_tail = finite_y & ((y < target["q01"]) | (y > target["q99"]))
    return {
        "n_windows": int(len(data["x"])),
        "n_finite_target": int(finite_y.sum()),
        "target_summary": _summary(y),
        "feature_ood_window_fraction": float(np.mean(flags["ood_flag"])) if len(y) else 0.0,
        "strict_ood_window_fraction": float(np.mean(flags["strict_ood_flag"])) if len(y) else 0.0,
        "tail_ood_window_fraction": float(np.mean(flags["tail_ood_flag"])) if len(y) else 0.0,
        "target_outside_training_min_max_fraction": float(np.mean(target_strict)) if len(y) else 0.0,
        "target_outside_training_q01_q99_fraction": float(np.mean(target_tail)) if len(y) else 0.0,
        "ood_status_counts": {
            str(key): int(value)
            for key, value in zip(*np.unique(flags["ood_status"], return_counts=True))
        },
    }


def build_profile(dataset_dir: Path) -> dict[str, Any]:
    train_path = dataset_dir / "train.npz"
    if not train_path.exists():
        raise FileNotFoundError(f"Training partition not found: {train_path}")
    train = load_partition(train_path)
    x_train = np.asarray(train["x"], dtype=float)
    if x_train.ndim != 3:
        raise ValueError(f"Expected training x with 3 dimensions, got {x_train.shape}")
    names = _feature_names(train)
    if len(names) != x_train.shape[-1]:
        raise ValueError("feature_names length does not match x feature dimension")
    feature_profiles = [_summary(x_train[:, :, i]) | {"name": names[i], "index": i} for i in range(x_train.shape[-1])]
    profile: dict[str, Any] = {
        "schema_version": 1,
        "source": "train.npz support profile",
        "training_partition": str(train_path),
        "n_training_windows": int(len(x_train)),
        "window_shape": [int(v) for v in x_train.shape[1:]],
        "feature_names": names,
        "features": feature_profiles,
        "target": _summary(train["y"]),
        "flagging": {
            "tail_low_quantile": TAIL_LOW,
            "tail_high_quantile": TAIL_HIGH,
            "tail_window_fraction_threshold": TAIL_WINDOW_FRACTION,
            "strict_rule": "any finite window value outside training min/max",
            "tail_rule": "at least 5 percent of finite window feature values outside training q01-q99",
            "prediction_effect": "diagnostic columns only; model prediction and existing status are unchanged",
        },
        "partitions": {},
    }
    for name in ("train", "validation", "calibration", "test"):
        path = dataset_dir / f"{name}.npz"
        if path.exists():
            data = load_partition(path)
            profile["partitions"][name] = _partition_diagnostics(data, profile)
    return _json_safe(profile)


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile training support and summarize OOD coverage by partition")
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    profile = build_profile(Path(args.dataset_dir))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(f"Wrote training-support diagnostics to {output}")
    for name, summary in profile["partitions"].items():
        print(
            f"{name}: windows={summary['n_windows']} "
            f"feature_ood={summary['feature_ood_window_fraction']:.4f} "
            f"target_outside_train_range={summary['target_outside_training_min_max_fraction']:.4f}"
        )


if __name__ == "__main__":
    main()
