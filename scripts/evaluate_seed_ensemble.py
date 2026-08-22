from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def regression(y: np.ndarray, mean: np.ndarray) -> dict[str, float]:
    err = mean - y
    return {
        "n": int(y.size),
        "mae_c": float(np.mean(np.abs(err))),
        "rmse_c": float(np.sqrt(np.mean(err**2))),
        "bias_c": float(np.mean(err)),
        "p95_abs_error_c": float(np.quantile(np.abs(err), 0.95)),
        "max_abs_error_c": float(np.max(np.abs(err))),
    }


def load_prediction(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path)
    return {key: data[key] for key in data.files}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    payloads = []
    for name in args.names:
        path = args.root / name / f"eval_{args.split}" / "predictions.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        payloads.append(load_prediction(path))

    reference = payloads[0]
    y = reference["y"].astype(float)
    means = np.stack([p["mean"].astype(float) for p in payloads])
    scales = np.stack([p["scale"].astype(float) for p in payloads])
    for p in payloads[1:]:
        if not np.array_equal(reference["timestamps"], p["timestamps"]):
            raise ValueError("ensemble members do not share identical timestamps")
        if not np.array_equal(y, p["y"].astype(float)):
            raise ValueError("ensemble members do not share identical labels")

    ensemble_mean = means.mean(axis=0)
    ensemble_scale = np.sqrt(np.mean(scales**2, axis=0) + np.var(means, axis=0))
    result = {
        "split": args.split,
        "members": args.names,
        "metrics": regression(y, ensemble_mean),
        "member_metrics": [regression(y, m) for m in means],
        "mean_scale_c": float(np.mean(ensemble_scale)),
        "p95_scale_c": float(np.quantile(ensemble_scale, 0.95)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

