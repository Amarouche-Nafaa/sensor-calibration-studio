from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temperature_calibration.config import load_config
from temperature_calibration.io.artifacts import load_windowed
from temperature_calibration.models.serialization import load_hybrid_model
from temperature_calibration.training.loop import predict_model


def metrics(y: np.ndarray, mean: np.ndarray) -> dict[str, float]:
    err = np.asarray(mean, dtype=float) - np.asarray(y, dtype=float)
    return {
        "n": int(err.size),
        "mae_c": float(np.mean(np.abs(err))),
        "rmse_c": float(np.sqrt(np.mean(err**2))),
        "bias_c": float(np.mean(err)),
        "p95_abs_error_c": float(np.quantile(np.abs(err), 0.95)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    dataset_dir = args.input.parent / (args.input.stem + "_files")
    model = load_hybrid_model(args.model)
    device = str(cfg.get("training", {}).get("device", "auto"))
    calibration = load_windowed(dataset_dir / "calibration.npz")
    validation = load_windowed(dataset_dir / "validation.npz")
    test = load_windowed(dataset_dir / "test.npz")
    cal_mean, _ = predict_model(model, calibration, device=device)
    val_mean, _ = predict_model(model, validation, device=device)
    test_mean, _ = predict_model(model, test, device=device)
    offset_calibration = float(np.mean(calibration.y - cal_mean))
    offset_validation = float(np.mean(validation.y - val_mean))
    offset_combined = float(np.mean(np.concatenate([calibration.y - cal_mean, validation.y - val_mean])))
    candidates = {"none": 0.0, "calibration": offset_calibration, "validation": offset_validation, "combined": offset_combined}
    validation_mae_by_offset = {name: metrics(validation.y, val_mean + value)["mae_c"] for name, value in candidates.items()}
    selected_name = min(validation_mae_by_offset, key=validation_mae_by_offset.get)
    offset = candidates[selected_name]
    result = {
        "calibration_metrics_before": metrics(calibration.y, cal_mean),
        "validation_metrics_before": metrics(validation.y, val_mean),
        "offset_candidates_c": candidates,
        "validation_mae_by_offset": validation_mae_by_offset,
        "selected_offset_source": selected_name,
        "calibration_offset_c": offset,
        "test_metrics_before": metrics(test.y, test_mean),
        "test_metrics_after": metrics(test.y, test_mean + offset),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

