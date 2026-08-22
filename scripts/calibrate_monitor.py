from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temperature_calibration.config import load_config
from temperature_calibration.io.artifacts import load_windowed
from temperature_calibration.models.serialization import load_hybrid_model
from temperature_calibration.monitoring.faults import (
    nominal_score_threshold,
    sequence_reconstruction_score,
)
from temperature_calibration.monitoring.uncertainty import ConformalInterval
from temperature_calibration.training.loop import predict_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", required=True, help="Hybrid artifact directory")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    dataset_dir = Path(args.input).parent / (Path(args.input).stem + "_files")
    calibration = load_windowed(dataset_dir / "calibration.npz")
    model = load_hybrid_model(args.model)
    mean, scale = predict_model(model, calibration, device=str(config.get("training", {}).get("device", "auto")))
    calibration_bias_c = float(np.mean(calibration.y - mean))
    mean = mean + calibration_bias_c
    interval = ConformalInterval(alpha=0.05).fit(calibration.y, mean, scale)
    lower, upper = interval.interval(mean, scale)
    scores = np.abs(calibration.y - mean) / np.maximum(scale, 1e-6)
    cfg = config.get("fault_detection", {})
    threshold = nominal_score_threshold(scores, float(cfg.get("nominal_quantile", 0.999)))
    cheap_values = calibration.raw_cheap if calibration.raw_cheap is not None else calibration.x[:, -1, 0]
    sequence_threshold = nominal_score_threshold(
        sequence_reconstruction_score(cheap_values, int(cfg.get("score_window", 5))),
        float(cfg.get("nominal_quantile", 0.999)),
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    interval.save(output / "conformal.json")
    monitor = {
        "normalized_residual_threshold": threshold,
        "sequence_score_threshold": sequence_threshold,
        "score_window": int(cfg.get("score_window", 5)),
        "persistence_count": int(cfg.get("persistence_count", 3)),
        "range_min_c": float(cfg.get("range_min_c", -80.0)),
        "range_max_c": float(cfg.get("range_max_c", 180.0)),
        "max_rate_c_per_second": float(cfg.get("max_rate_c_per_second", 20.0)),
        "uncertainty_z_limit": float(cfg.get("uncertainty_z_limit", 4.0)),
        "calibration_coverage": interval.coverage(calibration.y, lower, upper),
    "calibration_bias_c": calibration_bias_c,
    }
    (output / "monitor.json").write_text(json.dumps(monitor, indent=2), encoding="utf-8")
    print(json.dumps(monitor, indent=2))


if __name__ == "__main__":
    main()

