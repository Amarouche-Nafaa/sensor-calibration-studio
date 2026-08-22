from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temperature_calibration.config import load_config
from temperature_calibration.evaluation.metrics import (
    dynamic_metrics,
    interval_metrics,
    regression_metrics,
)
from temperature_calibration.io.artifacts import load_windowed
from temperature_calibration.models.serialization import load_hybrid_model
from temperature_calibration.monitoring.faults import FaultConfig, detect_faults
from temperature_calibration.monitoring.uncertainty import ConformalInterval
from temperature_calibration.training.loop import predict_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=["train", "validation", "calibration", "test"], default="test")
    args = parser.parse_args()
    config = load_config(args.config)
    dataset_dir = Path(args.input).parent / (Path(args.input).stem + "_files")
    test = load_windowed(dataset_dir / f"{args.split}.npz")
    model = load_hybrid_model(args.model)
    device = str(config.get("training", {}).get("device", "auto"))
    mean, scale = predict_model(model, test, device=device)
    monitor_dir = Path(args.model).parent / "monitor"
    conformal_path = monitor_dir / "conformal.json"
    monitor_path = monitor_dir / "monitor.json"
    monitor_config = json.loads(monitor_path.read_text()) if monitor_path.exists() else {}
    if bool(monitor_config.get("apply_bias_correction", False)):
        mean = mean + float(monitor_config.get("calibration_bias_c", 0.0))
    if conformal_path.exists():
        interval = ConformalInterval.load(conformal_path)
        lower, upper = interval.interval(mean, scale)
    else:
        lower, upper = mean - 2 * scale, mean + 2 * scale
    frequency = float(config.get("data", {}).get("common_frequency_hz") or 1.0)
    metrics = {
        "regression": regression_metrics(test.y, mean),
        "dynamic": dynamic_metrics(test.y, mean, 1.0 / frequency),
        "interval": interval_metrics(test.y, lower, upper),
    }
    # Test-time quality monitor: predictive residual score is unavailable without the reference,
    # so this path evaluates input integrity and uncertainty. Reference residual is reported separately.
    fault_cfg = config.get("fault_detection", {})
    monitor = detect_faults(
        cheap=test.raw_cheap if test.raw_cheap is not None else test.x[:, -1, 0],
        timestamps=test.timestamps,
        predicted_scale=scale,
        config=FaultConfig(
            range_min_c=float(fault_cfg.get("range_min_c", -80.0)),
            range_max_c=float(fault_cfg.get("range_max_c", 180.0)),
            max_rate_c_per_second=float(fault_cfg.get("max_rate_c_per_second", 20.0)),
            uncertainty_z_limit=float(fault_cfg.get("uncertainty_z_limit", 4.0)),
            persistence_count=int(fault_cfg.get("persistence_count", 3)),
            score_threshold=float(fault_cfg.get("sequence_score_threshold", 20.0)),
        ),
    )
    metrics["test_fault_status_counts"] = {str(k): int(v) for k, v in zip(*np.unique(monitor["status"], return_counts=True))}
    metrics["reference_residual_fault_like_fraction"] = float(np.mean(np.abs(test.y - mean) > 3 * np.maximum(scale, 1e-6)))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    np.savez_compressed(output / "predictions.npz", y=test.y, mean=mean, scale=scale, lower=lower, upper=upper, timestamps=test.timestamps.astype("datetime64[ns]").astype("int64"))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()




