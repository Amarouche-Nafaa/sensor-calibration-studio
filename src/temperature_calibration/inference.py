from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from temperature_calibration.models.serialization import load_hybrid_model
from temperature_calibration.monitoring.faults import FaultConfig, detect_faults
from temperature_calibration.monitoring.uncertainty import ConformalInterval
from temperature_calibration.schemas import PredictionResult, WindowedDataset
from temperature_calibration.training.loop import predict_model


@dataclass
class Calibrator:
    model_dir: Path
    monitor_dir: Path | None = None
    device: str = "cpu"

    def __post_init__(self) -> None:
        self.model_dir = Path(self.model_dir)
        self.monitor_dir = Path(self.monitor_dir) if self.monitor_dir else self.model_dir.parent / "monitor"
        self.model = load_hybrid_model(self.model_dir, self.device)
        conformal_path = self.monitor_dir / "conformal.json"
        self.interval = ConformalInterval.load(conformal_path) if conformal_path.exists() else None
        monitor_path = self.monitor_dir / "monitor.json"
        self.monitor_config = json.loads(monitor_path.read_text()) if monitor_path.exists() else {}

    def predict(self, windows: WindowedDataset) -> PredictionResult:
        mean, scale = predict_model(self.model, windows, self.device)
        if bool(self.monitor_config.get("apply_bias_correction", False)):
            mean = mean + float(self.monitor_config.get("calibration_bias_c", 0.0))
        lower = upper = None
        if self.interval is not None:
            lower, upper = self.interval.interval(mean, scale)
        else:
            lower, upper = mean - 2.0 * scale, mean + 2.0 * scale
        fault_cfg = FaultConfig(
            range_min_c=float(self.monitor_config.get("range_min_c", -80.0)),
            range_max_c=float(self.monitor_config.get("range_max_c", 180.0)),
            max_rate_c_per_second=float(self.monitor_config.get("max_rate_c_per_second", 20.0)),
            uncertainty_z_limit=float(self.monitor_config.get("uncertainty_z_limit", 4.0)),
            score_threshold=float(self.monitor_config.get("sequence_score_threshold", 20.0)),
            persistence_count=int(self.monitor_config.get("persistence_count", 3)),
            score_window=int(self.monitor_config.get("score_window", 5)),
        )
        cheap_values = windows.raw_cheap if windows.raw_cheap is not None else windows.x[:, -1, 0]
        diagnostics = detect_faults(cheap_values, windows.timestamps, scale, config=fault_cfg)
        return PredictionResult(
            mean=mean,
            scale=scale,
            lower=lower,
            upper=upper,
            status=diagnostics["status"],
            scores={key: value for key, value in diagnostics.items() if key != "status"},
            metadata={"model_dir": str(self.model_dir), "device": self.device},
        )

