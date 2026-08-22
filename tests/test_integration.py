from __future__ import annotations

import numpy as np
import pandas as pd

from temperature_calibration.evaluation.metrics import regression_metrics
from temperature_calibration.models.hybrid import HybridResidualTCN
from temperature_calibration.preprocessing.features import add_features, make_windows
from temperature_calibration.schemas import ColumnSpec
from temperature_calibration.training.loop import TrainingConfig, predict_model, train_model


def test_tiny_training_pipeline(tmp_path):
    rows = []
    for run in range(4):
        times = pd.date_range("2026-01-01", periods=40, freq="1s", tz="UTC")
        reference = 20 + run + np.sin(np.arange(40) / 8.0)
        cheap = reference - 0.15
        for t, c, r in zip(times, cheap, reference):
            rows.append({"timestamp": t, "cheap_temperature_c": c, "reference_temperature_c": r, "run_id": f"run_{run}"})
    columns = ColumnSpec()
    frame, names = add_features(pd.DataFrame(rows), columns, 1.0)
    train = make_windows(frame, names, columns, 8, {"run_0", "run_1"})
    val = make_windows(frame, names, columns, 8, {"run_2"})
    model = HybridResidualTCN(input_channels=train.x.shape[2], hidden_channels=4, blocks=2, dilations=[1, 2], physical_channel=None)
    history = train_model(model, train, val, TrainingConfig(epochs=2, patience=2, batch_size=16), tmp_path / "best.pt")
    mean, scale = predict_model(model, val)
    assert len(history["train_loss"]) >= 1
    assert np.isfinite(scale).all()
    assert regression_metrics(val.y, mean)["n"] == len(val.y)
