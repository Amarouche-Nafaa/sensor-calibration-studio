from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temperature_calibration.evaluation.metrics import regression_metrics
from temperature_calibration.io.artifacts import load_windowed
from temperature_calibration.models.baselines import (
    make_arx_model,
    make_static_models,
)


def design_features(data):
    last = data.x[:, -1, :]
    mean = data.x.mean(axis=1)
    std = data.x.std(axis=1)
    return np.concatenate([last, mean, std], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to dataset.npz; partitions are in dataset_files")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    dataset_dir = Path(args.input).parent / (Path(args.input).stem + "_files")
    train = load_windowed(dataset_dir / "train.npz")
    validation = load_windowed(dataset_dir / "validation.npz")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    x_train, x_val = design_features(train), design_features(validation)
    models = make_static_models()
    results = {}
    for name, model in models.items():
        if name in {"ridge", "polynomial"}:
            model.fit(x_train[:, :1], train.y)
            pred = model.predict(x_val[:, :1])
        else:
            model.fit(x_train, train.y)
            pred = model.predict(x_val)
        model.save(output / f"{name}.joblib")
        results[name] = regression_metrics(validation.y, pred)
    # An ARX model uses the cheap-temperature channel from each window.
    arx = make_arx_model(lags=min(30, train.x.shape[1]))
    arx.fit(train.x[:, :, 0], train.y)
    # Predict using lag features ending at each validation window.
    arx_pred = arx.predict(validation.x[:, :, 0])
    arx.save(output / "arx_ridge.joblib")
    results["arx_ridge"] = regression_metrics(validation.y, arx_pred)
    (output / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
