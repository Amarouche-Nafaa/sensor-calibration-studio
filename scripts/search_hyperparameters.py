from __future__ import annotations

import argparse
from pathlib import Path

import optuna

from temperature_calibration.evaluation.metrics import regression_metrics
from temperature_calibration.io.artifacts import load_metadata, load_windowed
from temperature_calibration.models.hybrid import HybridResidualTCN
from temperature_calibration.training.data import seed_everything
from temperature_calibration.training.loop import TrainingConfig, predict_model, train_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()
    seed_everything(42)
    dataset_dir = Path(args.input).parent / (Path(args.input).stem + "_files")
    train = load_windowed(dataset_dir / "train.npz")
    validation = load_windowed(dataset_dir / "validation.npz")
    metadata = load_metadata(dataset_dir)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    physical_channel = train.feature_names.index("physical_baseline_c") if "physical_baseline_c" in train.feature_names else None

    def objective(trial: optuna.Trial) -> float:
        hidden = trial.suggest_categorical("hidden_channels", [16, 32, 64])
        blocks = trial.suggest_int("blocks", 2, 5)
        kernel = trial.suggest_categorical("kernel_size", [2, 3, 5])
        dropout = trial.suggest_float("dropout", 0.0, 0.25)
        lr = trial.suggest_float("learning_rate", 1e-4, 5e-3, log=True)
        dilations = [2**i for i in range(blocks)]
        model = HybridResidualTCN(
            input_channels=train.x.shape[2], hidden_channels=hidden, blocks=blocks,
            kernel_size=kernel, dilations=dilations, dropout=dropout,
            residual_limit_c=10.0, physical_channel=physical_channel,
            physical_mean_c=float(metadata.get("physical_baseline_mean", 0.0)),
            physical_std_c=float(metadata.get("physical_baseline_std", 1.0)),
        )
        checkpoint = output / f"trial_{trial.number}.pt"
        cfg = TrainingConfig(epochs=30, patience=6, learning_rate=lr, batch_size=128)
        train_model(model, train, validation, cfg, checkpoint)
        mean, _ = predict_model(model, validation)
        score = regression_metrics(validation.y, mean)["rmse_c"]
        trial.set_user_attr("params", trial.params)
        return score

    study = optuna.create_study(direction="minimize", study_name="temperature_calibration")
    study.optimize(objective, n_trials=args.trials)
    study.trials_dataframe().to_csv(output / "trials.csv", index=False)
    (output / "best_params.txt").write_text(str(study.best_params), encoding="utf-8")
    print(study.best_trial.value, study.best_params)


if __name__ == "__main__":
    main()
