import argparse
import json
from pathlib import Path

import joblib

from temperature_calibration.config import load_config
from temperature_calibration.io.artifacts import load_metadata, load_windowed
from temperature_calibration.models.hybrid import HybridResidualTCN
from temperature_calibration.training.data import seed_everything
from temperature_calibration.training.loop import TrainingConfig, train_model


def _as_bool(value: object, default: bool = False) -> bool:
    """Parse YAML booleans safely, including values written as strings."""
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "y", "1", "on"}:
            return True
        if normalized in {"false", "no", "n", "0", "off"}:
            return False
    return bool(value)


def _read_ablation(config: dict, section_keys: tuple[str, ...] = ("model_mode", "ex_real005", "multidevice")) -> tuple[str, bool, bool, bool]:
    """Read and validate the model-mode configuration.

    Supports the current ``model_mode`` section and the legacy
    ``ex_real005``/``multidevice`` sections (first present key wins).
    """
    ablation: dict = {}
    for key in section_keys:
        candidate = config.get(key, {}) or {}
        if candidate:
            ablation = candidate
            break
    mode = str(ablation.get("mode", "hybrid")).strip().lower().replace("-", "_")
    mode_aliases = {
        "physical": "physical_only",
        "physical_only": "physical_only",
        "no_physics": "no_physics",
        "nophysics": "no_physics",
        "noph": "no_physics",
        "np": "no_physics",
        "hybrid": "hybrid",
        "hy": "hybrid",
        "h": "hybrid",
    }
    if mode not in mode_aliases:
        raise ValueError(
            "mode must be one of: hy (hybrid), noph (no_physics), physical_only"
        )
    mode = mode_aliases[mode]

    # The explicit flags are authoritative when present. Otherwise the mode
    # supplies the expected defaults, which makes the YAML beginner-friendly.
    mode_defaults = {
        "physical_only": (True, False),
        "no_physics": (False, True),
        "hybrid": (True, True),
    }
    default_ss, default_tcn = mode_defaults[mode]
    use_ss = _as_bool(ablation.get("use_state_space_observer"), default_ss)
    use_tcn = _as_bool(ablation.get("use_residual_tcn"), default_tcn)
    use_physics_loss = _as_bool(ablation.get("use_physics_loss"), True)

    expected = (default_ss, default_tcn)
    if (use_ss, use_tcn) != expected:
        print(
            "Warning: ex_real005.mode and branch flags disagree. "
            f"Using explicit flags: use_state_space_observer={use_ss}, "
            f"use_residual_tcn={use_tcn}."
        )
    return mode, use_ss, use_tcn, use_physics_loss


def _cheap_scaling(dataset_dir: Path, feature_names: list[str]) -> tuple[float, float, int]:
    """Read training-only scaling statistics for the raw cheap channel."""
    cheap_channel = feature_names.index("cheap_temperature_c")
    transformer = joblib.load(dataset_dir / "feature_transformer.joblib")
    if transformer.scaler is None or transformer.feature_names is None:
        raise RuntimeError("feature_transformer.joblib has no fitted scaler")
    transformer_index = transformer.feature_names.index("cheap_temperature_c")
    mean = float(transformer.scaler.mean_[transformer_index])
    std = float(transformer.scaler.scale_[transformer_index])
    return mean, max(abs(std), 1e-8), cheap_channel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    mode, use_ss, use_tcn, use_physics_loss = _read_ablation(config)
    print(
        "Active calibration mode: "
        f"{mode} | use_state_space_observer={use_ss} | "
        f"use_residual_tcn={use_tcn} | use_physics_loss={use_physics_loss}"
    )
    if not use_physics_loss:
        print(
            "Note: use_physics_loss is recorded for the experiment, but this "
            "project's current training loop has no separate physics-loss term."
        )

    seed_everything(int(config.get("training", {}).get("seed", config.get("project", {}).get("seed", 42))))
    dataset_dir = Path(args.input).parent / (Path(args.input).stem + "_files")
    metadata = load_metadata(dataset_dir)
    train = load_windowed(dataset_dir / "train.npz")
    validation = load_windowed(dataset_dir / "validation.npz")
    model_cfg = config.get("model", {})
    tcn_blocks = int(model_cfg.get("tcn_blocks", 4))
    tcn_dilations = [int(x) for x in model_cfg.get("tcn_dilations", [1, 2, 4, 8])]
    if len(tcn_dilations) != tcn_blocks:
        tcn_dilations = [2 ** i for i in range(tcn_blocks)]
    channels = len(train.feature_names)
    physical_channel = (
        train.feature_names.index("physical_baseline_c")
        if "physical_baseline_c" in train.feature_names
        else None
    )
    cheap_mean_c, cheap_std_c, cheap_channel = _cheap_scaling(
        dataset_dir, train.feature_names
    )
    if use_ss and physical_channel is None:
        raise ValueError(
            "State-space observer is enabled, but physical_baseline_c is missing "
            "from the dataset features. Rebuild the dataset first."
        )

    model = HybridResidualTCN(
        input_channels=channels,
        hidden_channels=int(model_cfg.get("tcn_channels", 32)),
blocks=tcn_blocks,
        kernel_size=int(model_cfg.get("tcn_kernel_size", 3)),
dilations=tcn_dilations,
        dropout=float(model_cfg.get("tcn_dropout", 0.1)),
        residual_limit_c=float(model_cfg.get("residual_limit_c", 10.0)),
        physical_channel=physical_channel,
        physical_mean_c=float(metadata.get("physical_baseline_mean", 0.0)),
        physical_std_c=float(metadata.get("physical_baseline_std", 1.0)),
        use_state_space_observer=use_ss,
        use_residual_tcn=use_tcn,
        cheap_channel=cheap_channel,
        cheap_mean_c=cheap_mean_c,
        cheap_std_c=cheap_std_c,
    )

    train_cfg = config.get("training", {})
    training_config = TrainingConfig(
        batch_size=int(train_cfg.get("batch_size", 128)),
        epochs=int(train_cfg.get("epochs", 100)),
        learning_rate=float(train_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
        gradient_clip_norm=float(train_cfg.get("gradient_clip_norm", 1.0)),
        patience=int(train_cfg.get("patience", 15)),
        dynamic_loss_weight=float(train_cfg.get("dynamic_loss_weight", 0.1)),
        huber_delta=float(train_cfg.get("huber_delta", 1.0)),
        device=str(train_cfg.get("device", "auto")),
        lr_schedule=str(train_cfg.get("lr_schedule", "cosine")),
        warmup_epochs=int(train_cfg.get("warmup_epochs", 3)),
        min_lr_fraction=float(train_cfg.get("min_lr_fraction", 0.05)),
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "best.pt"
    history = train_model(model, train, validation, training_config, checkpoint)
    model_config = {
        "input_channels": channels,
        "hidden_channels": int(model_cfg.get("tcn_channels", 32)),
        "blocks": int(model_cfg.get("tcn_blocks", 4)),
        "kernel_size": int(model_cfg.get("tcn_kernel_size", 3)),
        "dilations": [int(x) for x in model_cfg.get("tcn_dilations", [1, 2, 4, 8])],
        "dropout": float(model_cfg.get("tcn_dropout", 0.1)),
        "residual_limit_c": float(model_cfg.get("residual_limit_c", 10.0)),
        "physical_channel": physical_channel,
        "physical_mean_c": float(metadata.get("physical_baseline_mean", 0.0)),
        "physical_std_c": float(metadata.get("physical_baseline_std", 1.0)),
        "cheap_channel": cheap_channel,
        "cheap_mean_c": cheap_mean_c,
        "cheap_std_c": cheap_std_c,
        "feature_names": train.feature_names,
        "ablation_mode": mode,
        "use_state_space_observer": use_ss,
        "use_residual_tcn": use_tcn,
        "use_physics_loss": use_physics_loss,
    }
    (output / "model_config.json").write_text(
        json.dumps(model_config, indent=2), encoding="utf-8"
    )
    print(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()

