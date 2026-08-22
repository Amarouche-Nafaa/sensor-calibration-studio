import json
from pathlib import Path
from typing import Any

import torch

from temperature_calibration.models.hybrid import HybridResidualTCN

_REQUIRED_MODEL_KEYS = [
    "input_channels",
    "hidden_channels",
    "blocks",
    "kernel_size",
    "dilations",
    "dropout",
    "residual_limit_c",
    "physical_channel",
    "physical_mean_c",
    "physical_std_c",
]

_OPTIONAL_MODEL_DEFAULTS: dict[str, Any] = {
    "cheap_channel": 0,
    "cheap_mean_c": 0.0,
    "cheap_std_c": 1.0,
    "use_state_space_observer": True,
    "use_residual_tcn": True,
}


def load_hybrid_model(model_dir: str | Path, device: str = "cpu") -> HybridResidualTCN:
    """Load a trained model and restore its architecture/ablation settings.

    Models created before the ablation update remain loadable because the new
    branch settings are optional. The original architecture fields are
    required; silently inventing those values could create a model that does
    not match the checkpoint.
    """
    model_dir = Path(model_dir)
    config_path = model_dir / "model_config.json"
    checkpoint_path = model_dir / "best.pt"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing model configuration: {config_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing model checkpoint: {checkpoint_path}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    missing = [key for key in _REQUIRED_MODEL_KEYS if key not in config]
    if missing:
        raise ValueError(
            "model_config.json is incomplete. Missing required fields: "
            + ", ".join(missing)
            + ". This usually means the model directory was created by the old "
            "train_hybrid.py. Rerun the training step with the updated script."
        )

    constructor_config = {
        key: config[key] for key in _REQUIRED_MODEL_KEYS
    }
    constructor_config.update(
        {
            key: config.get(key, default)
            for key, default in _OPTIONAL_MODEL_DEFAULTS.items()
        }
    )

    model = HybridResidualTCN(**constructor_config)
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device)