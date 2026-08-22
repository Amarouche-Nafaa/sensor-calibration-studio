from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from temperature_calibration.schemas import WindowedDataset
from temperature_calibration.training.data import make_loader
from temperature_calibration.training.losses import robust_calibration_loss


@dataclass
class TrainingConfig:
    batch_size: int = 128
    epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    gradient_clip_norm: float = 1.0
    patience: int = 15
    dynamic_loss_weight: float = 0.1
    huber_delta: float = 1.0
    device: str = "auto"
    lr_schedule: str = "cosine"  # "cosine" or "none"
    warmup_epochs: int = 3
    min_lr_fraction: float = 0.05


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    config: TrainingConfig,
) -> float:
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        mean, scale = model(x)
        loss = robust_calibration_loss(mean, scale, y, dynamic_weight=config.dynamic_loss_weight, huber_delta=config.huber_delta)
        if training:
            loss.backward()
            if config.gradient_clip_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
            optimizer.step()
        total += float(loss.detach().cpu()) * len(y)
        count += len(y)
    return total / max(count, 1)


def train_model(
    model: nn.Module,
    train_data: WindowedDataset,
    validation_data: WindowedDataset,
    config: TrainingConfig,
    checkpoint_path: str | Path,
) -> dict[str, list[float] | int | str]:
    device = resolve_device(config.device)
    model.to(device)
    train_loader = make_loader(train_data, config.batch_size, shuffle=True)
    validation_loader = make_loader(validation_data, config.batch_size, shuffle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    use_schedule = str(config.lr_schedule).lower() == "cosine"
    warmup = max(0, int(config.warmup_epochs))
    min_frac = float(config.min_lr_fraction)

    def _set_lr(epoch: int) -> None:
        """Cosine schedule with linear warmup, per-epoch (in place)."""
        if not use_schedule:
            return
        if epoch < warmup:
            lr = config.learning_rate * (epoch + 1) / max(1, warmup)
        else:
            progress = (epoch - warmup) / max(1, config.epochs - warmup)
            cosine = 0.5 * (1.0 + np.cos(np.pi * min(progress, 1.0)))
            lr = config.learning_rate * (min_frac + (1.0 - min_frac) * cosine)
        for group in optimizer.param_groups:
            group["lr"] = lr

    best_loss = float("inf")
    best_epoch = -1
    patience_left = config.patience
    history: dict[str, list[float] | int | str] = {"train_loss": [], "validation_loss": [], "device": str(device), "best_epoch": -1}
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(config.epochs):
        _set_lr(epoch)
        train_loss = _run_epoch(model, train_loader, optimizer, device, config)
        val_loss = _run_epoch(model, validation_loader, None, device, config)
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(val_loss)
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            patience_left = config.patience
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "validation_loss": val_loss}, checkpoint_path)
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
    history["best_epoch"] = best_epoch
    history["best_validation_loss"] = best_loss
    with checkpoint_path.with_suffix(".history.json").open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    return history


def predict_model(model: nn.Module, data: WindowedDataset, device: str = "auto") -> tuple[np.ndarray, np.ndarray]:
    resolved = resolve_device(device)
    model.to(resolved).eval()
    loader = make_loader(data, batch_size=1024, shuffle=False)
    means, scales = [], []
    with torch.no_grad():
        for x, _ in loader:
            mean, scale = model(x.to(resolved))
            means.append(mean.cpu().numpy())
            scales.append(scale.cpu().numpy())
    return np.concatenate(means), np.concatenate(scales)
