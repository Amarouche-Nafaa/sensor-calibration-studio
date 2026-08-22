from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class ConformalInterval:
    alpha: float = 0.05
    quantile: float | None = None

    def fit(self, y_true: np.ndarray, y_pred: np.ndarray, scale: np.ndarray | None = None) -> ConformalInterval:
        y_true = np.asarray(y_true, float)
        y_pred = np.asarray(y_pred, float)
        residual = np.abs(y_true - y_pred)
        if scale is not None:
            normalized = residual / np.maximum(np.asarray(scale, float), 1e-6)
            q = np.quantile(normalized, 1.0 - self.alpha, method="higher")
            self.quantile = float(q)
        else:
            self.quantile = float(np.quantile(residual, 1.0 - self.alpha, method="higher"))
        return self

    def interval(self, mean: np.ndarray, scale: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        if self.quantile is None:
            raise RuntimeError("ConformalInterval must be fit before interval")
        mean = np.asarray(mean, float)
        if scale is None:
            width = np.full_like(mean, self.quantile)
        else:
            width = self.quantile * np.maximum(np.asarray(scale, float), 1e-6)
        return mean - width, mean + width

    def coverage(self, y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
        y_true = np.asarray(y_true, float)
        return float(np.mean((y_true >= lower) & (y_true <= upper)))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"alpha": self.alpha, "quantile": self.quantile}), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> ConformalInterval:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return ConformalInterval(alpha=float(data["alpha"]), quantile=data["quantile"])
