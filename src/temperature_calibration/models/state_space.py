from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import least_squares


@dataclass
class MultiPoleThermalModel:
    """Causal gray-box approximation using a cheap-sensor-driven thermal state.

    The model predicts the reference-equivalent temperature as a direct term plus
    filtered cheap-sensor states. It is deliberately simple and interpretable;
    use it as a baseline and as the physical branch of the hybrid model.
    """

    order: int = 2
    dt: float = 1.0
    alphas: np.ndarray | None = None
    coefficients: np.ndarray | None = None
    intercept: float = 0.0
    process_noise: float = 0.01
    measurement_noise: float = 0.05

    def _states(self, cheap: np.ndarray, alphas: np.ndarray | None = None) -> np.ndarray:
        cheap = np.asarray(cheap, dtype=float).reshape(-1)
        alphas = np.asarray(alphas if alphas is not None else self.alphas, dtype=float)
        states = np.zeros((len(cheap), len(alphas)), dtype=float)
        if len(cheap) == 0:
            return states
        prev = np.full(len(alphas), cheap[0], dtype=float)
        for k, value in enumerate(cheap):
            prev = alphas * prev + (1.0 - alphas) * value
            states[k] = prev
        return states

    def fit(self, cheap: np.ndarray, reference: np.ndarray, max_nfev: int = 500) -> MultiPoleThermalModel:
        cheap = np.asarray(cheap, dtype=float).reshape(-1)
        reference = np.asarray(reference, dtype=float).reshape(-1)
        valid = np.isfinite(cheap) & np.isfinite(reference)
        cheap, reference = cheap[valid], reference[valid]
        if len(cheap) < max(20, self.order * 10):
            raise ValueError("Not enough finite samples to fit thermal model")
        order = max(1, int(self.order))
        # Constrain time constants to a useful calibration range. Without this,
        # collinear slow poles can produce enormous cancelling coefficients.
        min_tau = max(self.dt * 0.5, 0.25)
        max_tau = max(self.dt * 300.0, 60.0)
        taus = np.geomspace(max(self.dt * 2, min_tau), max(self.dt * 3, min(max_tau, 100.0)), order)
        initial_alpha = np.exp(-self.dt / taus)
        initial_coef = np.r_[0.0, np.ones(order) / order]
        initial = np.r_[np.log(initial_alpha / (1.0 - initial_alpha)), initial_coef]
        alpha_lower = float(np.exp(-self.dt / min_tau))
        alpha_upper = float(np.exp(-self.dt / max_tau))
        logit_lower = np.log(alpha_lower / (1.0 - alpha_lower))
        logit_upper = np.log(alpha_upper / (1.0 - alpha_upper))
        lower = np.r_[np.full(order, logit_lower), np.full(order + 1, -3.0)]
        upper = np.r_[np.full(order, logit_upper), np.full(order + 1, 3.0)]

        def unpack(params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            logits = params[:order]
            alpha = 1.0 / (1.0 + np.exp(-logits))
            coef = params[order:]
            return alpha, coef

        def residual(params: np.ndarray) -> np.ndarray:
            alpha, coef = unpack(params)
            states = self._states(cheap, alpha)
            prediction = coef[0] * cheap + states @ coef[1:]
            prediction += np.mean(reference - prediction)
            regularization = np.sqrt(0.01) * coef
            return np.r_[prediction - reference, regularization]

        result = least_squares(
            residual,
            initial,
            bounds=(lower, upper),
            max_nfev=max_nfev,
            loss="huber",
            f_scale=0.5,
        )
        alpha, coef = unpack(result.x)
        states = self._states(cheap, alpha)
        raw_prediction = coef[0] * cheap + states @ coef[1:]
        self.alphas = alpha
        self.coefficients = coef
        self.intercept = float(np.mean(reference - raw_prediction))
        return self

    def predict(self, cheap: np.ndarray) -> np.ndarray:
        if self.alphas is None or self.coefficients is None:
            raise RuntimeError("Model must be fit before prediction")
        cheap = np.asarray(cheap, dtype=float).reshape(-1)
        states = self._states(cheap)
        return self.intercept + self.coefficients[0] * cheap + states @ self.coefficients[1:]

    @property
    def time_constants_seconds(self) -> np.ndarray:
        if self.alphas is None:
            raise RuntimeError("Model has not been fit")
        return -self.dt / np.log(np.clip(self.alphas, 1e-8, 1.0 - 1e-8))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> MultiPoleThermalModel:
        return joblib.load(path)
