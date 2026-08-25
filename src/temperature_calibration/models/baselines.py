from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


@dataclass
class BaselineModel:
    name: str
    estimator: object
    feature_names: list[str]

    def fit(self, x: np.ndarray, y: np.ndarray) -> BaselineModel:
        self.estimator.fit(x, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.estimator.predict(x), dtype=float)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> BaselineModel:
        return joblib.load(path)


def make_static_models(degree: int = 2, random_state: int = 42) -> dict[str, BaselineModel]:
    return {
        "ridge": BaselineModel(
            "ridge",
            Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=1.0))]),
            ["cheap_temperature_c"],
        ),
        "polynomial": BaselineModel(
            "polynomial",
            Pipeline(
                [
                    ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
                    ("scale", StandardScaler()),
                    ("ridge", Ridge(alpha=1.0)),
                ]
            ),
            ["cheap_temperature_c"],
        ),
        "hist_gradient_boosting": BaselineModel(
            "hist_gradient_boosting",
            HistGradientBoostingRegressor(
                max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=0.1,
                random_state=random_state,
            ),
            [],
        ),
        "random_forest": BaselineModel(
            "random_forest",
            RandomForestRegressor(
                n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=random_state,
            ),
            [],
        ),
    }


def make_lag_features(x: np.ndarray, lags: int = 10) -> np.ndarray:
    """Create causal lag features from a one-dimensional sequence."""
    x = np.asarray(x, dtype=float).reshape(-1)
    if lags < 1:
        raise ValueError("lags must be >= 1")
    out = np.zeros((len(x), lags), dtype=float)
    for lag in range(lags):
        out[lag:, lag] = x[: len(x) - lag]
        if lag:
            out[:lag, lag] = x[0]
    return out


def make_arx_model(lags: int = 30, alpha: float = 1.0) -> BaselineModel:
    return BaselineModel(
        "arx_ridge",
        Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=alpha))]),
        [f"cheap_lag_{i}" for i in range(lags)],
    )


class ScalarBaseline(Protocol):
    """Common fit/predict contract for scalar calibration baselines."""

    def fit(
        self,
        cheap: np.ndarray,
        reference: np.ndarray,
        context: np.ndarray | None = None,
    ) -> ScalarBaseline: ...

    def predict(self, cheap: np.ndarray, context: np.ndarray | None = None) -> np.ndarray: ...


@dataclass
class IdentityBaseline:
    """No-op baseline used when the residual model corrects the raw sensor directly."""

    def fit(
        self,
        cheap: np.ndarray,
        reference: np.ndarray,
        context: np.ndarray | None = None,
    ) -> IdentityBaseline:
        return self

    def predict(self, cheap: np.ndarray, context: np.ndarray | None = None) -> np.ndarray:
        return np.asarray(cheap, dtype=float).copy()


@dataclass
class StaticAffineBaseline:
    """Training-only least-squares reference ≈ intercept + slope × cheap baseline."""

    intercept: float = 0.0
    slope: float = 1.0
    fitted: bool = False

    def fit(
        self,
        cheap: np.ndarray,
        reference: np.ndarray,
        context: np.ndarray | None = None,
    ) -> StaticAffineBaseline:
        x = np.asarray(cheap, dtype=float).reshape(-1)
        y = np.asarray(reference, dtype=float).reshape(-1)
        valid = np.isfinite(x) & np.isfinite(y)
        if int(valid.sum()) < 2:
            raise ValueError("StaticAffineBaseline requires at least two finite paired observations")
        design = np.column_stack([np.ones(int(valid.sum())), x[valid]])
        self.intercept, self.slope = (
            float(value) for value in np.linalg.lstsq(design, y[valid], rcond=None)[0]
        )
        self.fitted = True
        return self

    def predict(self, cheap: np.ndarray, context: np.ndarray | None = None) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("StaticAffineBaseline must be fit before prediction")
        return self.intercept + self.slope * np.asarray(cheap, dtype=float)


@dataclass
class ContextAffineBaseline:
    """Affine calibration with explicit environmental/context covariates."""

    intercept: float = 0.0
    cheap_slope: float = 1.0
    context_coefficients: tuple[float, ...] = ()
    fitted: bool = False

    def fit(
        self,
        cheap: np.ndarray,
        reference: np.ndarray,
        context: np.ndarray | None = None,
    ) -> ContextAffineBaseline:
        if context is None or np.asarray(context).ndim != 2 or np.asarray(context).shape[1] < 1:
            raise ValueError("ContextAffineBaseline requires one or more numeric context columns")
        x = np.asarray(cheap, dtype=float).reshape(-1)
        y = np.asarray(reference, dtype=float).reshape(-1)
        context_array = np.asarray(context, dtype=float)
        if len(context_array) != len(x):
            raise ValueError("Context rows must match the cheap/reference sample count")
        valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(context_array).all(axis=1)
        if int(valid.sum()) < context_array.shape[1] + 2:
            raise ValueError("Too few finite rows to fit contextual affine calibration")
        design = np.column_stack([np.ones(int(valid.sum())), x[valid], context_array[valid]])
        coefficients = np.linalg.lstsq(design, y[valid], rcond=None)[0]
        self.intercept = float(coefficients[0])
        self.cheap_slope = float(coefficients[1])
        self.context_coefficients = tuple(float(value) for value in coefficients[2:])
        self.fitted = True
        return self

    def predict(self, cheap: np.ndarray, context: np.ndarray | None = None) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("ContextAffineBaseline must be fit before prediction")
        if context is None:
            raise ValueError("ContextAffineBaseline requires context values for prediction")
        x = np.asarray(cheap, dtype=float).reshape(-1)
        context_array = np.asarray(context, dtype=float)
        if context_array.ndim != 2 or context_array.shape[1] != len(self.context_coefficients):
            raise ValueError("Context column count does not match the fitted model")
        output = self.intercept + self.cheap_slope * x + context_array @ np.asarray(self.context_coefficients)
        output[~np.isfinite(context_array).all(axis=1)] = np.nan
        return output


def make_scalar_baseline(name: str) -> ScalarBaseline:
    """Create a generic scalar baseline; the thermal observer remains temperature-specific."""

    if name == "identity":
        return IdentityBaseline()
    if name == "static_affine":
        return StaticAffineBaseline()
    if name == "context_affine":
        return ContextAffineBaseline()
    if name == "thermal_observer":
        raise ValueError(
            "thermal_observer is retained as the temperature-specific physical baseline and "
            "is constructed by the temperature training pipeline"
        )
    raise ValueError("Unknown baseline. Choose identity, static_affine, context_affine, or thermal_observer")
