from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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
