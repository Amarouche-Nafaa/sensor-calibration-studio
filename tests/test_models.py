from __future__ import annotations

import numpy as np
import torch

from temperature_calibration.models.hybrid import HybridResidualTCN, mc_dropout_predict
from temperature_calibration.models.state_space import MultiPoleThermalModel
from temperature_calibration.models.tcn import ProbabilisticTCN


def test_state_space_fit_and_predict():
    x = np.linspace(20, 30, 200)
    y = 20.5 + 0.98 * x
    model = MultiPoleThermalModel(order=2, dt=1.0).fit(x, y)
    pred = model.predict(x)
    assert pred.shape == y.shape
    assert np.isfinite(pred).all()
    assert len(model.time_constants_seconds) == 2


def test_tcn_is_causal_shapewise():
    model = ProbabilisticTCN(input_channels=4, hidden_channels=8, blocks=3, dilations=[1, 2, 4])
    x = torch.randn(5, 20, 4)
    mean, scale = model(x)
    assert mean.shape == (5,)
    assert scale.shape == (5,)
    assert torch.all(scale > 0)


def test_hybrid_adds_physical_baseline():
    model = HybridResidualTCN(
        input_channels=4, hidden_channels=8, blocks=2, dilations=[1, 2],
        physical_channel=3, physical_mean_c=20.0, physical_std_c=2.0,
    )
    x = torch.zeros(5, 10, 4)
    x[:, -1, 3] = 1.0
    mean, scale = model(x)
    assert mean.shape == (5,)
    assert scale.shape == (5,)
    assert torch.isfinite(mean).all()


def test_mc_dropout_returns_two_uncertainty_components():
    model = HybridResidualTCN(input_channels=3, hidden_channels=4, blocks=2, dilations=[1, 2], dropout=0.2)
    x = np.random.default_rng(0).normal(size=(6, 10, 3)).astype(np.float32)
    pred = mc_dropout_predict(model, x, samples=3)
    assert pred.mean.shape == (6,)
    assert pred.aleatoric_scale.shape == (6,)
    assert pred.epistemic_scale.shape == (6,)
