from __future__ import annotations

import numpy as np
import pandas as pd

from temperature_calibration.monitoring.faults import FaultConfig, detect_faults, inject_fault
from temperature_calibration.monitoring.uncertainty import ConformalInterval


def test_conformal_interval_has_reasonable_training_coverage():
    rng = np.random.default_rng(1)
    true = rng.normal(size=200)
    pred = true + rng.normal(scale=0.1, size=200)
    scale = np.full(200, 0.1)
    conformal = ConformalInterval(alpha=0.1).fit(true, pred, scale)
    lower, upper = conformal.interval(pred, scale)
    assert conformal.coverage(true, lower, upper) >= 0.85


def test_fault_injection_variants():
    values = np.full(20, 20.0)
    assert np.isnan(inject_fault(values, "dropout", 3, 2)[3:5]).all()
    assert inject_fault(values, "spike", 3, 1, 5.0)[3] == 25.0
    assert inject_fault(values, "stuck", 3, 3)[3:6].tolist() == [20.0, 20.0, 20.0]


def test_fault_detector_persists_fault():
    values = np.full(20, 20.0)
    values[5:10] = np.nan
    timestamps = pd.date_range("2026-01-01", periods=20, freq="1s", tz="UTC")
    result = detect_faults(
        values,
        timestamps,
        np.ones(20),
        config=FaultConfig(persistence_count=2, score_threshold=100.0),
    )
    assert result["persistent_fault"][6]
    assert "FAULT" in result["status"]
