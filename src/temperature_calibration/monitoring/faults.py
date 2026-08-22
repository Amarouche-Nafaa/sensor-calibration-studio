from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

Status = Literal["VALID", "DEGRADED", "FAULT", "OUT_OF_DISTRIBUTION"]


@dataclass
class FaultConfig:
    range_min_c: float = -80.0
    range_max_c: float = 180.0
    max_rate_c_per_second: float = 20.0
    max_missing_seconds: float = 10.0
    uncertainty_z_limit: float = 4.0
    score_threshold: float = 0.99
    persistence_count: int = 3
    score_window: int = 5


def robust_z(values: np.ndarray, center: float | None = None, scale: float | None = None) -> np.ndarray:
    values = np.asarray(values, float)
    center = float(np.nanmedian(values)) if center is None else center
    if scale is None:
        mad = np.nanmedian(np.abs(values - center))
        scale = max(1.4826 * mad, 1e-6)
    return (values - center) / max(scale, 1e-6)


def nominal_score_threshold(scores: np.ndarray, quantile: float = 0.999) -> float:
    scores = np.asarray(scores, float)
    scores = scores[np.isfinite(scores)]
    if not len(scores):
        raise ValueError("No finite nominal scores")
    return float(np.quantile(scores, quantile, method="higher"))


def sequence_reconstruction_score(values: np.ndarray, window: int = 5) -> np.ndarray:
    values = np.asarray(values, float)
    if window < 2:
        return np.zeros_like(values)
    score = np.zeros(len(values), dtype=float)
    for i in range(len(values)):
        start = max(0, i - window + 1)
        segment = values[start : i + 1]
        if len(segment) < 2:
            continue
        baseline = np.median(segment[:-1])
        score[i] = abs(segment[-1] - baseline)
    return score


def detect_faults(
    cheap: np.ndarray,
    timestamps: np.ndarray | pd.Series,
    predicted_scale: np.ndarray,
    predictive_score: np.ndarray | None = None,
    config: FaultConfig | None = None,
) -> dict[str, np.ndarray]:
    config = config or FaultConfig()
    cheap = np.asarray(cheap, float)
    timestamps = pd.to_datetime(timestamps, utc=True)
    scale = np.asarray(predicted_scale, float)
    if not (len(cheap) == len(timestamps) == len(scale)):
        raise ValueError("cheap, timestamps, and predicted_scale must have equal length")
    dt = np.diff(timestamps.view("int64") / 1e9, prepend=timestamps.view("int64")[0] / 1e9)
    dt[0] = np.nanmedian(dt[1:]) if len(dt) > 1 else 1.0
    dt = np.maximum(dt, 1e-6)
    rate = np.gradient(cheap) / dt if len(cheap) >= 2 else np.zeros_like(cheap)
    finite = np.isfinite(cheap)
    range_bad = (~finite) | (cheap < config.range_min_c) | (cheap > config.range_max_c)
    rate_bad = np.abs(rate) > config.max_rate_c_per_second
    score = sequence_reconstruction_score(cheap, config.score_window)
    if predictive_score is not None:
        score = np.maximum(score, np.asarray(predictive_score, float))
    score_bad = score > config.score_threshold
    uncertainty_bad = ~np.isfinite(scale) | (np.abs(robust_z(scale)) > config.uncertainty_z_limit)
    raw_bad = range_bad | rate_bad
    evidence = raw_bad | score_bad | uncertainty_bad
    persistent = np.zeros(len(evidence), dtype=bool)
    count = 0
    for i, value in enumerate(evidence):
        count = count + 1 if value else 0
        persistent[i] = count >= config.persistence_count
    status = np.full(len(evidence), "VALID", dtype=object)
    status[uncertainty_bad & ~persistent] = "DEGRADED"
    status[score_bad & ~persistent] = "DEGRADED"
    status[persistent] = "FAULT"
    return {
        "rate_c_per_second": rate,
        "sequence_score": score,
        "range_bad": range_bad,
        "rate_bad": rate_bad,
        "score_bad": score_bad,
        "uncertainty_bad": uncertainty_bad,
        "persistent_fault": persistent,
        "status": status,
    }


def inject_fault(values: np.ndarray, kind: str, start: int, length: int, magnitude: float = 1.0) -> np.ndarray:
    out = np.asarray(values, float).copy()
    end = min(len(out), start + length)
    if start < 0 or start >= len(out):
        raise ValueError("start is outside values")
    if kind == "spike":
        out[start:end] += magnitude
    elif kind == "dropout":
        out[start:end] = np.nan
    elif kind == "stuck":
        out[start:end] = out[start]
    elif kind == "drift":
        out[start:end] += np.linspace(0.0, magnitude, end - start)
    elif kind == "scale":
        out[start:end] *= magnitude
    else:
        raise ValueError(f"Unknown fault kind: {kind}")
    return out
