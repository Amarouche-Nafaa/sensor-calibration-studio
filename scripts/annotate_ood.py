from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from support_diagnostics import load_partition, score_windows


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(v) for v in value.tolist()]
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _finite(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce")


def _group_metrics(frame: pd.DataFrame, mask: pd.Series) -> dict[str, Any]:
    subset = frame.loc[mask]
    if subset.empty or "reference_temperature_c" not in subset:
        return {"n": int(len(subset))}
    reference = _finite(subset["reference_temperature_c"])
    prediction = _finite(subset["corrected_temperature_c"])
    valid = reference.notna() & prediction.notna()
    if not valid.any():
        return {"n": int(len(subset)), "n_valid_reference_labels": 0}
    error = prediction[valid] - reference[valid]
    return {
        "n": int(len(subset)),
        "n_valid_reference_labels": int(valid.sum()),
        "mae_c": float(error.abs().mean()),
        "rmse_c": float(np.sqrt(np.mean(np.square(error.to_numpy(float))))),
        "bias_c": float(error.mean()),
    }


def annotate(
    windows_path: Path,
    profile_path: Path,
    predictions_path: Path,
    metrics_path: Path,
) -> None:
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    windows = load_partition(windows_path)
    flags = score_windows(windows["x"], profile)
    timestamps = pd.to_datetime(windows["timestamps"], utc=True)
    groups = windows.get("groups", np.full(len(timestamps), ""))
    support = pd.DataFrame(
        {
            "timestamp": timestamps,
            "group": np.asarray(groups).astype(str),
            "_ood_flag": flags["ood_flag"].astype(bool),
            "_ood_status": flags["ood_status"].astype(str),
            "_strict_ood_flag": flags["strict_ood_flag"].astype(bool),
            "_tail_ood_flag": flags["tail_ood_flag"].astype(bool),
            "_ood_feature_count": flags["ood_feature_count"].astype(int),
            "_ood_tail_scalar_fraction": flags["ood_tail_scalar_fraction"].astype(float),
            "_finite_scalar_count": flags["finite_scalar_count"].astype(int),
        }
    )
    predictions = pd.read_csv(predictions_path)
    if "timestamp" not in predictions.columns or "group" not in predictions.columns:
        raise ValueError("Prediction CSV must contain timestamp and group columns")
    predictions["timestamp"] = pd.to_datetime(predictions["timestamp"], utc=True)
    predictions["group"] = predictions["group"].astype(str)
    if support.duplicated(["timestamp", "group"]).any():
        raise ValueError("Test windows contain duplicate timestamp/group keys")
    if predictions.duplicated(["timestamp", "group"]).any():
        raise ValueError("Prediction CSV contains duplicate timestamp/group keys")

    merged = predictions.merge(
        support,
        on=["timestamp", "group"],
        how="left",
        validate="one_to_one",
        sort=False,
    )
    if merged["_ood_flag"].isna().any():
        missing = int(merged["_ood_flag"].isna().sum())
        raise ValueError(f"Could not match {missing} prediction rows to test windows")
    rename = {
        "_ood_flag": "ood_flag",
        "_ood_status": "ood_status",
        "_strict_ood_flag": "strict_ood_flag",
        "_tail_ood_flag": "tail_ood_flag",
        "_ood_feature_count": "ood_feature_count",
        "_ood_tail_scalar_fraction": "ood_tail_scalar_fraction",
        "_finite_scalar_count": "finite_scalar_count",
    }
    merged = merged.rename(columns=rename)

    if "reference_temperature_c" in merged.columns:
        reference = _finite(merged["reference_temperature_c"])
        target = profile.get("target", {})
        if target.get("min") is not None and target.get("max") is not None:
            merged["target_outside_training_min_max_flag"] = reference.notna() & (
                (reference < float(target["min"])) | (reference > float(target["max"]))
            )
        else:
            merged["target_outside_training_min_max_flag"] = False
        if target.get("q01") is not None and target.get("q99") is not None:
            merged["target_outside_training_q01_q99_flag"] = reference.notna() & (
                (reference < float(target["q01"])) | (reference > float(target["q99"]))
            )
        else:
            merged["target_outside_training_q01_q99_flag"] = False

    predictions_path.write_text(merged.to_csv(index=False), encoding="utf-8")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    ood = merged["ood_flag"].astype(bool)
    strict = merged["strict_ood_flag"].astype(bool)
    tail = merged["tail_ood_flag"].astype(bool)
    metrics["training_support_diagnostics"] = {
        "profile_path": str(profile_path),
        "n_prediction_rows": int(len(merged)),
        "feature_ood_count": int(ood.sum()),
        "feature_ood_fraction": float(ood.mean()) if len(merged) else 0.0,
        "strict_ood_count": int(strict.sum()),
        "strict_ood_fraction": float(strict.mean()) if len(merged) else 0.0,
        "tail_ood_count": int(tail.sum()),
        "tail_ood_fraction": float(tail.mean()) if len(merged) else 0.0,
        "ood_status_counts": {str(k): int(v) for k, v in merged["ood_status"].value_counts().items()},
        "prediction_effect": "diagnostic columns only; model prediction and existing monitoring status are unchanged",
        "by_ood_status": {
            str(status): _group_metrics(merged, merged["ood_status"] == status)
            for status in sorted(merged["ood_status"].unique())
        },
    }
    if "target_outside_training_min_max_flag" in merged.columns:
        metrics["training_support_diagnostics"]["target_outside_training_min_max_count"] = int(
            merged["target_outside_training_min_max_flag"].sum()
        )
        metrics["training_support_diagnostics"]["target_outside_training_q01_q99_count"] = int(
            merged["target_outside_training_q01_q99_flag"].sum()
        )
    metrics_path.write_text(json.dumps(_json_safe(metrics), indent=2), encoding="utf-8")
    print(f"Annotated {len(merged):,} predictions with training-support/OOD flags")
    print(f"Feature OOD: {int(ood.sum())}/{len(merged)} ({float(ood.mean()) if len(merged) else 0.0:.4f})")
    print(f"Updated {predictions_path}")
    print(f"Updated {metrics_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Annotate prediction outputs with training-support/OOD flags")
    parser.add_argument("--windows", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--metrics", required=True)
    args = parser.parse_args()
    annotate(Path(args.windows), Path(args.profile), Path(args.predictions), Path(args.metrics))


if __name__ == "__main__":
    main()
