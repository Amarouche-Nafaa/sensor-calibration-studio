"""Local filesystem runner used by the GitHub-distributed calibration studio."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from temperature_calibration.deployment import DeployableScalarModel
from temperature_calibration.generic_pipeline import (
    GenericCalibrationResult,
    run_scalar_calibration,
)
from temperature_calibration.measurement import ColumnMapping, MeasurementSpec
from temperature_calibration.preprocessing.splits import save_manifest
from temperature_calibration.quality import profile_calibration_data
from temperature_calibration.visualization import write_interactive_reports


def run_and_save_local_job(
    frame: pd.DataFrame,
    mapping: ColumnMapping,
    spec: MeasurementSpec,
    output_dir: str | Path,
    *,
    baseline_name: str = "static_affine",
    fractions: dict[str, float] | None = None,
    seed: int = 42,
    source_name: str | None = None,
    execution_settings: dict[str, Any] | None = None,
) -> tuple[GenericCalibrationResult, dict[str, Path]]:
    """Run a generic job and write all reproducibility artifacts locally."""

    resolved_fractions = fractions or (
        {"train": 0.7, "validation": 0.15, "calibration": 0.15, "test": 0.0}
        if spec.held_out_entity is not None
        else {"train": 0.7, "validation": 0.1, "calibration": 0.1, "test": 0.1}
    )
    profile = profile_calibration_data(frame, mapping)
    result = run_scalar_calibration(
        frame,
        mapping,
        spec,
        baseline_name=baseline_name,
        fractions=resolved_fractions,
        seed=seed,
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "predictions": output / "calibrated_predictions.csv",
        "metrics": output / "metrics.json",
        "manifest": output / "split_manifest.json",
        "config": output / "job_config.yaml",
        "model": output / "deployable_scalar_model.json",
        "quality": output / "data_quality_profile.json",
        "provenance": output / "input_provenance.json",
        "model_card": output / "MODEL_CARD.md",
    }
    result.predictions.to_csv(paths["predictions"], index=False)
    save_manifest(result.manifest, paths["manifest"])
    metric_payload: dict[str, Any] = {
        "metrics": result.metrics,
        "support": result.support,
        "lifecycle": result.lifecycle,
        "modality_diagnostics": result.modality_diagnostics,
        "validation": asdict(result.validation),
    }
    paths["metrics"].write_text(json.dumps(metric_payload, indent=2, default=str), encoding="utf-8")
    paths["quality"].write_text(json.dumps(profile.as_dict(), indent=2), encoding="utf-8")
    digest = hashlib.sha256()
    digest.update("|".join(frame.columns).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    frame_fingerprint = digest.hexdigest()
    paths["provenance"].write_text(
        json.dumps(
            {
                "source_name": source_name,
                "rows": len(frame),
                "columns": list(frame.columns),
                "normalized_frame_sha256": frame_fingerprint,
                "all_artifacts_local": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    config_payload = {
        "measurement": asdict(spec),
        "columns": asdict(mapping),
        "baseline": baseline_name,
        "fractions": resolved_fractions,
        "seed": seed,
        "execution_settings": execution_settings or {},
    }
    paths["config"].write_text(yaml.safe_dump(config_payload, sort_keys=False), encoding="utf-8")
    model = DeployableScalarModel.from_training(
        spec,
        mapping,
        baseline_name,
        result.baseline,
        result.support,
    )
    model.save(paths["model"])
    paths["model_card"].write_text(
        "\n".join(
            [
                "# Local Scalar Calibration Model Card",
                "",
                f"- **Measurement:** {spec.display_name}",
                f"- **Input unit:** {spec.value_unit}",
                f"- **Output unit:** {spec.reference_unit}",
                f"- **Baseline:** {baseline_name}",
                f"- **Expected raw input column:** `{mapping.cheap_value}`",
                f"- **Expected context columns:** {', '.join(mapping.context_columns) or 'None'}",
                f"- **Training support:** {model.training_support['cheap_min']:.6g} to {model.training_support['cheap_max']:.6g} {spec.value_unit}",
                f"- **Compatibility signature:** `{model.compatibility_signature}`",
                "",
                "## Intended use",
                "Apply this package only to the same measurand, explicit input unit, and compatible low-cost sensor measurement semantics. The inference command validates the selected input unit and expected context fields and marks observations outside training support as strict OOD.",
                "",
                "## Limitations",
                "This local scalar package is a statistical correction artifact, not a certificate of metrological traceability, regulatory compliance, safety, or fitness for every deployment. Revalidate after sensor replacement, material aging, maintenance, site change, or a meaningful change in the operating distribution.",
            ]
        ),
        encoding="utf-8",
    )
    paths.update(write_interactive_reports(result.predictions, mapping, spec, output))
    return result, paths
