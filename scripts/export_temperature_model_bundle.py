"""Export the existing full temperature model plus its inference dependencies.

This creates a local portable bundle from a completed temperature experiment.
It does not alter the established training or real-data pipeline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_required(source: Path, target_dir: Path, label: str) -> dict[str, str]:
    if not source.exists():
        raise FileNotFoundError(f"Required {label} artifact is missing: {source}")
    target = target_dir / source.name
    shutil.copy2(source, target)
    return {label: target.name, f"{label}_sha256": sha256(target)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a portable full temperature calibration model bundle")
    parser.add_argument("--model-dir", required=True, help="Completed model directory containing best.pt and model_config.json")
    parser.add_argument("--dataset-dir", required=True, help="Dataset _files directory containing fitted preprocessing artifacts")
    parser.add_argument("--monitor-dir", required=True, help="Completed monitor directory containing conformal.json and monitor.json")
    parser.add_argument("--config", required=True, help="The exact YAML configuration used by the experiment")
    parser.add_argument("--split-manifest", required=True, help="The experiment split_manifest.json")
    parser.add_argument("--output", required=True, help="New local output directory for the deployment bundle")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    dataset_dir = Path(args.dataset_dir)
    monitor_dir = Path(args.monitor_dir)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    artifacts: dict[str, str] = {}
    artifacts.update(copy_required(model_dir / "best.pt", output, "model_checkpoint"))
    artifacts.update(copy_required(model_dir / "model_config.json", output, "model_config"))
    artifacts.update(copy_required(dataset_dir / "feature_transformer.joblib", output, "feature_transformer"))
    artifacts.update(copy_required(dataset_dir / "state_space.joblib", output, "state_space"))
    artifacts.update(copy_required(monitor_dir / "conformal.json", output, "conformal_interval"))
    artifacts.update(copy_required(monitor_dir / "monitor.json", output, "monitor_config"))
    artifacts.update(copy_required(Path(args.config), output, "training_config"))
    artifacts.update(copy_required(Path(args.split_manifest), output, "split_manifest"))

    manifest = {
        "bundle_version": "1.0",
        "measurement_type": "temperature",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "artifacts": artifacts,
        "inference_contract": {
            "required_source_schema": "The same model-ready temperature schema and causal preprocessing configuration used by the source experiment.",
            "reference_required_for_deployment": False,
            "deployment_note": "Use the paired preprocessing and inference workflow from this repository. This bundle is not interchangeable with the scalar JSON packages used by the generic local studio.",
        },
    }
    (output / "temperature_bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output / "MODEL_CARD.md").write_text(
        """# Full Temperature TCN/Thermal Deployment Bundle

This local bundle contains the trained checkpoint, architecture configuration, fitted feature transformer, fitted state-space artifact, conformal interval, monitor configuration, training configuration, and split manifest required to reproduce the temperature model’s inference assumptions.

It must be used only with compatible causal temperature preprocessing. It does not certify the model for a different sensor pair, site, season, reference instrument, temperature range, or safety-critical decision without validation.

For the local scalar workflow and a CSV-only deployable model, use `deployable_scalar_model.json` created by the Local Calibration Studio.
""",
        encoding="utf-8",
    )
    print(f"Wrote portable temperature deployment bundle to {output}")


if __name__ == "__main__":
    main()
