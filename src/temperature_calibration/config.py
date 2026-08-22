from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    return config


def get(config: dict[str, Any], dotted: str, default: Any = None) -> Any:
    value: Any = config
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return default
        value = value[part]
    return value


def ensure_dirs(config: dict[str, Any], root: str | Path = ".") -> None:
    root = Path(root)
    for key in ("raw_dir", "interim_dir", "processed_dir", "artifact_dir"):
        path = get(config, f"paths.{key}")
        if path:
            (root / path).mkdir(parents=True, exist_ok=True)
