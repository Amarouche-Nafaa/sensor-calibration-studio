"""Local results discovery for reproducible calibration job folders."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True)
class LocalJobRecord:
    folder: Path
    modified_at: datetime
    artifacts: tuple[str, ...]

    @property
    def label(self) -> str:
        return f"{self.folder.name} · {self.modified_at:%Y-%m-%d %H:%M} · {len(self.artifacts)} artifacts"

    def path_for(self, name: str) -> Path:
        return self.folder / name


def discover_local_jobs(root: str | Path) -> list[LocalJobRecord]:
    """Find job folders by their required metrics artifact, newest first."""

    base = Path(root).expanduser()
    if not base.exists() or not base.is_dir():
        return []
    jobs: list[LocalJobRecord] = []
    for metrics_file in base.rglob("metrics.json"):
        folder = metrics_file.parent
        artifacts = tuple(sorted(path.name for path in folder.iterdir() if path.is_file()))
        jobs.append(
            LocalJobRecord(
                folder=folder,
                modified_at=datetime.fromtimestamp(metrics_file.stat().st_mtime, tz=UTC),
                artifacts=artifacts,
            )
        )
    return sorted(jobs, key=lambda job: job.modified_at, reverse=True)
