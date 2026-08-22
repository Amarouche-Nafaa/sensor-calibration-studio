"""Export an interactive HTML calibration explorer from a predictions CSV.

Usage:
    python scripts/export_interactive_plot.py \
        --predictions experiment_real_data/08_predictions/ex_real_033_predictions.csv \
        --output experiment_real_data/08_predictions/ex_real_033_explorer.html

Produces a self-contained HTML file (no internet needed) with:
  - scroll-to-zoom / drag-to-pan timeline
  - per-point hover tooltips
  - status-colored calibrated trace (VALID green / DEGRADED orange / FAULT red)
  - toggleable series (reference, cheap, calibrated, interval band)
Downsampling keeps the file small: points are min/max-paired per pixel bucket
so peaks and valleys survive at every zoom level.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

TEMPLATE = Path(__file__).parent / "plot_template.html"


def _decimate(frame: pd.DataFrame, max_points: int = 4000) -> pd.DataFrame:
    if len(frame) <= max_points:
        return frame
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    bucket = len(frame) // (max_points // 2)
    parts = []
    for start in range(0, len(frame), bucket):
        chunk = frame.iloc[start : start + bucket]
        if chunk.empty:
            continue
        # keep extremes so spikes never disappear when zoomed out
        parts.append(chunk.loc[[chunk.error_c.abs().idxmin(), chunk.error_c.abs().idxmax()]])
    out = pd.concat(parts).drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    return out


def export(predictions: str | Path, output: str | Path) -> None:
    frame = pd.read_csv(predictions)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, format="mixed")
    keep = [
        "timestamp",
        "group",
        "reference_temperature_c",
        "cheap_temperature_c",
        "corrected_temperature_c",
        "lower_95_c",
        "upper_95_c",
        "status",
    ]
    frame = frame[keep].copy()
    frame["error_c"] = frame["corrected_temperature_c"] - frame["reference_temperature_c"]
    series = []
    for group_name, group in frame.groupby("group", sort=False):
        g = _decimate(group)
        series.append(
            {
                "name": str(group_name),
                "t": [int(t.value // 10**6) for t in g["timestamp"]],
                "ref": [None if pd.isna(v) else round(float(v), 3) for v in g["reference_temperature_c"]],
                "cheap": [None if pd.isna(v) else round(float(v), 3) for v in g["cheap_temperature_c"]],
                "cal": [None if pd.isna(v) else round(float(v), 3) for v in g["corrected_temperature_c"]],
                "lo": [None if pd.isna(v) else round(float(v), 3) for v in g["lower_95_c"]],
                "hi": [None if pd.isna(v) else round(float(v), 3) for v in g["upper_95_c"]],
                "status": list(g["status"].astype(str)),
            }
        )
    template = TEMPLATE.read_text(encoding="utf-8")
    html = template.replace(
        "/*__DATA__*/", f"const SERIES = {json.dumps(series, separators=(',', ':'))};"
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    print(f"Wrote interactive explorer: {output} ({output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    export(args.predictions, args.output)
