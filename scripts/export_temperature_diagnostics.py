"""Write four standalone interactive diagnostics from full-temperature predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPORT_FILENAMES = {
    "time_series": "interactive_time_series.html",
    "residuals": "interactive_residuals_over_time.html",
    "absolute_error": "interactive_absolute_error_distribution.html",
    "support": "interactive_training_support.html",
}


def _plotly() -> object:
    try:
        import plotly.graph_objects as go
    except ImportError as error:
        raise RuntimeError("Plotly is required for interactive temperature diagnostics.") from error
    return go


def _layout(figure: object, title: str, x_title: str, y_title: str) -> None:
    figure.update_layout(
        title=title,
        template="plotly_white",
        height=680,
        hovermode="closest",
        margin={"l": 70, "r": 30, "t": 75, "b": 65},
    )
    figure.update_xaxes(title_text=x_title)
    figure.update_yaxes(title_text=y_title)


def build_temperature_figures(predictions: pd.DataFrame) -> dict[str, object]:
    """Create independently interactive charts for a completed TCN/thermal run."""

    required = {
        "timestamp",
        "group",
        "cheap_temperature_c",
        "reference_temperature_c",
        "corrected_temperature_c",
        "lower_95_c",
        "upper_95_c",
        "status",
    }
    missing = sorted(required.difference(predictions.columns))
    if missing:
        raise ValueError(f"Prediction CSV is missing required columns: {', '.join(missing)}")

    go = _plotly()
    data = predictions.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True, errors="coerce")
    data["residual_c"] = data["corrected_temperature_c"] - data["reference_temperature_c"]
    data["absolute_error_c"] = data["residual_c"].abs()
    data = data.sort_values(["group", "timestamp"])
    palette = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#a6761d", "#666666"]

    time_series = go.Figure()
    for index, (group, subset) in enumerate(data.groupby("group", sort=False, dropna=False)):
        color = palette[index % len(palette)]
        hover = "Group: %{customdata[0]}<br>Status: %{customdata[1]}<extra></extra>"
        customdata = subset[["group", "status"]].astype(str).to_numpy()
        time_series.add_trace(
            go.Scatter(
                x=subset["timestamp"], y=subset["cheap_temperature_c"], mode="lines",
                name=f"Low-cost · {group}", legendgroup=str(group),
                line={"dash": "dot", "color": color}, customdata=customdata,
                hovertemplate="Low-cost: %{y:.4f} °C<br>" + hover,
            )
        )
        time_series.add_trace(
            go.Scatter(
                x=subset["timestamp"], y=subset["reference_temperature_c"], mode="lines",
                name=f"Reference · {group}", legendgroup=str(group),
                line={"width": 2, "color": color}, customdata=customdata,
                hovertemplate="Reference: %{y:.4f} °C<br>" + hover,
            )
        )
        time_series.add_trace(
            go.Scatter(
                x=subset["timestamp"], y=subset["corrected_temperature_c"], mode="lines",
                name=f"Calibrated · {group}", legendgroup=str(group),
                line={"width": 3, "dash": "dash", "color": color}, customdata=customdata,
                hovertemplate="Calibrated: %{y:.4f} °C<br>" + hover,
            )
        )
    _layout(time_series, "Temperature calibration — time series", "Time (UTC)", "Temperature (°C)")
    time_series.update_layout(legend={"groupclick": "togglegroup"})

    residuals = go.Figure(
        go.Scatter(
            x=data["timestamp"], y=data["residual_c"], mode="markers", name="Residual",
            marker={"color": "#d0604c", "size": 6}, customdata=data[["group", "status"]].astype(str).to_numpy(),
            hovertemplate="Residual: %{y:.4f} °C<br>Group: %{customdata[0]}<br>Status: %{customdata[1]}<extra></extra>",
        )
    )
    residuals.add_hline(y=0, line_dash="dash", line_color="#6c756f")
    _layout(residuals, "Temperature calibration — residual over time", "Time (UTC)", "Calibrated − reference (°C)")

    absolute_error = go.Figure(
        go.Histogram(
            x=data["absolute_error_c"], name="Absolute error", marker={"color": "#a1c181"},
            hovertemplate="Absolute error: %{x:.4f} °C<br>Count: %{y}<extra></extra>",
        )
    )
    _layout(absolute_error, "Temperature calibration — absolute-error distribution", "Absolute error (°C)", "Count")

    support_column = "strict_ood_flag" if "strict_ood_flag" in data else "ood_flag" if "ood_flag" in data else None
    support_state = data[support_column].astype(bool) if support_column else pd.Series(False, index=data.index)
    support_label = support_state.map({True: "Outside training support", False: "Within training support"})
    support = go.Figure(
        go.Scatter(
            x=data["cheap_temperature_c"], y=data["corrected_temperature_c"], mode="markers", name="Calibration support",
            marker={"color": support_state.map({True: "#d0604c", False: "#3d8b69"}), "size": 7},
            customdata=pd.DataFrame({"support": support_label, "group": data["group"].astype(str)}).to_numpy(),
            hovertemplate="Low-cost: %{x:.4f} °C<br>Calibrated: %{y:.4f} °C<br>Support: %{customdata[0]}<br>Group: %{customdata[1]}<extra></extra>",
        )
    )
    _layout(support, "Temperature calibration — training-support view", "Low-cost temperature (°C)", "Calibrated temperature (°C)")

    return {
        "time_series": time_series,
        "residuals": residuals,
        "absolute_error": absolute_error,
        "support": support,
    }


def write_temperature_reports(predictions: str | Path, output_dir: str | Path) -> dict[str, Path]:
    """Write four self-contained HTML files for a full-temperature prediction CSV."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    figures = build_temperature_figures(pd.read_csv(predictions))
    paths: dict[str, Path] = {}
    for name, figure in figures.items():
        path = destination / REPORT_FILENAMES[name]
        figure.write_html(path, include_plotlyjs=True, full_html=True)
        paths[name] = path
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Export four standalone full-temperature interactive diagnostics")
    parser.add_argument("--predictions", required=True, help="Full-temperature prediction CSV")
    parser.add_argument("--output-dir", required=True, help="Directory for the four HTML reports")
    args = parser.parse_args()
    paths = write_temperature_reports(args.predictions, args.output_dir)
    for name, path in paths.items():
        print(f"Wrote {name} diagnostic: {path}")


if __name__ == "__main__":
    main()
