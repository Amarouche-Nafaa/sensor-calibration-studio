"""Standalone interactive local calibration diagnostics, one chart per HTML file."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from temperature_calibration.measurement import ColumnMapping, MeasurementSpec

REPORT_FILENAMES = {
    "time_series": "interactive_time_series.html",
    "residuals": "interactive_residuals_over_time.html",
    "absolute_error": "interactive_absolute_error_distribution.html",
    "support": "interactive_training_support.html",
}


def _plotly() -> tuple[object, object]:
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as error:
        raise RuntimeError(
            "Plotly is required for local calibration diagnostics. Reinstall with `pip install -e .`."
        ) from error
    return go, make_subplots


def _prepared_data(
    predictions: pd.DataFrame,
    mapping: ColumnMapping,
) -> tuple[pd.DataFrame, pd.Series, str, list[str]]:
    data = predictions.sort_values(mapping.timestamp).copy()
    timestamp = pd.to_datetime(data[mapping.timestamp], utc=True, errors="coerce")
    group_column = mapping.pair_id or mapping.run_id
    hover_columns = [
        column
        for column in (mapping.run_id, mapping.pair_id, mapping.site_id, mapping.condition_id)
        if column
    ]
    return data, timestamp, group_column, hover_columns


def _apply_layout(figure: object, title: str) -> None:
    figure.update_layout(
        title=title,
        template="plotly_white",
        height=680,
        hovermode="closest",
        margin={"l": 65, "r": 30, "t": 75, "b": 65},
    )


def build_interactive_figures(
    predictions: pd.DataFrame,
    mapping: ColumnMapping,
    spec: MeasurementSpec,
) -> dict[str, object]:
    """Build four independently zoomable, pannable, and hoverable diagnostics."""

    go, _ = _plotly()
    data, timestamp, group_column, hover_columns = _prepared_data(predictions, mapping)
    customdata = data[hover_columns].astype(str).to_numpy() if hover_columns else None
    hover_details = "<br>".join(
        f"{column}: %{{customdata[{index}]}}" for index, column in enumerate(hover_columns)
    )
    palette = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#a6761d", "#666666"]

    time_series = go.Figure()
    for color_index, (group, subset) in enumerate(data.assign(__timestamp=timestamp).groupby(group_column, dropna=False)):
        indices = subset.index
        color = palette[color_index % len(palette)]
        group_customdata = customdata[data.index.get_indexer(indices)] if customdata is not None else None
        suffix = f"<br>{hover_details}" if hover_details else ""
        time_series.add_trace(
            go.Scatter(
                x=subset["__timestamp"], y=subset[mapping.cheap_value], mode="lines",
                name=f"Cheap · {group}", legendgroup=str(group),
                line={"dash": "dot", "color": color}, customdata=group_customdata,
                hovertemplate=f"Cheap: %{{y:.4f}} {spec.value_unit}{suffix}<extra></extra>",
            )
        )
        time_series.add_trace(
            go.Scatter(
                x=subset["__timestamp"], y=subset[mapping.reference_value], mode="lines",
                name=f"Reference · {group}", legendgroup=str(group),
                line={"width": 2, "color": color}, customdata=group_customdata,
                hovertemplate=f"Reference: %{{y:.4f}} {spec.reference_unit}{suffix}<extra></extra>",
            )
        )
        time_series.add_trace(
            go.Scatter(
                x=subset["__timestamp"], y=subset["calibrated_value"], mode="lines",
                name=f"Calibrated · {group}", legendgroup=str(group),
                line={"width": 3, "dash": "dash", "color": color}, customdata=group_customdata,
                hovertemplate=f"Calibrated: %{{y:.4f}} {spec.reference_unit}{suffix}<extra></extra>",
            )
        )
    _apply_layout(time_series, f"{spec.display_name} — calibration time series")
    time_series.update_layout(legend={"groupclick": "togglegroup"})
    time_series.update_xaxes(title_text="Time (UTC)")
    time_series.update_yaxes(title_text=f"Value ({spec.reference_unit})")

    residuals = go.Figure()
    residuals.add_trace(
        go.Scatter(
            x=timestamp, y=data["residual"], mode="markers", name="Residual",
            marker={"color": "#d0604c", "size": 6},
            hovertemplate=f"Time: %{{x}}<br>Residual: %{{y:.4f}} {spec.reference_unit}<extra></extra>",
        )
    )
    residuals.add_hline(y=0, line_dash="dash", line_color="#6c756f")
    _apply_layout(residuals, f"{spec.display_name} — residual over time")
    residuals.update_xaxes(title_text="Time (UTC)")
    residuals.update_yaxes(title_text=f"Calibrated − reference ({spec.reference_unit})")

    absolute_error = go.Figure()
    absolute_error.add_trace(
        go.Histogram(
            x=data["residual"].abs(), name="Absolute error", marker={"color": "#a1c181"},
            hovertemplate=f"Absolute error: %{{x:.4f}} {spec.reference_unit}<br>Count: %{{y}}<extra></extra>",
        )
    )
    _apply_layout(absolute_error, f"{spec.display_name} — absolute-error distribution")
    absolute_error.update_xaxes(title_text=f"Absolute error ({spec.reference_unit})")
    absolute_error.update_yaxes(title_text="Count")

    support = go.Figure()
    support.add_trace(
        go.Scatter(
            x=data[mapping.cheap_value], y=data["calibrated_value"], mode="markers", name="Calibrated support",
            marker={"color": data["strict_ood"].map({True: "#d0604c", False: "#3d8b69"}), "size": 7},
            customdata=data["strict_ood"].map({True: "Outside training support", False: "Within training support"}),
            hovertemplate=(
                f"Cheap: %{{x:.4f}} {spec.value_unit}<br>Calibrated: %{{y:.4f}} {spec.reference_unit}"
                "<br>Support: %{customdata}<extra></extra>"
            ),
        )
    )
    _apply_layout(support, f"{spec.display_name} — training-support view")
    support.update_xaxes(title_text=f"Cheap value ({spec.value_unit})")
    support.update_yaxes(title_text=f"Calibrated value ({spec.reference_unit})")

    return {
        "time_series": time_series,
        "residuals": residuals,
        "absolute_error": absolute_error,
        "support": support,
    }


def write_interactive_reports(
    predictions: pd.DataFrame,
    mapping: ColumnMapping,
    spec: MeasurementSpec,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Write four offline-friendly, fully interactive Plotly diagnostic HTML files."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    reports: dict[str, Path] = {}
    for name, figure in build_interactive_figures(predictions, mapping, spec).items():
        path = destination / REPORT_FILENAMES[name]
        figure.write_html(path, include_plotlyjs=True, full_html=True)
        reports[f"report_{name}"] = path
    return reports
