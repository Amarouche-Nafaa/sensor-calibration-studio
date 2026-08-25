"""Local-first graphical interface for reproducible sensor calibration jobs.

Run with: python -m streamlit run app/calibration_studio.py
All data and artifacts remain on the current user's local filesystem.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from temperature_calibration.job_browser import discover_local_jobs
from temperature_calibration.local_runner import run_and_save_local_job
from temperature_calibration.local_temperature_job import (
    TemperaturePipelineRequest,
    launch_temperature_pipeline,
    stage_temperature_csv,
    studio_temperature_launch_log_path,
)
from temperature_calibration.measurement import MeasurementSpec
from temperature_calibration.quality import profile_calibration_data
from temperature_calibration.studio_contract import build_studio_mapping

MODALITIES = {
    "Temperature": {
        "type": "temperature",
        "units": ["degC", "degF", "K"],
        "description": "Offset, gain, response-lag, and thermal-state correction for paired temperature sensors.",
        "context": "Optional: ambient conditions, supply state, enclosure state",
        "cheap_suggestions": ("cheap_temperature_c", "cheap_temperature", "temperature"),
        "reference_suggestions": ("reference_temperature_c", "reference_temperature"),
    },
    "Relative humidity": {
        "type": "relative_humidity",
        "units": ["%RH"],
        "description": "Bounded relative-humidity calibration with saturation diagnostics and temperature dependence.",
        "context": "Recommended: temperature in degrees Celsius",
        "cheap_suggestions": ("cheap_relative_humidity", "cheap_rh", "humidity"),
        "reference_suggestions": ("reference_relative_humidity", "reference_rh"),
    },
    "Pressure": {
        "type": "pressure",
        "units": ["Pa", "hPa", "kPa", "bar", "psi"],
        "description": "Static or dynamic pressure calibration with explicit pressure semantics and hysteresis diagnostics.",
        "context": "Recommended: temperature, operating state, valve or pump state",
        "cheap_suggestions": ("cheap_pressure", "pressure"),
        "reference_suggestions": ("reference_pressure",),
    },
    "Gas concentration": {
        "type": "gas",
        "units": ["ppm", "ppb", "mg/m³", "µg/m³"],
        "description": "Species-specific gas calibration with sensing-principle and cross-sensitivity context.",
        "context": "Recommended: temperature, relative humidity, and operating/environmental channels",
        "cheap_suggestions": ("cheap_gas", "gas_concentration", "raw_concentration"),
        "reference_suggestions": ("reference_gas", "reference_concentration"),
    },
    "Custom scalar": {
        "type": "custom_scalar",
        "units": ["custom unit"],
        "description": "A continuous scalar measurement outside the built-in profiles. Define units, bounds, and reference method explicitly.",
        "context": "Map every channel that is physically relevant to the instrument",
        "cheap_suggestions": ("cheap_value", "raw_value"),
        "reference_suggestions": ("reference_value",),
    },
}


def suggested_index(columns: list[str], suggestions: tuple[str, ...]) -> int:
    lookup = {column.lower(): index for index, column in enumerate(columns, start=1)}
    for suggestion in suggestions:
        if suggestion.lower() in lookup:
            return lookup[suggestion.lower()]
    return 0


def choose_column(
    label: str,
    columns: list[str],
    *,
    help_text: str,
    key: str,
    suggestions: tuple[str, ...] = (),
) -> str | None:
    options = ["— Select a CSV column —", *columns]
    selected = st.selectbox(
        label,
        options,
        index=suggested_index(columns, suggestions),
        help=help_text,
        key=key,
    )
    return None if selected.startswith("—") else selected


def optional_float(label: str, help_text: str, default: float | None = None) -> float | None:
    raw_value = st.text_input(label, "" if default is None else str(default), help=help_text)
    if not raw_value.strip():
        return None
    try:
        return float(raw_value)
    except ValueError:
        st.error(f"{label} must be a numeric value.")
        return None


def render_dark_theme() -> None:
    st.markdown(
        """<style>
        :root { color-scheme: dark; }
        .stApp { background: #0b1017; color: #e6edf3; font-family: Inter, "Segoe UI", sans-serif; }
        [data-testid="stHeader"] { background: rgba(11,16,23,.94); }
        [data-testid="stSidebar"] { background: #101923; border-right: 1px solid #253343; }
        [data-testid="stSidebar"] * { color: #d9e2ec; }
        [data-testid="stSidebar"] .stRadio label { border-radius: 6px; padding: .38rem .5rem; }
        [data-testid="stSidebar"] .stRadio label:hover { background: #1b2937; }
        h1, h2, h3 { color: #f3f7fb !important; font-family: Inter, "Segoe UI", sans-serif !important; letter-spacing: -.02em; }
        h1 { font-size: 2rem !important; font-weight: 650 !important; }
        h2 { margin-top: 2rem !important; font-size: 1.2rem !important; border-bottom: 1px solid #253343; padding-bottom: .5rem; }
        p, li, [data-testid="stCaptionContainer"] { color: #a9b7c6 !important; }
        [data-testid="stFileUploader"], [data-testid="stExpander"], [data-testid="stVerticalBlockBorderWrapper"], .stAlert { background: #121b26 !important; border: 1px solid #253343 !important; border-radius: 7px !important; }
        [data-testid="stFileUploaderDropzone"] { background: #111a24 !important; border: 1px dashed #45627f !important; }
        [data-testid="stFileUploaderDropzone"] * { color: #d9e2ec !important; }
        label, [data-testid="stWidgetLabel"] p { color: #dce6f0 !important; font-weight: 600 !important; }
        input, textarea, [data-baseweb="select"] > div { background: #111a24 !important; border-color: #3a4d61 !important; color: #f2f6fb !important; }
        [data-baseweb="select"] span, [data-baseweb="select"] svg { color: #dbe7f3 !important; fill: #dbe7f3 !important; }
        [data-testid="stMetric"] { background: #111a24; border: 1px solid #253343; border-radius: 6px; padding: .75rem; }
        [data-testid="stMetricLabel"] { color: #9db0c3 !important; }
        [data-testid="stMetricValue"] { color: #e8f0f7 !important; }
        .stButton > button { background: #1f6feb; color: white; border: 1px solid #3d8bfd; border-radius: 5px; font-weight: 650; }
        .stButton > button:hover { background: #388bfd; border-color: #58a6ff; }
        .engineering-note { color: #8fa7bd; font-size: .88rem; border-left: 2px solid #3d8bfd; padding-left: .75rem; margin-bottom: 1rem; }
        .section-kicker { color: #69a7ff; font-size: .72rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; }
        </style>""",
        unsafe_allow_html=True,
    )


def render_saved_job_browser() -> None:
    st.divider()
    st.header("Browse saved local calibration jobs")
    job_root = st.text_input("Local results root", str(Path.cwd() / "local_calibration_outputs"))
    jobs = discover_local_jobs(job_root)
    if not Path(job_root).expanduser().exists():
        st.info("Choose the parent folder where local calibration job folders are stored.")
    elif not jobs:
        st.info("No saved local jobs were found under this folder yet.")
    else:
        chosen_job = st.selectbox("Saved calibration jobs", jobs, format_func=lambda job: job.label)
        st.caption(str(chosen_job.folder.resolve()))
        default_artifacts = [
            name
            for name in ["metrics.json", "job_config.yaml", "split_manifest.json", "MODEL_CARD.md"]
            if name in chosen_job.artifacts
        ]
        artifact_names = st.multiselect("Artifacts to inspect", chosen_job.artifacts, default=default_artifacts)
        for artifact_name in artifact_names:
            artifact = chosen_job.path_for(artifact_name)
            with st.expander(artifact_name, expanded=artifact_name in {"metrics.json", "MODEL_CARD.md"}):
                if artifact.suffix == ".json":
                    st.json(json.loads(artifact.read_text(encoding="utf-8")))
                elif artifact.suffix in {".yaml", ".yml", ".md"}:
                    st.code(artifact.read_text(encoding="utf-8"))
                elif artifact.suffix == ".html":
                    components.html(artifact.read_text(encoding="utf-8"), height=1000, scrolling=True)
                else:
                    st.caption(f"{artifact.stat().st_size:,} bytes")
                st.download_button(
                    f"Download {artifact_name}",
                    data=artifact.read_bytes(),
                    file_name=artifact_name,
                    key=f"download_{chosen_job.folder.name}_{artifact_name}",
                )


def render_integrated_temperature_workflow(source, mapping, held_out: str | None) -> None:
    """Run the established full temperature pipeline from the standard studio sequence."""

    st.header("5. Configure the full temperature model")
    st.caption("These settings are written to a derived local YAML and used by the full TCN/thermal pipeline when you run this job.")
    setup_a, setup_b, setup_c = st.columns(3)
    with setup_a:
        experiment_id = st.text_input("Experiment ID", "temperature_run_001", help="Reuse an ID only when you intend to replace that experiment's existing output.")
    with setup_b:
        config_path = st.text_input(
            "Base temperature configuration",
            "configs\\default.yaml",
            help="The source YAML is preserved; this studio writes a derived local override with your selected fields.",
        )
    with setup_c:
        nominal_sampling_seconds = st.number_input(
            "Nominal sampling interval (seconds)", min_value=0.001, max_value=86_400.0,
            value=60.0, step=1.0, help="Expected spacing between rows. This sets the full model's input and common sampling frequency.",
        )
    model_a, model_b, model_c, model_d = st.columns(4)
    with model_a:
        lookback_minutes = st.number_input(
            "Lookback window (minutes)", min_value=1.0, max_value=240.0, value=20.0, step=1.0,
            help="Past causal sensor history provided to the TCN for each prediction.",
        )
    with model_b:
        model_mode_label = st.selectbox(
            "Temperature model", ["Hybrid: thermal observer + TCN residual", "No physics: TCN only"],
            help="Hybrid is the default physical-plus-neural model. No physics is the TCN-only comparison.",
        )
    with model_c:
        epochs = st.number_input("Training epochs", min_value=1, max_value=1000, value=100, step=5)
    with model_d:
        ensemble_size = st.number_input("Ensemble members", min_value=1, max_value=10, value=3, step=1)
    learning_rate, random_seed = st.columns(2)
    with learning_rate:
        learning_rate_value = st.number_input(
            "Learning rate", min_value=0.00001, max_value=0.1, value=0.0005, step=0.0001, format="%.5f",
        )
    with random_seed:
        seed = st.number_input("Random seed", min_value=0, max_value=2_147_483_647, value=42, step=1)

    st.header("6. Development allocation — after the test unit is removed")
    st.caption("These allocations apply only to the remaining sensor units and must total exactly 100%.")
    allocation_a, allocation_b, allocation_c, allocation_total = st.columns(4)
    with allocation_a:
        train_fraction = st.number_input("Training allocation", min_value=0.05, max_value=0.90, value=0.70, step=0.05)
    with allocation_b:
        validation_fraction = st.number_input("Validation allocation", min_value=0.05, max_value=0.40, value=0.15, step=0.05)
    with allocation_c:
        calibration_fraction = st.number_input("Calibration allocation", min_value=0.05, max_value=0.40, value=0.15, step=0.05)
    development_total = train_fraction + validation_fraction + calibration_fraction
    with allocation_total:
        st.metric("Development total", f"{development_total:.0%}")
    if abs(development_total - 1.0) > 1e-9:
        st.error("Training, validation, and calibration allocations must sum to exactly 100%.")

    output_dir = st.text_input(
        "7. Local output folder", value="", placeholder="Choose a folder you own, for example D:\\calibration_outputs\\temperature_run_001",
        help="Enter a local folder you own. All full temperature artifacts, copied configuration, predictions, metrics, and logs are saved there.",
    )
    if st.button("Run calibration and save local artifacts", type="primary", use_container_width=True, key="run_temperature_calibration"):
        if mapping is None or held_out is None:
            st.error("Map all required fields and choose a sensor unit reserved for testing before running.")
        elif not output_dir.strip():
            st.error("Enter a local output folder before running.")
        elif abs(development_total - 1.0) > 1e-9:
            st.error("Correct the development allocation so it totals exactly 100% before running.")
        else:
            try:
                project_root = Path(__file__).resolve().parents[1]
                staged_data = stage_temperature_csv(project_root, source.name, source.getvalue(), experiment_id)
                log_path = studio_temperature_launch_log_path(project_root, experiment_id)
                process = launch_temperature_pipeline(
                    project_root,
                    TemperaturePipelineRequest(
                        experiment_number=experiment_id,
                        real_data_relative_path=staged_data,
                        config_relative_path=config_path,
                        lookback_seconds=float(lookback_minutes) * 60,
                        model_mode="hy" if model_mode_label.startswith("Hybrid") else "noph",
                        epochs=int(epochs),
                        ensemble_size=int(ensemble_size),
                        learning_rate=float(learning_rate_value),
                        nominal_sampling_interval_seconds=float(nominal_sampling_seconds),
                        random_seed=int(seed),
                        timestamp_column=mapping.timestamp,
                        cheap_column=mapping.cheap_value,
                        reference_column=mapping.reference_value,
                        run_column=mapping.run_id,
                        sensor_unit_column=mapping.pair_id,
                        condition_column=mapping.condition_id,
                        held_out_sensor_unit=held_out,
                        development_fractions={
                            "train": float(train_fraction),
                            "validation": float(validation_fraction),
                            "calibration": float(calibration_fraction),
                        },
                        output_root=str(Path(output_dir).expanduser()),
                    ),
                    log_path,
                )
                st.session_state["temperature_pipeline_process"] = process
                st.session_state["temperature_pipeline_log"] = log_path
                st.success(f"Started full local temperature pipeline (process {process.pid}).")
            except Exception as error:  # noqa: BLE001 - display local launch validation failures
                st.exception(error)
    active_process = st.session_state.get("temperature_pipeline_process")
    active_log = st.session_state.get("temperature_pipeline_log")
    if active_process and active_log:
        status = "running" if active_process.poll() is None else f"finished with exit code {active_process.returncode}"
        st.subheader("Full temperature pipeline status")
        st.caption(f"Pipeline status: {status}")
        log_file = Path(active_log)
        if log_file.exists():
            st.code(log_file.read_text(encoding="utf-8", errors="replace")[-8000:] or "Waiting for first log output…")


def main() -> None:
    st.set_page_config(page_title="Calibrate | Local Sensor Studio", page_icon="◉", layout="wide")
    render_dark_theme()

    with st.sidebar:
        st.title("Calibrate")
        st.caption("LOCAL SENSOR STUDIO")
        st.divider()
        modality_label = st.radio("Sensor modality", list(MODALITIES), label_visibility="visible")
        st.divider()
        st.caption("LOCAL EXECUTION")
        st.write("Files are processed and saved on this computer. No account or cloud service is required.")
        st.caption("Select a modality, map the CSV fields, choose a test sensor unit, then run the calibration.")

    modality = MODALITIES[modality_label]
    st.markdown(f"<div class='section-kicker'>{modality_label} calibration</div>", unsafe_allow_html=True)
    st.title("Calibration workspace")
    st.markdown(f"<div class='engineering-note'>{modality['description']}</div>", unsafe_allow_html=True)

    st.header("1. Select a local dataset")
    source = st.file_uploader(
        "Dataset CSV",
        type=["csv"],
        help="Select a local CSV containing paired low-cost and reference observations. The file is never uploaded to a remote server.",
    )
    if source is None:
        st.info("Choose a local CSV to reveal the modality-specific mapping and calibration parameters.")
        st.stop()
    try:
        frame = pd.read_csv(source)
    except Exception as error:  # noqa: BLE001 - expose CSV parsing failures in the local UI
        st.error(f"Unable to read this CSV: {error}")
        st.stop()
    if frame.empty:
        st.error("The CSV has no data rows.")
        st.stop()
    columns = list(frame.columns)
    st.caption(f"Loaded **{len(frame):,} rows** and **{len(columns)} columns** from `{source.name}`.")
    with st.expander("Preview source data", expanded=False):
        st.dataframe(frame.head(20), use_container_width=True)

    st.header("2. Map required CSV columns")
    st.caption("Required fields define one paired calibration observation. The sensor unit is the complete low-cost/reference pair used for the default test holdout.")
    map_left, map_right = st.columns(2)
    with map_left:
        timestamp = choose_column(
            "Timestamp *",
            columns,
            help_text="Observation time. Values must be parseable as timestamps.",
            key="timestamp",
            suggestions=("timestamp", "datetime", "time"),
        )
        cheap = choose_column(
            "Low-cost sensor measurement *",
            columns,
            help_text="Raw value produced by the low-cost sensor being calibrated.",
            key="cheap",
            suggestions=modality["cheap_suggestions"],
        )
        reference = choose_column(
            "Reference instrument measurement *",
            columns,
            help_text="Trusted co-located reference value used only for fitting and evaluation.",
            key="reference",
            suggestions=modality["reference_suggestions"],
        )
        run = choose_column(
            "Run / continuous segment *",
            columns,
            help_text="Identifier for a continuous sequence. Windows never cross this boundary.",
            key="run",
            suggestions=("run_id", "run", "segment_id"),
        )
    with map_right:
        sensor_unit = choose_column(
            "Sensor unit ID (complete sensor pair) *",
            columns,
            help_text="The pair-level identifier. Select this field to choose one complete sensor pair for the unseen test set.",
            key="sensor_unit",
            suggestions=("sensor_unit_id", "sensor_pair_id", "pair_id", "device_id"),
        )
        condition = choose_column(
            "Condition / deployment label",
            columns,
            help_text="Optional deployment, co-location, season, chamber, or environmental condition identifier.",
            key="condition",
            suggestions=("condition_id", "condition", "deployment"),
        )
        age = choose_column(
            "Sensor age in days",
            columns,
            help_text="Optional numeric age used for lifecycle and residual-drift diagnostics.",
            key="age",
            suggestions=("sensor_age_days", "age_days"),
        )
    mapping = None
    if all([timestamp, cheap, reference, run, sensor_unit]):
        mapping = build_studio_mapping(
            timestamp=timestamp,
            cheap_value=cheap,
            reference_value=reference,
            run_id=run,
            sensor_unit_id=sensor_unit,
            condition_id=condition,
            sensor_age_days=age,
        )
        profile = profile_calibration_data(frame, mapping)
        st.header("3. Inspect dataset quality")
        metric_a, metric_b, metric_c, metric_d = st.columns(4)
        metric_a.metric("Rows", f"{profile.rows:,}")
        metric_b.metric("Continuous runs", profile.runs)
        metric_c.metric("Complete sensor units", frame[sensor_unit].nunique(dropna=True))
        metric_d.metric("Missing paired values", profile.cheap_missing + profile.reference_missing)
        for warning in profile.warnings:
            st.warning(warning)
    else:
        st.warning("Map all five required fields before choosing test data or running a calibration.")

    st.header("4. Reserve the test sensor unit")
    st.caption("The selected sensor unit is the complete, exclusive test set. Every one of its runs is excluded before train, validation, and calibration fractions are allocated.")
    holdout = "pair"
    held_out = None
    if mapping is not None:
        unit_ids = sorted(frame[sensor_unit].dropna().astype(str).unique().tolist())
        st.write(f"Available sensor unit IDs: **{len(unit_ids)}**")
        held_out = st.selectbox(
            "Sensor unit reserved exclusively for testing",
            unit_ids,
            help="All runs from this unit are assigned only to the test partition. The remaining runs are allocated below.",
        )
        with st.expander("Show all available sensor unit IDs", expanded=False):
            st.dataframe(pd.DataFrame({"sensor_unit_id": unit_ids}), use_container_width=True, hide_index=True)
    else:
        st.info("The sensor-unit list will appear after the required CSV fields are mapped.")

    if modality["type"] == "temperature":
        render_integrated_temperature_workflow(source, mapping, held_out)
        render_saved_job_browser()
        return

    st.header(
        "5. Optional quick scalar baseline comparison"
        if modality["type"] == "temperature"
        else "5. Configure the calibration"
    )
    if modality["type"] == "temperature":
        st.caption("Use this only when you intentionally want a lightweight per-observation identity or affine baseline. It is not the default TCN/thermal temperature model above.")
    st.caption("Only use parameters that match the selected sensor and experimental objective. Every setting is saved in `job_config.yaml`.")
    unit_col, bounds_col, model_col = st.columns(3)
    with unit_col:
        unit = st.selectbox("Low-cost measurement unit", modality["units"], help="Unit used by the low-cost sensor column.")
        reference_unit = st.selectbox(
            "Reference measurement unit",
            modality["units"],
            index=modality["units"].index(unit),
            help="Unit used by the reference column. Convert values before calibration if units differ.",
        )
    with bounds_col:
        default_min = 0.0 if modality["type"] == "relative_humidity" else None
        default_max = 100.0 if modality["type"] == "relative_humidity" else None
        physical_min = optional_float("Expected physical minimum", "Optional plausibility bound in the selected unit.", default_min)
        physical_max = optional_float("Expected physical maximum", "Optional plausibility bound in the selected unit.", default_max)
    with model_col:
        baseline_options = [
            "identity — no correction",
            "static_affine — fit offset and gain",
        ]
        baseline_label = st.selectbox(
            "Calibration model",
            baseline_options,
            index=1,
            help="Static affine is a robust starting point for a paired scalar calibration dataset.",
        )
        baseline = baseline_label.split(" — ")[0]
        transform = st.selectbox(
            "Model-space transform",
            ["identity", "log1p"] + (["logit"] if modality["type"] == "relative_humidity" else []),
            help="Use identity unless a positive heavy-tailed signal or bounded relative-humidity signal requires a documented transform.",
        )

    st.subheader("Common execution settings")
    common_a, common_b = st.columns(2)
    with common_a:
        nominal_sampling_seconds = st.number_input(
            "Nominal sampling interval (seconds)",
            min_value=0.001,
            max_value=86_400.0,
            value=60.0,
            step=1.0,
            help="Expected spacing between observations. Recorded for reproducibility and time-based interpretation.",
        )
    with common_b:
        random_seed = st.number_input(
            "Random seed", min_value=0, max_value=2_147_483_647, value=42, step=1,
            help="Controls deterministic, stratified allocation of the non-held-out runs. It cannot change the selected test sensor unit.",
        )

    st.subheader("Development allocation — after the test unit is removed")
    st.caption("These three percentages allocate only the runs from sensor units other than the selected test unit. They must total exactly 100%.")
    allocation_a, allocation_b, allocation_c, allocation_total = st.columns(4)
    with allocation_a:
        train_fraction = st.number_input(
            "Training allocation", min_value=0.05, max_value=0.90, value=0.70, step=0.05,
            help="Share of non-held-out runs used to fit model parameters.",
        )
    with allocation_b:
        validation_fraction = st.number_input(
            "Validation allocation", min_value=0.05, max_value=0.40, value=0.15, step=0.05,
            help="Share of non-held-out runs used for model-selection diagnostics, not fitting.",
        )
    with allocation_c:
        calibration_fraction = st.number_input(
            "Calibration allocation", min_value=0.05, max_value=0.40, value=0.15, step=0.05,
            help="Share of non-held-out runs reserved for interval and monitor calibration.",
        )
    development_total = train_fraction + validation_fraction + calibration_fraction
    with allocation_total:
        st.metric("Development total", f"{development_total:.0%}", help="Must equal 100%. The held-out sensor unit is separate and supplies the full test set.")
    if abs(development_total - 1.0) > 1e-9:
        st.error("Training, validation, and calibration allocations must sum to exactly 100%.")

    pressure_type = pressure_dynamics = None
    gas_species = sensing_principle = None
    humidity_saturation_margin = 0.0
    pressure_hysteresis_threshold = 0.5
    gas_min_context_coverage = 1.0
    custom_reference_method = ""
    if modality["type"] == "relative_humidity":
        with st.container():
            humidity_saturation_margin = st.number_input(
                "Saturation warning margin (%RH)", min_value=0.0, max_value=10.0, value=0.5, step=0.1,
                help="Treat values within this distance of 0 or 100 %RH as near-saturation for diagnostics.",
            )
        st.info("Humidity workflow: use 0–100 %RH physical bounds. This local scalar workflow uses paired humidity observations only.")
    elif modality["type"] == "pressure":
        pressure_a, pressure_b, pressure_c = st.columns(3)
        with pressure_a:
            pressure_type = st.selectbox("Pressure measurement type", ["absolute", "gauge", "differential"], help="Select the physical reference used by both sensor and reference instrument.")
        with pressure_b:
            pressure_dynamics = st.selectbox("Response regime", ["static", "dynamic"], help="Dynamic mode enables response and hysteresis diagnostics in the saved results.")
        with pressure_c:
            pressure_hysteresis_threshold = st.number_input(
                "Hysteresis warning threshold", min_value=0.0001, max_value=1_000_000.0, value=0.5, step=0.1,
                help="Maximum allowed difference between rising and falling residual bias in the selected pressure unit.",
            )
    elif modality["type"] == "gas":
        gas_a, gas_b, gas_c = st.columns(3)
        with gas_a:
            gas_species = st.selectbox("Gas species", ["co2", "co", "no2", "o3", "so2", "voc", "formaldehyde", "methane"], help="The calibration is valid only for this named gas species and unit.")
        with gas_b:
            sensing_principle = st.selectbox("Sensing principle", ["ndir", "electrochemical", "metal_oxide", "photoionization", "other"], help="Documents the expected cross-sensitivity and lifecycle behavior.")
        with gas_c:
            gas_min_context_coverage = st.number_input(
                "Minimum context coverage", min_value=0.0, max_value=1.0, value=0.95, step=0.05,
                help="Minimum fraction of test rows with complete mapped environmental context before a cross-sensitivity warning is raised.",
            )
        st.info("Gas workflow: this local scalar path uses paired gas observations only. Account for cross-sensitivity during external validation before deployment.")
    elif modality["type"] == "custom_scalar":
        custom_a, custom_b = st.columns(2)
        with custom_a:
            custom_unit = st.text_input("Custom unit label", "custom unit", help="Exact unit label stored in the model package and report.")
            unit = custom_unit.strip() or "custom unit"
            reference_unit = unit
        with custom_b:
            custom_reference_method = st.text_input(
                "Reference method description", help="Describe the reference instrument, method, or traceability basis used for fitting.",
            )
        st.info("Custom scalar workflow: document the reference method, unit, plausible bounds, and external validation plan before operational use.")

    if modality["type"] == "temperature":
        st.caption("The scalar path is per-observation. The full TCN/thermal workflow above is the default temperature model and uses the causal lookback window.")

    output_dir = st.text_input(
        "Local output folder",
        value="",
        placeholder=f"Choose a folder you own, for example D:\\calibration_outputs\\{modality['type']}_run_001",
        help="Enter a local folder you own. All predictions, graphs, metrics, split manifests, model packages, and reports are saved there.",
    )

    if st.button("Run calibration and save local artifacts", type="primary", use_container_width=True):
        if mapping is None or held_out is None:
            st.error("Map all required fields and choose a sensor unit reserved for testing before running.")
            st.stop()
        if not output_dir.strip():
            st.error("Enter a local output folder before running.")
            st.stop()
        if abs(development_total - 1.0) > 1e-9:
            st.error("Correct the development allocation so it totals exactly 100% before running.")
            st.stop()
        try:
            spec = MeasurementSpec(
                measurement_type=modality["type"],
                value_unit=unit,
                reference_unit=reference_unit,
                physical_min=physical_min,
                physical_max=physical_max,
                transform=transform,
                holdout_strategy=holdout,
                held_out_entity=held_out,
                gas_species=gas_species,
                sensing_principle=sensing_principle,
                pressure_type=pressure_type,
                pressure_dynamics=pressure_dynamics or "static",
                nominal_sampling_interval_seconds=float(nominal_sampling_seconds),
                humidity_saturation_margin=float(humidity_saturation_margin),
                pressure_hysteresis_warning_threshold=float(pressure_hysteresis_threshold),
                gas_min_context_coverage=float(gas_min_context_coverage),
            )
            fractions = {
                "train": float(train_fraction),
                "validation": float(validation_fraction),
                "calibration": float(calibration_fraction),
                "test": 0.0,
            }
            execution_settings = {
                "nominal_sampling_interval_seconds": float(nominal_sampling_seconds),
                "development_split_fractions": fractions,
                "development_fraction_total": float(development_total),
                "exclusive_test_sensor_unit": held_out,
                "random_seed": int(random_seed),
                "custom_reference_method": custom_reference_method or None,
                "scalar_model_note": "Scalar baselines operate per observation using paired low-cost and reference values; the full temperature TCN workflow has a separate causal lookback setting.",
            }
            with st.spinner("Calibrating locally and writing reproducibility artifacts…"):
                result, paths = run_and_save_local_job(
                    frame,
                    mapping,
                    spec,
                    output_dir,
                    baseline_name=baseline,
                    fractions=fractions,
                    seed=int(random_seed),
                    source_name=source.name,
                    execution_settings=execution_settings,
                )
        except Exception as error:  # noqa: BLE001 - display local validation and fitting failures
            st.exception(error)
            st.stop()
        st.success(f"Completed. Local artifacts were saved to {Path(output_dir).resolve()}")
        metrics = result.metrics
        result_a, result_b, result_c, result_d = st.columns(4)
        result_a.metric("Test predictions", metrics["n_predictions"])
        result_b.metric("MAE", f"{metrics['mae']:.4f} {reference_unit}")
        result_c.metric("RMSE", f"{metrics['rmse']:.4f} {reference_unit}")
        result_d.metric("Strict OOD", f"{result.support['strict_ood_fraction'] * 100:.2f}%")
        st.subheader("Modality diagnostics")
        st.json(result.modality_diagnostics)
        st.subheader("Deployable scalar model")
        st.caption("This package contains the fitted baseline, required input unit, training-support range, and compatibility metadata.")
        st.download_button("Download deployable model package", data=paths["model"].read_bytes(), file_name="deployable_scalar_model.json", mime="application/json")
        st.subheader("Interactive diagnostics")
        report_labels = {
            "report_time_series": "Calibration time series",
            "report_residuals": "Residual over time",
            "report_absolute_error": "Absolute-error distribution",
            "report_support": "Training-support view",
        }
        if all(key in paths and paths[key].exists() for key in report_labels):
            st.caption("Each chart is also saved as a separate standalone HTML file. Use the chart toolbar to zoom, pan, select, download an image, or reset the view.")
            for report_key, report_label in report_labels.items():
                with st.expander(report_label, expanded=report_key == "report_time_series"):
                    components.html(paths[report_key].read_text(encoding="utf-8"), height=720, scrolling=True)
                    st.download_button(
                        f"Download {report_label} HTML",
                        data=paths[report_key].read_bytes(),
                        file_name=paths[report_key].name,
                        mime="text/html",
                    )
        else:
            st.info("Install the optional interface dependencies with `pip install -e '.[ui]'` to generate the interactive report.")
        st.subheader("Registered calibration configuration")
        st.caption("This is the exact local configuration used for this scalar job, including the selected test unit, development-only allocations, measurement settings, mappings, and seed.")
        st.download_button(
            "Download job configuration",
            data=paths["config"].read_bytes(),
            file_name="job_config.yaml",
            mime="application/x-yaml",
        )
        with st.expander("View registered configuration", expanded=False):
            st.code(paths["config"].read_text(encoding="utf-8"), language="yaml")
        st.subheader("Saved files")
        st.json({name: str(path.resolve()) for name, path in paths.items()})
        st.download_button("Download metrics JSON", data=paths["metrics"].read_bytes(), file_name="metrics.json", mime="application/json")
        with st.expander("Preview calibrated output", expanded=False):
            st.dataframe(result.predictions.head(100), use_container_width=True)

    render_saved_job_browser()


if __name__ == "__main__":
    main()
