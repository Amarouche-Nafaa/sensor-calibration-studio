# Exact Beginner Guide: ex_real002 Through ex_real006

## Important principle before starting

Do not overwrite `ex_real001`. Every new run must use a new experiment ID. The pipeline uses the ID to create separate output files under `experiment_real_data`.

The normal command before every run is:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\run_pipeline_real_data.ps1
```

The execution-policy command affects only the current VS Code PowerShell terminal. Run it again if you open a new terminal.

Before changing anything, make a backup copy of the project folder or at least preserve these directories:

```text
experiment_real_data\ex_real001 outputs
real_data\senseurcity_antwerp_temperature
configs
scripts
```

The pipeline should stop if an experiment output already exists. If it does, change `$ExperimentNumber`; do not delete the old experiment.

---

## The common pipeline settings

At the top of `run_pipeline_real_data.ps1`, the important settings are:

```powershell
$ExperimentNumber = "001"
$ExperimentId = "ex_real$ExperimentNumber"

$RealDataRelativePath = "senseurcity_antwerp_temperature\senseurcity_antwerp_temperature_clean.csv"
$SourceConfigRelativePath = "configs\senseurcity_antwerp_temperature.yaml"
```

For a new experiment, change `$ExperimentNumber`, the CSV path if needed, and the configuration path if you are testing a new configuration.

The pipeline must not contain a mock-data command such as:

```powershell
python scripts\generate_mock_data.py
```

The first processing stage for every real-data experiment must be validation of the existing CSV.

---

# ex_real002: expand the real-world dataset

## Objective

The purpose of ex_real002 is to add genuinely independent real-world information. The goal is not simply to copy ex_real001 or split its one run into more artificial groups.

A useful ex_real002 dataset should contain multiple independent `run_id` groups representing different co-location periods, dates, devices, or environmental conditions. Ideally, use several complete SensEURCity co-location periods and more than one physical SHT31 device.

If you only have the CSV supplied for ex_real001, do not call a copy of that same CSV “independent data.” You may run it again for debugging, but it will not be a valid ex_real002 expansion experiment.

## Step 1: prepare the expanded CSV

Create this folder if it does not already exist:

```text
real_data\senseurcity_antwerp_temperature\
```

Place the expanded cleaned file there with this name:

```text
senseurcity_antwerp_temperature_expanded.csv
```

It must have exactly these primary columns:

```text
timestamp,cheap_temperature_c,reference_temperature_c,run_id
```

Every continuous deployment segment should have a unique `run_id`, for example:

```text
antwerp_402723_2020_04_03_segment_01
antwerp_402723_2020_04_04_segment_01
antwerp_402724_2020_04_03_segment_01
```

Do not remove the original run identity and do not combine separate devices under one `run_id`. Keep timestamps in UTC and keep each run chronologically ordered.

Before continuing, check that the expanded dataset has:

| Requirement | Recommended target |
|---|---:|
| Independent run groups | At least 10; 20 or more is preferable. |
| Rows per run | At least 500 usable paired rows. |
| Missing primary values | Zero after cleaning. |
| Duplicate timestamps within one run | Zero. |
| Temperature diversity | Multiple stable and transition periods. |
| Devices or dates | More than one whenever possible. |

## Step 2: copy the configuration

In the VS Code terminal, run:

```powershell
Copy-Item `
    .\configs\senseurcity_antwerp_temperature.yaml `
    .\configs\senseurcity_antwerp_temperature_expanded.yaml
```

The copied configuration initially keeps the same frequency, lookback, model, and fault settings as ex_real001. That is intentional: ex_real002 should primarily test **more data**, not many simultaneous parameter changes.

## Step 3: edit the pipeline

Open `run_pipeline_real_data.ps1` and change the top settings to:

```powershell
$ExperimentNumber = "002"
$ExperimentId = "ex_real$ExperimentNumber"

$RealDataRelativePath = "senseurcity_antwerp_temperature\senseurcity_antwerp_temperature_expanded.csv"
$SourceConfigRelativePath = "configs\senseurcity_antwerp_temperature_expanded.yaml"
```

Do not change the output root. It must remain:

```powershell
$ExperimentRoot = Join-Path $ProjectRoot "experiment_real_data"
```

## Step 4: run ex_real002

From the project root:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\run_pipeline_real_data.ps1
```

Expected output locations include:

```text
experiment_real_data\00_configs\ex_real002_config.yaml
experiment_real_data\01_validation\ex_real002_raw_validation.json
experiment_real_data\02_characterization\ex_real002\
experiment_real_data\03_datasets\ex_real002_dataset_files\
experiment_real_data\04_baselines\ex_real002\
experiment_real_data\05_hybrid_models\ex_real002\
experiment_real_data\06_monitors\ex_real002\
experiment_real_data\07_evaluations\ex_real002\
experiment_real_data\08_predictions\ex_real002_predictions.csv
experiment_real_data\09_notes\ex_real002_notes.md
```

## Step 5: inspect ex_real002 before continuing

Open these files in order:

```text
ex_real002_raw_validation.json
ex_real002_dataset_files\split_manifest.json
ex_real002\best.history.json
ex_real002\metrics.json
ex_real002_predictions.csv
ex_real002_calibration.png
```

Confirm that the split manifest contains multiple independent groups in each partition. If all groups are really segments of one short deployment, record that limitation rather than claiming independent generalization.

Do not proceed to the lookback experiments until ex_real002 has passed validation and produced a reasonable split.

---

# ex_real003: compare lookback durations

## Objective

The lookback is how much recent history the TCN sees. The current value is 30 minutes. Because the current result suggested a possible long response or regime effect, compare 15, 30, 60, and 90 minutes.

This is a controlled experiment. Use the **same expanded CSV, same random seed, same model settings, and same data split** for all four runs. Change only `lookback_seconds`.

The campaign contains four pipeline runs:

| Campaign label | Experiment ID | Lookback |
|---|---|---:|
| 15-minute test | `ex_real003_15m` | 900 seconds |
| 30-minute test | `ex_real003_30m` | 1,800 seconds |
| 60-minute test | `ex_real003_60m` | 3,600 seconds |
| 90-minute test | `ex_real003_90m` | 5,400 seconds |

## Step 1: create four configuration copies

Run:

```powershell
Copy-Item .\configs\senseurcity_antwerp_temperature_expanded.yaml .\configs\senseurcity_expanded_15m.yaml
Copy-Item .\configs\senseurcity_antwerp_temperature_expanded.yaml .\configs\senseurcity_expanded_30m.yaml
Copy-Item .\configs\senseurcity_antwerp_temperature_expanded.yaml .\configs\senseurcity_expanded_60m.yaml
Copy-Item .\configs\senseurcity_antwerp_temperature_expanded.yaml .\configs\senseurcity_expanded_90m.yaml
```

Edit only the `lookback_seconds` line in each file:

```yaml
# senseurcity_expanded_15m.yaml
lookback_seconds: 900.0
```

```yaml
# senseurcity_expanded_30m.yaml
lookback_seconds: 1800.0
```

```yaml
# senseurcity_expanded_60m.yaml
lookback_seconds: 3600.0
```

```yaml
# senseurcity_expanded_90m.yaml
lookback_seconds: 5400.0
```

Keep these values identical across the four configurations:

```yaml
seed: 42
common_frequency_hz: 0.0166666666666667
train_fraction: 0.60
validation_fraction: 0.20
calibration_fraction: 0.10
test_fraction: 0.10
```

## Step 2: run the four configurations

For each run, change the three lines at the top of `run_pipeline_real_data.ps1`, save, and run the pipeline.

### Run 1

```powershell
$ExperimentNumber = "003_15m"
$ExperimentId = "ex_real$ExperimentNumber"
$RealDataRelativePath = "senseurcity_antwerp_temperature\senseurcity_antwerp_temperature_expanded.csv"
$SourceConfigRelativePath = "configs\senseurcity_expanded_15m.yaml"
```

Run:

```powershell
.\run_pipeline_real_data.ps1
```

### Run 2

```powershell
$ExperimentNumber = "003_30m"
$ExperimentId = "ex_real$ExperimentNumber"
$RealDataRelativePath = "senseurcity_antwerp_temperature\senseurcity_antwerp_temperature_expanded.csv"
$SourceConfigRelativePath = "configs\senseurcity_expanded_30m.yaml"
```

Run the pipeline again.

### Run 3

```powershell
$ExperimentNumber = "003_60m"
$ExperimentId = "ex_real$ExperimentNumber"
$RealDataRelativePath = "senseurcity_antwerp_temperature\senseurcity_antwerp_temperature_expanded.csv"
$SourceConfigRelativePath = "configs\senseurcity_expanded_60m.yaml"
```

Run the pipeline again.

### Run 4

```powershell
$ExperimentNumber = "003_90m"
$ExperimentId = "ex_real$ExperimentNumber"
$RealDataRelativePath = "senseurcity_antwerp_temperature\senseurcity_antwerp_temperature_expanded.csv"
$SourceConfigRelativePath = "configs\senseurcity_expanded_90m.yaml"
```

Run the pipeline again.

## Step 3: compare the four results

Create a table in your notes using the `metrics.json` file from each output:

| Lookback | MAE | RMSE | Bias | P95 error | Coverage | Mean interval width | Fault/degraded fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| 15 min | | | | | | | |
| 30 min | | | | | | | |
| 60 min | | | | | | | |
| 90 min | | | | | | | |

Choose the best lookback using this order:

1. Prefer the lowest test MAE and P95 error.
2. Reject a setting if interval coverage becomes substantially worse.
3. Prefer a shorter lookback when performance is similar because it is easier to deploy in real time.
4. Inspect the plots to ensure that the model is not merely smoothing away real transitions.

Do not choose based on training loss alone.

---

# ex_real004: evaluate uncertainty across regimes

## Objective

This experiment asks whether the reported uncertainty is reliable during different parts of the test sequence. It is primarily a **post-training analysis**, not another neural-network training run.

Use the best ex_real003 result, or ex_real002 if ex_real003 has not been completed. The required input is:

```text
experiment_real_data\08_predictions\ex_real003_30m_predictions.csv
```

Use the corresponding prediction CSV for whichever lookback you select.

## Important limitation

The current pipeline randomly assigns complete run groups to train, validation, calibration, and test. It does not currently have a configuration option for “earlier periods calibrate, later periods test.” Therefore, do not describe this as a strict chronological calibration-versus-test experiment unless the split code is changed.

The safe version of ex_real004 is to divide the already held-out test predictions into chronological sections and report error and interval coverage separately. This reveals regime changes without pretending that the test partition was selected chronologically.

## Step 1: create a four-section analysis

Use the prediction CSV and divide it into four chronological sections of approximately equal length. For each section calculate:

| Quantity | Meaning |
|---|---|
| MAE | Average absolute calibration error. |
| RMSE | Error emphasizing large mistakes. |
| Bias | Whether the model is too warm or too cool. |
| Mean uncertainty scale | Average model uncertainty. |
| Mean interval width | Width of the reported prediction interval. |
| Coverage | Fraction of reference values inside the interval. |
| Status fraction | Fraction marked `DEGRADED` or `FAULT`. |

Save the table as:

```text
experiment_real_data\09_notes\ex_real004_regime_analysis.csv
```

## Step 2: interpret ex_real004

A good result has similar coverage and reasonable MAE across all four sections. If one section has high error and high uncertainty, the uncertainty system is at least recognizing difficulty. If one section has high error but low uncertainty and mostly `VALID` status, the monitor is under-sensitive in that regime.

A model can have good overall coverage but poor coverage in transitions. Always inspect section-level coverage rather than only one overall number.

---

# ex_real005: physics ablation

## Objective

The purpose is to test whether the thermal state-space branch actually improves the TCN system.

The scientifically correct comparison is:

| Variant | Description |
|---|---|
| Physical baseline only | Uses the gray-box thermal model without neural residual correction. |
| TCN without physical branch | Neural sequence model without `physical_baseline_c`. |
| Hybrid | Current physical baseline plus TCN residual. |

## Important current-code limitation

The current project is already configured to use the physical branch whenever `physical_baseline_c` exists. There is no complete YAML switch that disables the branch safely.

Do **not** simply delete `physical_baseline_c` from the CSV or change `physics_loss_weight` to zero. That would not produce a clean ablation because:

1. `build_dataset.py` creates the physical baseline internally, not from a CSV column.
2. `train_hybrid.py` detects the physical channel from the saved feature names.
3. `HybridResidualTCN` uses a baseline path even when no physical channel is declared.
4. `physics_loss_weight` is currently not an active separate loss term in the training loop.

Therefore, ex_real005 requires a small architecture update before it should be run. The correct implementation should add an explicit configuration setting such as:

```yaml
ablation:
  use_physics_branch: false
```

Then the code must consistently do all of the following for the no-physics variant:

1. Omit `physical_baseline_c` from the model feature list.
2. Construct a model whose baseline is explicitly the cheap sensor in physical units, or construct a pure TCN whose output is directly the calibrated temperature.
3. Save the variant name in `model_config.json`.
4. Use the same groups, seed, lookback, optimizer, epochs, and monitor procedure as the hybrid run.

The physical baseline-only comparison can already be extracted from `state_space.joblib`, but a true no-physics neural comparison should not be faked by changing only one YAML parameter.

## Recommended ex_real005 procedure after the code update

Use the ex_real002 expanded CSV and the best ex_real003 lookback. Run three separate IDs:

```text
ex_real005_physical
ex_real005_no_physics
ex_real005_hybrid
```

For all three, keep the following fixed:

```text
same CSV
same run split
same random seed
same lookback
same training epochs
same learning rate
same monitor calibration method
```

Compare:

```text
MAE
RMSE
bias
P95 absolute error
interval coverage
mean interval width
fault/degraded fraction
performance by chronological section
```

A hybrid model is justified only if it improves or stabilizes held-out performance relative to both alternatives. If the no-physics model is equal or better, the state-space branch may be unnecessary or incorrectly configured.

## Current action for you

Do not run ex_real005 yet. Complete ex_real002 through ex_real004 first. Then request the physics-ablation code update so the comparison is implemented correctly without corrupting the architecture.

---

# ex_real006: evaluate monitor threshold quality

## Objective

This experiment evaluates whether `VALID`, `DEGRADED`, and `FAULT` statuses actually identify large calibration errors.

It is also primarily a post-training analysis. You need a prediction CSV with reference labels, such as:

```text
experiment_real_data\08_predictions\ex_real002_predictions.csv
```

or the selected best-lookback result from ex_real003.

## Step 1: define a large-error event

Choose an operational threshold before looking at the results. A reasonable first threshold for this project is:

```text
large_error = absolute(calibrated_temperature - reference_temperature) > 2.0 °C
```

Do not change this threshold after seeing the status counts. If your application requires a different tolerance, record the reason.

## Step 2: compare statuses with large-error events

Create a confusion table:

| | Large error | Not a large error |
|---|---:|---:|
| `DEGRADED` or `FAULT` | True positive | False positive |
| `VALID` | False negative | True negative |

Then calculate:

```text
precision = true_positive / (true_positive + false_positive)
recall = true_positive / (true_positive + false_negative)
false_positive_rate = false_positive / (false_positive + true_negative)
false_negative_rate = false_negative / (true_positive + false_negative)
```

Interpretation:

| Metric | Meaning |
|---|---|
| Precision | When the monitor raises a warning, how often is the calibration error actually large? |
| Recall | How many large calibration errors did the monitor catch? |
| False-positive rate | How often does the monitor alarm unnecessarily? |
| False-negative rate | How many large errors were incorrectly labeled `VALID`? |

## Step 3: compare individual statuses

Report metrics separately for:

```text
VALID
DEGRADED
FAULT
DEGRADED or FAULT combined
```

The intended pattern is that error magnitude increases from `VALID` to `DEGRADED` to `FAULT`, but that pattern alone is not enough. The monitor must also catch a high proportion of the defined large-error events.

## Step 4: save the result

Store the monitor analysis in:

```text
experiment_real_data\09_notes\ex_real006_monitor_analysis.csv
experiment_real_data\09_notes\ex_real006_monitor_analysis.md
```

The existing pipeline's `monitor.json` contains the thresholds used for prediction. Do not change thresholds during ex_real006. First measure their performance. Threshold tuning should be a later controlled experiment.

---

# What you should do now, in order

## First: complete ex_real002

Do not start ex_real003 until you have more independent real-world groups. The supplied ex_real001 dataset has one test group, so it cannot answer the independent-generalization question by itself.

## Second: complete ex_real003

Run the four lookbacks on the same expanded data and compare the saved `metrics.json` files. Use the same split and seed.

## Third: complete ex_real004

Analyze the selected prediction CSV by chronological sections. This requires no retraining and exposes regime-dependent error and interval behavior.

## Fourth: pause before ex_real005

Request the explicit physics-ablation code update. Do not attempt to disable physics by changing only `physics_loss_weight`.

## Fifth: complete ex_real006

Use the labeled prediction CSV to measure whether the monitor statuses catch absolute errors greater than 2 °C. Save precision, recall, false-positive rate, and false-negative rate.

---

# Final experiment record checklist

For every run, preserve:

```text
00_configs\ex_real###_config.yaml
01_validation\ex_real###_raw_validation.json
02_characterization\ex_real###\summary.csv
03_datasets\ex_real###_dataset_files\split_manifest.json
03_datasets\ex_real###_dataset_files\metadata.json
05_hybrid_models\ex_real###\best.history.json
06_monitors\ex_real###\monitor.json
07_evaluations\ex_real###\metrics.json
08_predictions\ex_real###_predictions.csv
08_predictions\ex_real###_calibration.png
09_notes\ex_real###_notes.md
```

In each notes file, record the CSV filename, configuration filename, number of independent run groups, exact split manifest, lookback, model variant, key metrics, interval coverage, status counts, and observations from the plot.

The first objective is not to obtain the smallest possible training loss. It is to create a fair, reproducible comparison where each experiment changes one scientific factor at a time and the held-out groups remain genuinely unseen.
