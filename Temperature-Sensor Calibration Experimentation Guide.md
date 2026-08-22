# Temperature-Sensor Calibration Experimentation Guide

## Purpose and operating principle

This guide explains how to experiment systematically with the temperature-sensor calibration project. It assumes that you are using the numbered experiment layout (`ex001`, `ex002`, and so on) and the `run_pipeline.ps1` script that stores each experiment in its own folders.

The central scientific question is:

> Does the calibrated temperature estimate match the trusted reference sensor more accurately, more quickly, and more reliably than the uncalibrated cheap sensor, while correctly reporting uncertainty and detecting abnormal sensor behavior?

The project has two distinct objectives. The first is **calibration**, which maps the inexpensive sensor’s observations to a reference-equivalent temperature. The second is **monitoring**, which identifies missing values, implausible readings, excessive rates, high uncertainty, and residual-like behavior that may indicate a fault. A model can be good at calibration but poor at fault detection, so both objectives must be assessed separately.

The most important rule is that the test partition is used only for the final assessment. You may use training data to fit the model, validation data to select model settings, and calibration data to determine uncertainty and monitoring thresholds. You should not repeatedly inspect test results and then change the model, because that turns the test set into another validation set and produces an overly optimistic result.

## The experiment lifecycle

Each experiment should follow this sequence:

| Stage | Main question | Main output |
|---|---|---|
| Generate data | What sensor behavior are we simulating? | `ex001_mock_data.csv` |
| Validate | Is the raw dataset structurally usable? | `ex001_raw_validation.json` |
| Characterize | What bias, response time, drift, and steps exist? | Characterization CSV files |
| Build dataset | Were timestamps aligned and features created without leakage? | Partitioned `.npz` files and metadata |
| Train baselines | Can simple methods solve most of the problem? | Baseline models and metrics |
| Train hybrid | Does the physical-plus-TCN model improve on baselines? | `best.pt` and training history |
| Calibrate monitor | Are uncertainty intervals and fault thresholds calibrated? | `conformal.json`, `monitor.json` |
| Evaluate | How does the final model perform on untouched runs? | Evaluation metrics |
| Predict and visualize | What happens sample by sample and run by run? | CSV, PNG, and metrics JSON |
| Record decision | What did we learn and what should happen next? | Experiment notes |

For every experiment, keep the same identifier in every output path. For example, all files for experiment 001 should contain `ex001`.

## The experiment folders

The recommended structure is:

```text
experiments/
├── 00_configs/
├── 01_mock_data/
├── 02_validation/
├── 03_characterization/
├── 04_datasets/
├── 05_baselines/
├── 06_hybrid_models/
├── 07_monitors/
├── 08_evaluations/
├── 09_predictions/
└── 10_notes/
```

The experiment number should be changed before every new run:

```powershell
$ExperimentNumber = "001"
```

The pipeline converts this into:

```text
$ExperimentId = "ex001"
```

Never reuse an experiment number for a different configuration. If you repeat experiment 001 with a different seed or different sensor behavior, call it experiment 002 and describe the difference in the notes.

## What parameters exist?

The simulator’s currently exposed command-line parameters are:

| Parameter | Meaning | What happens when it increases |
|---|---|---|
| `--runs` | Number of independent runs | More independent examples and better coverage |
| `--duration-seconds` | Duration of each run | More observations per run and longer dynamics |
| `--reference-frequency-hz` | Reference-sensor sampling frequency | More reference observations per second |
| `--cheap-frequency-hz` | Cheap-sensor sampling frequency | More or fewer cheap-sensor observations per second |
| `--cheap-time-constant-seconds` | Cheap-sensor thermal response time | Slower response and more dynamic lag |
| `--cheap-transport-delay-seconds` | Additional delay before the cheap sensor reacts | Larger temporal misalignment |
| `--cheap-noise-std-c` | Random measurement noise standard deviation | Noisier cheap readings |
| `--cheap-resolution-c` | Quantization step | More visible stair-stepping at coarse resolution |
| `--cheap-bias-c` | Constant sensor offset | Larger systematic offset |
| `--cheap-gain-error` | Multiplicative sensitivity error | Error grows with temperature magnitude |
| `--cheap-drift-c-per-hour` | Time-dependent bias drift | Performance changes during long runs |
| `--profile` | Thermal excitation type | Different temperature trajectories |
| `--seed` | Random-number seed | Reproducibility of the generated data |
| `--enable-faults` | Enables injected abnormal behavior | Missing, stuck, outlier, or other fault-like observations |

The available profiles are:

```text
steps
ramps
mixed
random_walk
```

Use `mixed` for general development. Use `steps` to study response time and lag. Use `ramps` to study tracking and rate behavior. Use `random_walk` to study noisy, continuously changing conditions.

You can see the exact installed options at any time with:

```powershell
python scripts\generate_mock_data.py --help
```

The project configuration also contains parameters for synchronization, windowing, the state-space model, the TCN, training, and monitoring. You can inspect it with:

```powershell
Get-Content .\configs\default.yaml
```

## The first experiment: establish a baseline

Your current `ex001` is the baseline experiment. Its purpose is not to prove that the final system is optimal. Its purpose is to establish a reference point for later experiments.

The baseline settings should remain stable:

```text
runs: 12
duration: 900 seconds
reference frequency: 2 Hz
cheap frequency: 1 Hz
profile: mixed
seed: 42
cheap time constant: 8 seconds
cheap transport delay: 0.5 seconds
cheap noise: 0.16 °C
cheap resolution: 0.1 °C
cheap bias: 0.45 °C
gain error: 0.012
drift: 0.08 °C/hour
```

Inspect these baseline files first:

```powershell
Get-Content .\experiments\02_validation\ex001_raw_validation.json
Get-Content .\experiments\03_characterization\ex001\summary.csv
Get-Content .\experiments\05_baselines\ex001\metrics.json
Get-Content .\experiments\08_evaluations\ex001\metrics.json
Get-Content .\experiments\09_predictions\ex001_metrics.json
```

Open the graph:

```powershell
Invoke-Item .\experiments\09_predictions\ex001_calibration.png
```

Write the baseline numbers in `experiments\10_notes\ex001_notes.md`. At minimum, record the raw MAE, calibrated MAE, calibrated RMSE, bias, P95 error, interval coverage, interval width, status counts, and the most important visual observations.

## Keep one thing fixed while changing another

The safest beginner method is a controlled experiment. Change one major factor at a time while keeping the following fixed:

```text
random seed
number of runs
duration per run
train/validation/calibration/test fractions
model configuration
preprocessing configuration
folder naming convention
```

If you change the sensor noise, the number of runs, the TCN size, and the split at the same time, you will not know which change caused the result. Later, once you understand the system, you can use a designed multi-factor study, but do not begin there.

There are two exceptions. First, when you deliberately test a complete deployment scenario, it is reasonable to change several sensor defects together. Second, when you tune a model, the sensor data should remain fixed so that you are comparing architectures rather than changing the problem simultaneously.

## Experiment sequence for a beginner

### Experiment ex002: reproducibility check

Before changing sensor behavior, confirm that the experiment is repeatable.

Set:

```powershell
$ExperimentNumber = "002"
```

Keep every simulator parameter identical to `ex001`, including:

```powershell
--seed 42
```

The generated CSV should be identical or effectively identical to `ex001_mock_data.csv`. You can compare file hashes:

```powershell
Get-FileHash .\experiments\01_mock_data\ex001_mock_data.csv
Get-FileHash .\experiments\01_mock_data\ex002_mock_data.csv
```

If the hashes differ despite identical settings, investigate reproducibility before continuing. A deterministic seed is important for debugging.

### Experiment ex003: constant-bias correction

Change only the bias:

```powershell
--cheap-bias-c 1.5
```

Keep the seed and all other settings fixed. The raw characterization should show a larger positive bias. The calibrated model should learn to remove most of that offset.

Inspect:

```text
raw_bias_mean_c
raw_mae_c
calibrated_bias_c
calibrated_mae_c
```

A model that cannot correct a stable bias is not ready for dynamic experiments. This test also tells you whether the pipeline is learning a calibration mapping or simply copying the cheap signal.

### Experiment ex004: gain and nonlinearity behavior

Change only the gain error:

```powershell
--cheap-gain-error 0.05
```

A gain defect causes the error to depend on the temperature range. It may be small at one temperature and larger at another. Look at the prediction graph and plot residuals in the CSV.

A successful model should reduce both average error and temperature-dependent error. Inspect the error by run or by temperature range rather than looking only at one aggregate MAE.

### Experiment ex005: noise and resolution

Change only the noise:

```powershell
--cheap-noise-std-c 0.5
```

Then create another experiment with coarse resolution:

```powershell
--cheap-resolution-c 0.5
```

Do not change both at once initially. Noise should mainly increase the uncertainty and prediction difficulty. Coarse resolution should create quantization steps. The model should not invent unrealistically precise behavior when the input does not contain that information.

Inspect:

```text
uncertainty_median_scale_c
uncertainty_p95_scale_c
interval_mean_width_c
interval_coverage
calibrated_mae_c
```

If noise increases but the uncertainty interval does not widen at all, the uncertainty output may be poorly calibrated. If interval coverage falls far below its nominal target, the model is overconfident.

### Experiment ex006: slow response

Change only the cheap sensor time constant:

```powershell
--cheap-time-constant-seconds 25
```

For a second dynamic experiment, also test a larger transport delay:

```powershell
--cheap-transport-delay-seconds 4.0
```

Do these as two separate experiments first. Use the `steps` profile for response analysis, because it produces clearer transitions.

Example generator settings for a slow sensor experiment:

```text
profile: steps
cheap time constant: 25 seconds
transport delay: 0.5 seconds
```

Inspect:

```text
median_cheap_tau_seconds
median_reference_tau_seconds
cheap_to_reference_transition_lag_seconds
calibrated_to_reference_transition_lag_seconds
dynamic_rate_mae_c
```

The calibrated estimate should respond earlier or more accurately than the raw cheap sensor, but it must not become unstable or produce unrealistic jumps. Examine the graph around each temperature step.

### Experiment ex007: sampling-rate mismatch

Change the cheap frequency while keeping the reference frequency fixed:

```powershell
--reference-frequency-hz 2
--cheap-frequency-hz 0.5
```

Then compare with:

```powershell
--reference-frequency-hz 2
--cheap-frequency-hz 1
```

This tests resampling and synchronization. The common grid is controlled by `configs\default.yaml`:

```yaml
common_frequency_hz: 1.0
```

The cheap and reference sensors do not need to have the same original frequency, but the pipeline must align them correctly on a common time base. Inspect the validation report and the generated dataset metadata. Watch for a large increase in missing values or a large decline in usable windows.

### Experiment ex008: drift

Change only the drift:

```powershell
--cheap-drift-c-per-hour 0.5
```

For drift to be visible, use longer runs or more total elapsed time. Keep the same number of runs at first, then create a separate experiment with longer duration.

Inspect error as a function of time. The aggregate MAE may hide drift if positive and negative errors cancel. The prediction plot and per-sample CSV are more useful here.

A model trained only on early conditions may fail later if the sensor’s behavior changes. This is a scientifically important result: it indicates that the calibration model may need periodic retraining, a drift feature, or a separate online-monitoring strategy.

### Experiment ex009: fault injection

Enable faults:

```powershell
--enable-faults
```

This is not primarily a calibration test. It is a monitoring test. The important outputs are:

```text
status_counts
fault_or_degraded_fraction
sequence_score_threshold
uncertainty behavior
```

Open the plot and check whether abnormal sections are colored `DEGRADED` or `FAULT`. A fault detector that labels every clean sample as faulty is too sensitive. A detector that misses obvious injected faults is too insensitive.

### Experiment ex010: mixed stress test

After testing individual defects, create a realistic combined scenario:

```text
profile: mixed
cheap time constant: 20 seconds
transport delay: 2 seconds
noise: 0.35 °C
resolution: 0.2 °C
bias: 0.8 °C
gain error: 0.03
drift: 0.25 °C/hour
enable faults: true
```

Use a new seed and a new experiment number. This is closer to a deployment stress test, but it should not replace the controlled experiments because it is harder to diagnose.

## Parameters in `configs\default.yaml`

The simulator parameters describe the input data. The YAML parameters describe how the pipeline processes and models that data.

### Data and preprocessing parameters

| YAML parameter | Purpose | First values to test |
|---|---|---|
| `common_frequency_hz` | Common time grid | `0.5`, `1.0`, `2.0` |
| `max_interpolation_gap_seconds` | Maximum gap allowed for interpolation | `1`, `2`, `5` |
| `derivative_window` | Causal smoothing window for derivatives | `5`, `7`, `11` |
| `derivative_polyorder` | Polynomial degree for smoothing | `2`, usually keep fixed |
| `lookback_seconds` | Historical context supplied to the model | `15`, `30`, `60`, `120` |

The lookback is particularly important for slow sensors. If the cheap sensor has a 25-second time constant and the model sees only 5 seconds of history, it cannot observe enough of the response to infer the underlying reference temperature. A practical starting rule is to test a lookback several times longer than the expected sensor time constant.

Do not increase `max_interpolation_gap_seconds` simply to eliminate missing values. Large interpolation gaps can manufacture data that was never measured. Use the smallest value that is scientifically justified by the sampling and communication behavior.

### Synchronization parameters

| YAML parameter | Purpose | Interpretation |
|---|---|---|
| `initial_max_lag_seconds` | Search range for lag estimation | Increase only if known timing offsets exceed it |
| `estimate_on_training_only` | Prevent timing leakage | Keep `true` |
| `derivative_smoothing_window` | Smooth signal derivatives before lag estimation | Larger is smoother but may hide short events |
| `minimum_transition_points` | Minimum dynamic evidence for lag estimation | Increase for noisy data if enough transitions exist |
| `allow_fractional_lag` | Permit sub-sample alignment | Usually keep `true` |

Do not tune synchronization on the test partition. Timing alignment is part of preprocessing and must be learned from training data only.

### Physical observer parameters

| YAML parameter | Purpose | First values to test |
|---|---|---|
| `state_space.order` | Number of thermal poles | `1`, `2`, `3` |
| `state_space.process_noise` | How quickly the latent state may change | `0.001`, `0.01`, `0.1` |
| `state_space.measurement_noise` | Assumed observation noise | `0.01`, `0.05`, `0.2` |

Start with order 1 and order 2. Only test order 3 if the data contains clear multi-timescale behavior and the lower orders leave systematic dynamic residuals. A higher order is not automatically better; it can overfit and become unstable outside the training range.

### TCN model parameters

| YAML parameter | Purpose | Values to test |
|---|---|---|
| `model.tcn_blocks` | Number of residual blocks | `2`, `4`, `6` |
| `model.tcn_channels` | Hidden feature width | `16`, `32`, `64` |
| `model.tcn_kernel_size` | Temporal convolution width | `3`, `5`, `7` |
| `model.tcn_dilations` | Receptive-field pattern | `[1,2,4,8]`, `[1,2,4,8,16]` |
| `model.tcn_dropout` | Regularization and epistemic variation | `0.0`, `0.1`, `0.2`, `0.3` |
| `model.residual_limit_c` | Maximum learned correction | `3`, `5`, `10` |

Tune model capacity only after the data and lookback have been chosen. A larger network can memorize the training runs without improving generalization.

### Training parameters

| YAML parameter | Purpose | Values to test |
|---|---|---|
| `training.learning_rate` | Optimizer step size | `0.0003`, `0.001`, `0.003` |
| `training.batch_size` | Samples per optimization step | `32`, `64`, `128` |
| `training.epochs` | Maximum training epochs | `50`, `100`, `200` |
| `training.weight_decay` | Parameter regularization | `0`, `0.0001`, `0.001` |
| `training.patience` | Early stopping patience | `10`, `15`, `25` |
| `training.dynamic_loss_weight` | Penalty for incorrect temporal behavior | `0`, `0.1`, `0.3` |
| `training.physics_loss_weight` | Physical regularization strength | `0`, `0.01`, `0.05` |

The learning rate is usually the first training parameter to inspect if the loss is unstable or does not decrease. Do not immediately increase the network size when the actual problem is an unsuitable learning rate.

### Fault-monitor parameters

| YAML parameter | Purpose | What to change carefully |
|---|---|---|
| `fault_detection.score_window` | Number of samples used for sequence scoring | Larger means less sensitivity to isolated spikes |
| `fault_detection.persistence_count` | Consecutive abnormal samples required | Larger reduces false alarms but delays detection |
| `fault_detection.max_rate_c_per_second` | Maximum allowed rate | Set from physical system limits, not model convenience |
| `fault_detection.max_missing_seconds` | Missing-data tolerance | Set from the data-acquisition system |
| `fault_detection.uncertainty_z_limit` | High-uncertainty threshold | Tune using clean validation/calibration data |
| `fault_detection.nominal_quantile` | Quantile for calibration thresholds | Keep fixed initially; document changes |

Monitoring thresholds should be selected using calibration data and known fault examples when available. Do not set them merely to make the graph look mostly green.

## How to change simulator parameters in `run_pipeline.ps1`

In the generator section of the pipeline, you will see lines such as:

```powershell
python scripts\generate_mock_data.py `
    --output $MockDataFile `
    --runs 12 `
    --duration-seconds 900 `
    --reference-frequency-hz 2 `
    --cheap-frequency-hz 1 `
    --profile mixed `
    --seed 42
```

For a slow-sensor experiment, change it to:

```powershell
python scripts\generate_mock_data.py `
    --output $MockDataFile `
    --runs 12 `
    --duration-seconds 900 `
    --reference-frequency-hz 2 `
    --cheap-frequency-hz 1 `
    --cheap-time-constant-seconds 25 `
    --cheap-transport-delay-seconds 2.0 `
    --cheap-noise-std-c 0.16 `
    --cheap-resolution-c 0.1 `
    --cheap-bias-c 0.45 `
    --cheap-gain-error 0.012 `
    --cheap-drift-c-per-hour 0.08 `
    --profile steps `
    --seed 42
```

When you create `ex006`, save a copy of the changed configuration and record the changed command in:

```text
experiments\10_notes\ex006_notes.md
```

## How to inspect each output

### Validation report

Open:

```powershell
Get-Content .\experiments\02_validation\ex001_raw_validation.json
```

Look for missing columns, invalid timestamps, non-finite values, duplicate timestamps, and unexpected run counts. If validation fails, do not train a model. Fix the data or simulator settings first.

### Characterization summary

Open:

```powershell
Get-Content .\experiments\03_characterization\ex001\summary.csv
```

Important fields include:

```text
raw_bias_mean_c
raw_mae_c
median_cheap_tau_seconds
median_reference_tau_seconds
```

The raw bias tells you whether the cheap sensor consistently reads high or low. The raw MAE is the baseline error that calibration should improve. The time constants and step reports indicate whether the main difficulty is static error or dynamic lag.

An empty `plateaus.csv` is not automatically a failure. It means the generated profile did not contain sufficiently stable regions according to the current plateau criteria. Use `steps.csv` and `summary.csv` for dynamic profiles, or create a separate plateau-focused experiment with longer stable holds.

### Baseline metrics

Open:

```powershell
Get-Content .\experiments\05_baselines\ex001\metrics.json
```

The baseline models tell you how difficult the problem is. If ridge regression performs almost as well as the hybrid model, the problem may be mostly static and a neural network may not be necessary. If ARX or the physical model performs well but the neural model performs poorly, inspect the training and scaling pipeline before increasing model capacity.

The baseline results also protect you from claiming a neural-network improvement that is not real. A more complicated model should beat simple alternatives on the same untouched test conditions, not merely fit the training data better.

### Hybrid evaluation

Open:

```powershell
Get-Content .\experiments\08_evaluations\ex001\metrics.json
```

This evaluates the test partition. Important regression metrics are:

| Metric | Meaning | Desired behavior |
|---|---|---|
| Bias | Mean signed error | Close to zero |
| MAE | Mean absolute error | Lower than raw cheap-sensor MAE |
| RMSE | Penalizes large errors | Lower, especially if large errors matter |
| P95 absolute error | Typical worst-case tail | Lower and stable across runs |
| Max absolute error | Worst observed sample | Should be physically acceptable |
| Rate MAE | Dynamic tracking error | Lower than the uncalibrated signal when dynamics matter |

Do not judge a model using MAE alone. A model may have a good MAE while occasionally making dangerously large errors.

### Final prediction metrics

Open:

```powershell
Get-Content .\experiments\09_predictions\ex001_metrics.json
```

This file includes per-prediction diagnostics and status counts. It should agree broadly with the evaluation report. If the two reports disagree dramatically, check that they use the same dataset partition, model directory, monitor directory, and configuration.

### Visualization

Open:

```powershell
Invoke-Item .\experiments\09_predictions\ex001_calibration.png
```

Inspect the plot in this order:

1. Check whether the timestamps progress correctly and whether there are gaps.
2. Compare the black reference trace with the gray cheap trace.
3. Check whether the status-colored calibrated trace follows the reference.
4. Look at the blue prediction interval. It should widen when the problem is genuinely more uncertain and should not be artificially narrow during difficult transitions.
5. Inspect the residual panel for persistent positive or negative regions.
6. Inspect the uncertainty panel for sudden increases, saturation, or values that do not respond to difficult conditions.

A good average score with visibly poor behavior during transitions is not sufficient for a dynamic calibration system.

## Acceptance criteria

Before accepting an experiment as an improvement, use the following checklist.

### Data quality acceptance

The validation report should show that all required columns exist, timestamps are parseable and ordered within runs, and there are enough finite paired samples. The number of usable windows should not collapse unexpectedly after synchronization and splitting.

### Calibration acceptance

The calibrated MAE should be lower than the uncalibrated cheap-sensor MAE. Bias should be closer to zero. P95 and maximum error should be physically acceptable, not merely the average error. Improvement should appear across multiple runs and conditions, not only in one run.

### Dynamic acceptance

During temperature transitions, the calibrated output should not lag more than the raw cheap signal and should not create implausible jumps. Compare rate error and visually inspect step events. A lower static MAE does not prove dynamic compensation is good.

### Uncertainty acceptance

The nominal interval coverage should be reasonably close to its intended target. With a small test set, coverage will be noisy, so do not interpret a few samples as a precise probability estimate. Interval width must also remain useful: an interval covering everything but spanning an enormous temperature range is not operationally useful.

### Fault-monitor acceptance

Clean runs should not be dominated by `FAULT` or `DEGRADED` statuses. Injected abnormal behavior should produce a detectable status change with acceptable delay. Record both missed detections and false alarms. The right threshold depends on the cost of each type of error.

### Reproducibility acceptance

The random seed, copied configuration, generated CSV, processed partitions, model checkpoint, monitor artifacts, prediction CSV, plot, metrics, and notes must all be stored together under the same experiment identifier.

## How to interpret common outcomes

### Calibrated MAE is worse than raw MAE

First check that the model was evaluated on the correct dataset and that the cheap and reference columns were not swapped. Then check timestamp synchronization, response lag, and whether the model’s lookback is long enough. Inspect the baseline metrics. If ridge or ARX is also poor, the problem may be data alignment or insufficient excitation rather than the neural network.

### Training loss decreases but validation loss gets worse

This indicates overfitting. Try fewer TCN channels, fewer blocks, more dropout, stronger weight decay, shorter training, or more independent runs. Do not select the model using test performance.

### Validation and test results are unexpectedly excellent

Check for leakage. Ensure that runs, not random rows, were split. Check that lag estimation and scaling were fitted using training data only. Verify that a duplicated or nearly identical run did not appear in both train and test.

### Interval coverage is too low

The model is overconfident, the calibration set is not representative, or the deployed conditions differ from calibration conditions. Check interval calibration, residual distributions, and whether the test contains more extreme transitions than the calibration partition.

### Interval width is huge

The model may be uncertain because the data is outside the training range, the residual head is poorly trained, or the calibration residuals contain outliers. Inspect input ranges, fault-like samples, and the monitor report. Do not fix this by simply hiding the interval.

### Too many false `FAULT` statuses

The thresholds may be too strict, the rate limit may not reflect the physical system, the uncertainty limit may be too low, or the status persistence count may be too small. Use clean calibration data to estimate the normal score distribution, then evaluate false-alarm rate before changing thresholds.

### `plateaus.csv` is empty

The current excitation did not contain stable holds that met the plateau criteria. This is a characterization limitation, not necessarily a calibration failure. Use a step or plateau-focused dataset, longer duration, or a copied configuration with an appropriate `plateau_min_seconds` value.

### A model performs well only on the mixed profile

It may be exploiting the trajectory rather than learning a robust sensor relationship. Test it separately on steps, ramps, and random walks. A robust model should be evaluated across conditions it did not see during training.

## Model tuning order

Do not tune everything simultaneously. Use this order:

1. **Make the data credible.** Test bias, gain, noise, resolution, lag, delay, frequency mismatch, drift, and faults separately.
2. **Choose the common frequency and lookback.** These determine the information available to the model.
3. **Compare baselines.** Confirm that the hybrid model has a meaningful reason to exist.
4. **Tune the state-space order.** Try order 1, 2, and 3.
5. **Tune TCN capacity.** Change blocks, channels, kernel, and dilation pattern.
6. **Tune training.** Adjust learning rate, weight decay, dropout, batch size, and patience.
7. **Tune residual and physics constraints.** Ensure learned corrections remain plausible.
8. **Calibrate uncertainty.** Evaluate coverage and interval width.
9. **Tune monitoring.** Evaluate false alarms, misses, persistence, and detection delay.
10. **Run the mixed stress test.** Confirm that the final choice remains useful under combined defects.

At each step, keep the best experiment according to a written criterion. Do not choose the model based on whichever graph looks most attractive.

## How to use the hyperparameter search

Run hyperparameter search only after the sensor data design and lookback have stabilized. Otherwise, the search may optimize a changing target.

First inspect the command interface:

```powershell
python scripts\search_hyperparameters.py --help
```

Use the experiment-specific dataset and configuration. The search should write to an experiment-specific output directory, for example:

```powershell
python scripts\search_hyperparameters.py `
    --input .\experiments\04_datasets\ex006_dataset.npz `
    --config .\experiments\00_configs\ex006_config.yaml `
    --output .\experiments\06_hybrid_models\ex006_search
```

Never place search results in the final model directory unless you have intentionally selected and copied the winning configuration. Keep the search output separate from the final trained artifact.

## What to do after every experiment

After the pipeline finishes, follow this routine:

1. Open the validation report and confirm that the data is usable.
2. Open the characterization summary and record raw bias, raw MAE, and time constants.
3. Open the baseline metrics and note which simple model performed best.
4. Open the hybrid evaluation metrics and compare them against the baselines.
5. Open the prediction graph and inspect transitions, intervals, and status colors.
6. Compare calibrated MAE and P95 error against the baseline experiment.
7. Check interval coverage and interval width.
8. Check status counts and fault-like fractions.
9. Write the changed parameter, the result, and the next decision in the experiment notes.
10. Only then choose the next experiment.

A useful notes template is:

```markdown
# ex006

## Hypothesis

Increasing the cheap-sensor time constant from 8 s to 25 s will make dynamic compensation more important.

## Changed parameters

- cheap-time-constant-seconds: 25
- profile: steps
- all other simulator settings: unchanged from baseline
- model settings: unchanged from baseline
- seed: 42

## Data quality

- Validation: passed
- Usable windows: record here
- Missing or invalid fraction: record here

## Characterization

- Raw bias: record here
- Raw MAE: record here
- Cheap time constant: record here
- Reference time constant: record here

## Results

- Best baseline MAE: record here
- Hybrid MAE: record here
- Hybrid RMSE: record here
- Bias: record here
- P95 absolute error: record here
- Interval coverage: record here
- Mean interval width: record here
- Status counts: record here

## Interpretation

Explain whether the hypothesis was supported.

## Decision

Keep, reject, or repeat with a new change. Explain why.
```

## How to choose the next experiment

Use the result to identify the dominant failure mode.

| Observation | Next experiment |
|---|---|
| Large static bias but good dynamics | Test bias and gain correction; compare ridge against hybrid |
| Large transition error | Increase lookback and test slow time constants or transport delay |
| High noise and narrow intervals | Increase uncertainty calibration focus; inspect interval coverage |
| Good average error but large P95 error | Use more extreme profiles, longer runs, and outlier/fault tests |
| Many false alarms | Recalibrate monitor thresholds using clean calibration data |
| Missed injected faults | Increase fault severity or improve persistence/score settings |
| Baseline equals hybrid | Prefer the simpler model unless the hybrid has a demonstrated dynamic advantage |
| Training good, validation poor | Reduce capacity, increase data diversity, or strengthen regularization |
| Validation good, test poor | Inspect distribution shift, range coverage, and leakage assumptions |
| Plateau report empty | Generate longer stable holds or relax plateau criteria in a copied config |

## Moving from synthetic to real sensor data

Synthetic data is useful for testing the software and verifying whether the model reacts to controlled defects. It cannot prove that the model will work on the physical sensor.

Before using real data, reproduce the same stages with an explicitly documented measurement experiment. Use a trusted reference sensor, record exact timestamps, keep both sensors in the same thermal environment, and include multiple independent runs across the complete intended operating range. Include heating, cooling, transitions of different amplitudes, stable periods, and unexpected disturbances.

When the real-data experiment begins, preserve the raw files permanently. Do not overwrite raw measurements with cleaned data. Store the original acquisition file under the experiment’s mock-data or raw-data directory and create processed artifacts separately.

The reference sensor is not mathematically perfect. Its uncertainty, response time, placement, self-heating, and spatial temperature gradient should be documented. If the two sensors are physically separated, the observed difference may partly reflect a real thermal gradient rather than cheap-sensor error.

## Final decision rule

Select the final model only after it satisfies all of the following:

1. It improves meaningfully over the uncalibrated cheap sensor.
2. It is competitive with or better than the classical baselines.
3. Its improvement persists across independent runs and operating conditions.
4. Its dynamic behavior is physically plausible.
5. Its uncertainty intervals have acceptable coverage and useful width.
6. Its fault monitor has an acceptable false-alarm and missed-detection balance.
7. Its result is reproducible from the saved configuration and raw data.
8. Its complexity is justified by an observable performance benefit.

The word **optimal** should mean optimal according to a predefined objective, such as a weighted combination of test MAE, P95 error, transition error, interval coverage, interval width, false-alarm rate, and inference cost. Without a predefined objective, it is easy to select a model based on whichever metric happens to look best.

## References

[1]: https://www.nist.gov/pml/sensor-science/thermodynamic-metrology/industrial-thermometer-calibrations "NIST Industrial Thermometer Calibrations"

[2]: https://www.mdpi.com/1424-8220/23/17/7347 "Machine-learning calibration of temperature sensors, Sensors"

[3]: https://www.mdpi.com/1424-8220/25/11/3398 "Machine-learning calibration of low-cost environmental temperature sensors, Sensors"

[4]: https://www.mdpi.com/1424-8220/25/18/5932 "Deep-learning calibration and comparison of DNN and LSTM temperature-sensor models, Sensors"

[5]: https://www.mdpi.com/2076-3417/10/7/2322 "Temporal convolutional networks for time-series forecasting, Applied Sciences"

[6]: https://pubmed.ncbi.nlm.nih.gov/12858970/ "ANN-based sensor calibration and response linearization"

[7]: https://www.mdpi.com/1999-5903/16/11/403 "Uncertainty-aware time-series anomaly detection"

[8]: https://github.com/aglo96/Temperature-Sensor-Machine-Learning "Open-source temperature-sensor machine-learning calibration project"

[9]: https://www.sciencedirect.com/science/article/abs/pii/S026322412100645X "Dynamic temperature measurement using a dual-thermocouple one-dimensional CNN"

[10]: https://www.sciencedirect.com/science/article/pii/S2213846324000877 "State-space and Kalman-based thermal compensation study"

[11]: https://www.spiedigitallibrary.org/conference-proceedings-of-spie/14164/141640W/Progress-and-application-of-dynamic-response-improvement-technology-for-thermocouples/10.1117/12.3114283.short "Recent review of dynamic-response improvement for thermocouples"

[12]: https://www.sciencedirect.com/science/article/pii/S1574013725001595 "Survey of Transformer methods for time-series modeling"

[13]: https://www.mdpi.com/1424-8220/25/18/5932 "Recent flexible temperature-sensor calibration study"

[14]: https://www.youtube.com/watch?v=gEkah5utvnY "Practical temperature-sensor calibration seminar"

The scientific principles used in this guide are consistent with traceable calibration practice, dynamic sensor compensation research, time-series validation practice, and uncertainty-aware monitoring. The numerical acceptance ranges should be adapted to the actual sensor, application, and safety requirements rather than copied blindly.
