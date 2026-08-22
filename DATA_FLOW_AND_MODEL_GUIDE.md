# How the Temperature Calibration Pipeline Handles Data and Errors

## 1. The central idea

The project does not simply pass one cheap-sensor value through a neural network. It first converts the raw paired measurements into synchronized, causally ordered time-series examples. It then trains a hybrid model composed of an interpretable thermal state-space baseline and a causal residual temporal convolutional network (TCN).

For every usable time point, the learning target is the reference-sensor temperature. The cheap sensor and its recent history are the inputs. The model therefore learns:

> Given the cheap sensor's recent behavior, what temperature would the reference-quality sensor most likely have measured at this same time?

The model is trained only on the training partition. The validation partition selects the best training epoch, the calibration partition calibrates uncertainty and fault thresholds, and the test partition is kept untouched until final evaluation.

---

## 2. The complete data flow

The normal pipeline is:

```text
Raw paired CSV
    │
    ▼
validate_data.py
    │
    ▼
characterize.py
    │
    ▼
build_dataset.py
    │
    ├── synchronize timestamps and resample each run
    ├── create causal features
    ├── split complete runs into four partitions
    ├── fit the scaler using training runs only
    ├── fit the gray-box thermal baseline using training runs only
    └── create fixed-length history windows
    │
    ├── train.npz          → neural-network fitting
    ├── validation.npz     → epoch selection and early stopping
    ├── calibration.npz    → uncertainty and monitor calibration
    └── test.npz           → final held-out evaluation
    │
    ▼
train_baselines.py
    │
    ▼
train_hybrid.py
    │
    ▼
calibrate_monitor.py
    │
    ▼
evaluate.py
    │
    ▼
predict_real_data.py
    │
    ├── prediction CSV
    ├── scientific metrics JSON
    └── status-colored visualization PNG
```

The mock-data generator is not part of the real-data pipeline. It is only used when creating synthetic development experiments.

---

## 3. What the raw CSV must contain

For the SensEURCity temperature experiment, the cleaned CSV uses these four columns:

| Column | Meaning | Role |
|---|---|---|
| `timestamp` | UTC measurement time | Determines ordering and sampling interval. |
| `cheap_temperature_c` | Sensirion SHT31 temperature | Main input signal to be calibrated. |
| `reference_temperature_c` | Reference-station temperature | Supervised learning target. |
| `run_id` | Independent continuous run identifier | Prevents data leakage between partitions. |

A `run_id` is important. It identifies a continuous deployment or experiment segment. The splitter assigns whole runs to partitions; it does not randomly scatter individual rows from the same run across training and testing.

---

## 4. Stage 1: validation

`validate_data.py` reads the CSV using the column names in the YAML configuration. It checks whether the required columns exist, whether timestamps can be parsed, whether timestamps are ordered, whether there are duplicate timestamps, whether values are numeric, whether important values are missing, and whether the run structure is usable.

Validation does not train anything. It is an input-quality gate. If validation fails, the correct action is to fix the CSV or configuration rather than continuing with training.

The validation output is saved as a JSON report. In the real-data experiment tree, it is stored under a path similar to:

```text
experiment_real_data\01_validation\ex_real001_raw_validation.json
```

---

## 5. Stage 2: characterization

`characterize.py` describes the physical behavior of the two sensors before the neural network is trained. It calculates quantities such as:

| Quantity | Interpretation |
|---|---|
| Raw bias | Average cheap-sensor value minus reference value. |
| MAE and RMSE | Typical and larger calibration errors before correction. |
| Step response | How the sensors behave during transitions. |
| Estimated time constant | How quickly a sensor reacts to changes. |
| Plateau behavior | Whether a sensor settles consistently during stable periods. |
| Run-level summaries | Whether the behavior changes between deployment segments. |

This stage is diagnostic. It does not modify the raw CSV and does not train the TCN. It helps determine whether the data contains enough temperature variation and whether the selected lookback period is sensible.

---

## 6. Stage 3: synchronization and resampling

`build_dataset.py` first loads the validated table and resamples every run onto a common time grid. The SensEURCity configuration uses approximately one sample every 60 seconds:

```yaml
input_frequency_hz: 0.0166666666666667
common_frequency_hz: 0.0166666666666667
```

The time step is therefore:

```text
1 / 0.0166667 ≈ 60 seconds
```

Each run is processed independently. The code never joins separate runs into one continuous signal. Duplicate timestamps inside a run are removed, and interpolation is only allowed across gaps no longer than the configured limit:

```yaml
max_interpolation_gap_seconds: 600.0
```

This means a short missing interval can be interpolated, but a long outage is left as missing rather than being filled with an unrealistic long bridge.

The current synchronization implementation estimates a cheap-versus-reference transition lag for initialization and diagnostic purposes. The primary neural input is still the recent cheap-sensor history, so the model can learn residual delay behavior from the time window.

---

## 7. Stage 4: causal feature creation

The project does not give the TCN only the raw cheap temperature. It creates a feature vector at every common-grid time point. For the temperature configuration, the main features are:

| Feature | Purpose |
|---|---|
| `cheap_temperature_c` | Current cheap-sensor value. |
| `cheap_temperature_c_smooth` | Trailing, causal smoothed value. |
| `cheap_temperature_c_rate` | Approximate temperature rate of change. |
| `cheap_temperature_c_acceleration` | Approximate change in the rate. |
| `cheap_missing` | Indicates whether the original cheap measurement was missing. |
| `seconds_since_cheap_observation` | Indicates how old the last real cheap measurement is. |
| `physical_baseline_c` | Output of the fitted gray-box thermal model. |

The smoothing is trailing rather than centered. This is important: a centered filter would use future measurements and would create information leakage in a real-time deployment scenario.

Missing cheap values are interpolated for feature continuity when possible, but the model also receives `cheap_missing` and `seconds_since_cheap_observation`, so it can distinguish a measured value from an imputed value.

---

## 8. How the data is divided before training

The YAML file specifies the intended partition fractions:

```yaml
splits:
  train_fraction: 0.60
  validation_fraction: 0.20
  calibration_fraction: 0.10
  test_fraction: 0.10
```

These are **group fractions**, not guaranteed row fractions. The project divides complete `run_id` groups, not individual rows. This is the correct approach for time-series calibration because randomly placing neighboring rows in both training and test sets would allow the model to see nearly identical conditions during training and testing.

| Partition | Intended fraction | Used for |
|---|---:|---|
| Train | 60% of groups | Fits the thermal baseline, feature scaler, and neural-network weights. |
| Validation | 20% of groups | Chooses the best neural-network epoch and controls early stopping. |
| Calibration | 10% of groups | Fits conformal prediction intervals and monitor thresholds after training. |
| Test | 10% of groups | Final held-out performance measurement only. |

The splitter requires at least four complete groups. Because groups are indivisible, the actual percentages can differ from the YAML values when there are only a few runs.

For example, the SensEURCity sample contains eight run groups. A typical integer allocation is four training groups, two validation groups, one calibration group, and one test group. That corresponds to approximately:

| Partition | Example number of groups | Example group percentage |
|---|---:|---:|
| Train | 4 | 50.0% |
| Validation | 2 | 25.0% |
| Calibration | 1 | 12.5% |
| Test | 1 | 12.5% |

The exact assignment is randomized using the configured seed and recorded in:

```text
03_datasets\ex_real001_dataset_files\split_manifest.json
```

Always inspect this file to see which actual `run_id` values went into each partition.

Because run lengths may differ, the row percentages can differ even more from the intended fractions. The test percentage should therefore be described as “one held-out group” or “the test groups,” not assumed to be exactly 10% of rows.

---

## 9. How leakage is prevented

The pipeline deliberately fits data-dependent transformations using training groups only:

1. The feature scaler is fitted only on training groups.
2. The physical gray-box baseline is fitted only on training groups.
3. The neural network sees the training partition for weight updates.
4. The validation partition is used for model selection but not gradient updates.
5. The conformal interval and fault thresholds are fitted on the calibration partition.
6. The test partition is not used to fit any component.

The common-grid resampling is performed run by run before the split. For the prepared real dataset, the primary values are already complete and approximately minute-spaced, so interpolation is not expected to materially affect the SensEURCity result.

---

## 10. Stage 5: feature scaling and physical-baseline fitting

After splitting, `build_dataset.py` fits a `StandardScaler` using only the training rows. The scaler transforms the feature channels to comparable numerical scales so that the neural optimizer is not dominated by one feature simply because it has a larger numerical magnitude.

Next, the gray-box thermal model is fitted only on training cheap/reference pairs. Its output is calculated causally for every run, but its parameters were learned only from training runs. The baseline is then standardized using the training mean and standard deviation.

The resulting objects are stored in the dataset directory:

```text
feature_transformer.joblib
state_space.joblib
metadata.json
split_manifest.json
```

---

## 11. Stage 6: lookback windows

The model does not train on a single isolated row. It trains on a sequence of recent rows called a lookback window.

For SensEURCity:

```yaml
lookback_seconds: 1800.0
common_frequency_hz: 0.0166666666666667
```

Therefore:

```text
lookback_samples = 1800 seconds × 0.0166667 samples/second ≈ 30 samples
```

Each training example contains approximately 30 minutes of recent history. The target `y` is the reference temperature at the final time point of that window. The window contains the cheap-sensor features from the preceding history and the current endpoint.

If a run has 1,000 rows and the lookback is 30 samples, it can produce approximately 971 windows before invalid rows are removed. Windows are never allowed to cross a `run_id` boundary.

The saved partition files are:

```text
train.npz
validation.npz
calibration.npz
test.npz
```

Each contains arrays such as `x`, `y`, timestamps, group IDs, feature names, and the raw cheap endpoint value.

---

## 12. The gray-box physics branch

The physical branch is implemented by `MultiPoleThermalModel` in `models/state_space.py`. It is a low-order thermal-response approximation rather than a complete thermodynamics simulation.

The cheap sensor is passed through one or more causal low-pass states. Each state follows the form:

```text
state[t] = alpha × state[t-1] + (1-alpha) × cheap[t]
```

The value of `alpha` corresponds to a thermal time constant. A slow pole changes gradually and represents slow sensor or environmental response. A faster pole reacts more quickly. The model combines the raw cheap value and the filtered states with learned coefficients to produce a physically interpretable baseline.

For the current configuration:

```yaml
state_space:
  order: 2
  process_noise: 0.05
  measurement_noise: 0.30
```

`order: 2` means that two filtered thermal states are used. The fit constrains time constants to physically useful ranges so that the optimizer does not produce unstable or nonsensical poles.

The physical branch helps in three ways:

1. It provides a smooth, causal estimate before the neural correction.
2. It gives the neural network a physically meaningful anchor instead of forcing it to learn the entire temperature relationship from zero.
3. It captures slow thermal lag and sensor response behavior with interpretable parameters.

The gray-box prediction is stored as `physical_baseline_c` and becomes one of the hybrid model's input channels.

### Important implementation detail

The current hybrid architecture uses physics as an explicit baseline and input feature. The configuration contains `physics_loss_weight`, but the current training loop does not pass a separate physics penalty into the loss. Therefore, the present implementation is physics-informed through the state-space baseline and bounded residual architecture, not through a separately activated physics-loss term.

Similarly, the loss function contains support for a dynamic penalty when previous predictions and targets are supplied, but the current training loop does not supply those previous values. The active training loss is therefore the probabilistic Student-t loss plus the robust Huber loss described below.

---

## 13. The hybrid neural model

The neural model is `HybridResidualTCN`. Its basic equation is:

```text
calibrated_temperature
    = physical_baseline
    + neural_residual_correction
```

The causal TCN reads the entire lookback window. Dilated convolutions allow it to see both short-term changes and longer thermal history without using future values.

The neural network produces two outputs:

| Output | Meaning |
|---|---|
| Mean | The model's calibrated temperature estimate. |
| Scale | The model's predicted uncertainty or noise scale. |

The residual correction is bounded with a hyperbolic tangent and `residual_limit_c`. This prevents the neural branch from making an unlimited correction when it encounters a strange input.

For the SensEURCity configuration:

```yaml
model:
  tcn_blocks: 4
  tcn_channels: 32
  tcn_kernel_size: 3
  tcn_dilations: [1, 2, 4, 8]
  tcn_dropout: 0.10
  residual_limit_c: 20.0
  output_distribution: student_t
```

The TCN is therefore not asked to replace the physical model. It learns the remaining bias, nonlinear behavior, transient error, and context-dependent correction.

---

## 14. How training handles errors

During training, the network compares its predicted mean with the reference target. The current loss has two active components.

### 14.1 Student-t probabilistic loss

The Student-t negative log-likelihood rewards two things simultaneously:

1. The predicted mean should be close to the reference temperature.
2. The predicted uncertainty scale should be large enough when the example is difficult, but not unnecessarily large everywhere.

The Student-t distribution is more tolerant of occasional large residuals than a purely Gaussian likelihood. This is useful because real sensor data can contain spikes, imperfect synchronization, installation effects, and unusual transitions.

### 14.2 Huber regression loss

The Huber component behaves approximately like squared error for small residuals and approximately like absolute error for large residuals. Consequently, one abnormal point does not dominate the entire training objective.

The configuration uses:

```yaml
training:
  huber_delta: 0.50
```

The model still tries to fit difficult points, but large errors have controlled influence.

### 14.3 What happens to an error after training

A residual is not automatically fed back to change the model weights during prediction. After training, it is used for reporting and monitoring:

```text
reference temperature - calibrated prediction = residual/error
```

The error is used to calculate bias, MAE, RMSE, P95 error, interval coverage, and other diagnostics when a reference label is available. The monitor uses uncertainty and cheap-sensor integrity signals to assign statuses, but it does not retrain the network online.

---

## 15. Training and validation behavior

`train_hybrid.py` loads `train.npz` and `validation.npz`. In each epoch, the model processes training windows in batches. The optimizer updates the weights using only the training batches.

After each training epoch, the model is evaluated on the validation partition with gradients disabled. If validation loss improves, that model checkpoint is saved as the best model. If validation loss fails to improve for `patience` epochs, training stops early.

For the current configuration:

```yaml
training:
  batch_size: 128
  epochs: 100
  learning_rate: 0.001
  weight_decay: 0.0001
  gradient_clip_norm: 1.0
  patience: 15
```

Gradient clipping limits unusually large optimizer updates. Weight decay discourages unnecessarily complex weights. Early stopping reduces overfitting to the training groups.

The important output is:

```text
05_hybrid_models\ex_real001\best.pt
```

The training history is stored in `best.history.json`, allowing you to compare training and validation loss curves.

---

## 16. What happens after the neural network is trained

Training the neural network is not the final step. The following post-training stages are important.

### 16.1 Monitor calibration: `calibrate_monitor.py`

This script loads the separate calibration partition. It does not change the neural-network weights.

It first predicts the calibration targets and fits conformal prediction intervals. The interval is then used to produce lower and upper bounds around future predictions. The calibration partition determines how wide those bounds need to be to achieve approximately the desired empirical coverage.

The script also calculates a normalized residual score:

```text
absolute calibration residual / predicted uncertainty scale
```

It chooses a high nominal quantile of those scores as a threshold. It separately calculates a sequence-reconstruction threshold from the cheap sensor's recent behavior. The resulting thresholds are saved in:

```text
06_monitors\ex_real001\conformal.json
06_monitors\ex_real001\monitor.json
```

### 16.2 Fault detection

During inference, `detect_faults` checks several signals:

| Check | What it detects |
|---|---|
| Range check | Values outside configured physical bounds. |
| Rate check | Changes faster than the permitted physical rate. |
| Sequence score | Spikes or local inconsistencies in the cheap signal. |
| Uncertainty check | Unusually large or non-finite predicted uncertainty. |
| Persistence check | Repeated evidence over consecutive samples. |

The status logic is intentionally persistent. A single suspicious point generally becomes `DEGRADED`; repeated evidence for at least the configured persistence count becomes `FAULT`.

For SensEURCity:

```yaml
fault_detection:
  range_min_c: -40.0
  range_max_c: 60.0
  max_rate_c_per_second: 0.02
  score_window: 5
  persistence_count: 3
  uncertainty_z_limit: 4.0
```

These are monitoring thresholds, not training labels. A `FAULT` status does not automatically correct the cheap sensor or retrain the model. It tells the downstream application that the current result should be treated cautiously or investigated.

### 16.3 Evaluation: `evaluate.py`

This script loads the untouched test partition and calculates final performance. It reports ordinary regression metrics, dynamic-rate metrics, interval metrics, and monitor status statistics.

The test result is the closest estimate of how the entire trained-and-calibrated system performs on unseen run groups. It is not used to update the model, scaler, physical baseline, interval, or fault thresholds.

### 16.4 Prediction and visualization: `predict_real_data.py`

The real-data predictor loads `test.npz`, the trained hybrid model, and the calibrated monitor. It writes:

```text
predictions.csv
calibration.png
metrics.json
```

The CSV contains the cheap signal, reference label, calibrated estimate, uncertainty, interval limits, residual, rates, fault diagnostics, and status. The plot shows the reference and cheap traces, the calibrated trace colored by status, the prediction band, residuals, uncertainty, and a scientific summary panel.

For a truly unlabeled deployment stream, the model can still generate calibrated values, intervals, and statuses. It cannot calculate reference-based MAE or RMSE until a reference measurement becomes available.

---

## 17. What each script does

| Script | Main responsibility | Uses labels? | Changes model weights? |
|---|---|---:|---:|
| `generate_mock_data.py` | Creates synthetic development data only. | Creates them | No |
| `validate_data.py` | Checks raw CSV integrity and schema. | Reads them | No |
| `characterize.py` | Measures bias, response, lag, plateaus, and steps. | Uses reference | No |
| `build_dataset.py` | Synchronizes data, creates features, splits groups, fits scaler and thermal baseline, creates windows. | Uses reference | Fits scaler/baseline only |
| `train_baselines.py` | Trains classical comparison models. | Uses train targets | Fits baseline models |
| `train_hybrid.py` | Trains the physical-baseline-plus-TCN model. | Uses train targets | Yes, neural weights |
| `calibrate_monitor.py` | Fits conformal intervals and anomaly thresholds. | Uses calibration targets | No neural retraining |
| `evaluate.py` | Measures final held-out test performance. | Uses test labels | No |
| `predict_real_data.py` | Generates prediction CSV, plot, metrics, and statuses. | Uses labels for test metrics | No |

The reusable source modules underneath the scripts have corresponding roles:

| Module | Responsibility |
|---|---|
| `io/loaders.py` | Reads and validates the raw table. |
| `preprocessing/synchronization.py` | Common-grid resampling and lag estimation. |
| `preprocessing/features.py` | Causal features, scaling support, and lookback windows. |
| `preprocessing/splits.py` | Group-wise train/validation/calibration/test allocation. |
| `models/state_space.py` | Interpretable low-order thermal baseline. |
| `models/hybrid.py` | Baseline plus bounded TCN residual and uncertainty output. |
| `training/losses.py` | Student-t probabilistic loss and robust Huber loss. |
| `monitoring/uncertainty.py` | Conformal interval calibration. |
| `monitoring/faults.py` | Range, rate, sequence, uncertainty, and persistence checks. |
| `evaluation/metrics.py` | Regression, dynamic, and interval metrics. |

---

## 18. The most important interpretation

The project is not currently a self-correcting online controller. It is an offline-trained calibration and monitoring system:

```text
historical paired data
    → train model
    → calibrate uncertainty and faults
    → apply model to new cheap-sensor data
    → output calibrated value, interval, and status
```

When a reference sensor is present during testing, the system can measure its actual error. During deployment without a reference sensor, it can estimate uncertainty and flag suspicious cheap-sensor behavior, but it cannot know the exact true error with certainty.

The physical model is an interpretable thermal prior. The TCN learns the remaining correction from data. The uncertainty model estimates how confident the prediction is. The monitor converts abnormal values and uncertainty into operational statuses. These are complementary functions, not interchangeable ones.

---

## 19. What to inspect after every experiment

After running a real-data experiment, inspect the following files in order:

1. `01_validation\ex_real###_raw_validation.json` to confirm the raw input is valid.
2. `02_characterization\ex_real###\summary.csv` to understand raw bias, MAE, and dynamics.
3. `03_datasets\ex_real###_dataset_files\split_manifest.json` to see the exact run allocation.
4. `05_hybrid_models\ex_real###\best.history.json` to compare training and validation loss.
5. `06_monitors\ex_real###\monitor.json` to inspect thresholds and calibration coverage.
6. `07_evaluations\ex_real###\metrics.json` to assess the untouched test partition.
7. `08_predictions\ex_real###_calibration.png` to inspect traces, residuals, intervals, and statuses.
8. `09_notes\ex_real###_notes.md` to preserve the complete experiment record.

The most important warning sign is not necessarily a large training loss. Look for a large gap between training and validation loss, a test error much worse than validation error, poor interval coverage, excessive `DEGRADED` or `FAULT` statuses, or a plot showing that the calibrated line is unstable during transitions.

## 20. Current configuration summary for SensEURCity

| Parameter | Current value | Meaning |
|---|---:|---|
| Common frequency | 0.0166667 Hz | One sample every approximately 60 seconds. |
| Lookback | 1,800 seconds | Approximately 30 minutes of history. |
| Train fraction target | 60% of groups | Neural-network fitting. |
| Validation fraction target | 20% of groups | Early stopping and checkpoint selection. |
| Calibration fraction target | 10% of groups | Conformal intervals and monitor thresholds. |
| Test fraction target | 10% of groups | Final held-out evaluation. |
| State-space order | 2 | Two causal thermal-response states. |
| TCN blocks | 4 | Dilated temporal convolution depth. |
| TCN channels | 32 | Hidden feature width. |
| Residual limit | 20 °C | Maximum bounded neural correction. |
| Nominal interval target | 95% | Conformal prediction interval target. |
| Fault persistence | 3 samples | Consecutive evidence required for `FAULT`. |

Remember that the actual group percentages depend on the number and sizes of `run_id` groups. The `split_manifest.json` file is the authoritative record for each experiment.
