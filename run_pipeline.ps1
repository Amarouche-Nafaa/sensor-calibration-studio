# ============================================================
# Mock-data experiment parameters. MUST stay at the very top
# of the file: PowerShell requires param() first.
# Override from the command line, e.g.:
#   ./run_pipeline.ps1 -ExperimentNumber "002"
# ============================================================
param(
    [string]$ExperimentNumber = "004",
    [string]$SourceConfigRelativePath = "configs\default.yaml",
    [int]$MockRuns = 12,
    [int]$MockDurationSeconds = 900,
    [string]$MockProfile = "mixed",
    [int]$MockSeed = 42,
    [switch]$EnableFaults
)

# Stop immediately if any command fails.
$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$ExperimentId = "ex_mock_$ExperimentNumber"

# Make sure the script runs from the project root, even if launched from another directory.
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
Set-Location $ProjectRoot

if (-not (Test-Path -LiteralPath $SourceConfigRelativePath)) {
    $SourceConfigRelativePath = Join-Path $ProjectRoot $SourceConfigRelativePath
}
$SourceConfig = Join-Path $ProjectRoot $SourceConfigRelativePath
if (-not (Test-Path -LiteralPath $SourceConfig -PathType Leaf)) {
    throw "Configuration file not found: $SourceConfig"
}

# ============================================================
# Mock-data experiment folder tree.
# Mirrors experiment_real_data 1:1 except for 01_mock_data,
# which holds the generated synthetic CSV.
# ============================================================
$ExperimentsRoot = Join-Path $ProjectRoot "experiments"
$ConfigDir = Join-Path $ExperimentsRoot "00_configs"
$MockDataDir = Join-Path $ExperimentsRoot "01_mock_data"
$ValidationDir = Join-Path $ExperimentsRoot "02_validation"
$CharacterizationDir = Join-Path $ExperimentsRoot "03_characterization"
$DatasetDir = Join-Path $ExperimentsRoot "04_datasets"
$BaselinesDir = Join-Path $ExperimentsRoot "05_baselines"
$HybridModelsDir = Join-Path $ExperimentsRoot "06_hybrid_models"
$MonitorsDir = Join-Path $ExperimentsRoot "07_monitors"
$EvaluationsDir = Join-Path $ExperimentsRoot "08_evaluations"
$PredictionsDir = Join-Path $ExperimentsRoot "09_predictions"
$NotesDir = Join-Path $ExperimentsRoot "09_notes"

# ============================================================
# Experiment-specific output paths.
# ============================================================
$ExperimentConfig = Join-Path $ConfigDir "${ExperimentId}_config.yaml"
$MockDataFile = Join-Path $MockDataDir "${ExperimentId}_mock_data.csv"
$ValidationFile = Join-Path $ValidationDir "${ExperimentId}_raw_validation.json"
$CharacterizationOutput = Join-Path $CharacterizationDir $ExperimentId
$DatasetFile = Join-Path $DatasetDir "${ExperimentId}_dataset.npz"
$DatasetFilesDir = Join-Path $DatasetDir "${ExperimentId}_dataset_files"
$BaselinesOutput = Join-Path $BaselinesDir $ExperimentId
$HybridOutput = Join-Path $HybridModelsDir $ExperimentId
$MonitorOutput = Join-Path $MonitorsDir $ExperimentId
$EvaluationOutput = Join-Path $EvaluationsDir $ExperimentId
$PredictionCsv = Join-Path $PredictionsDir "${ExperimentId}_predictions.csv"
$PredictionPlot = Join-Path $PredictionsDir "${ExperimentId}_calibration.png"
$PredictionMetrics = Join-Path $PredictionsDir "${ExperimentId}_metrics.json"
$PredictionExplorer = Join-Path $PredictionsDir "${ExperimentId}_explorer.html"
$NotesFile = Join-Path $NotesDir "${ExperimentId}_notes.md"

# ============================================================
# Overwrite-safe cleanup for this exact experiment ID.
# Rerunning the same ID replaces its prior artifacts without
# touching other experiment IDs.
# ============================================================
$ExperimentPathsToRemove = @(
    $ExperimentConfig,
    $MockDataFile,
    $ValidationFile,
    $CharacterizationOutput,
    $DatasetFile,
    $DatasetFilesDir,
    $BaselinesOutput,
    $HybridOutput,
    $MonitorOutput,
    $EvaluationOutput,
    $PredictionCsv,
    $PredictionPlot,
    $PredictionMetrics,
    $PredictionExplorer,
    $NotesFile
)

foreach ($PathToRemove in $ExperimentPathsToRemove) {
    if (Test-Path -LiteralPath $PathToRemove) {
        Write-Host "Replacing existing artifact: $PathToRemove" -ForegroundColor Yellow
        Remove-Item -LiteralPath $PathToRemove -Recurse -Force -ErrorAction Stop
    }
}

$ExperimentOutputDirectories = @(
    $ConfigDir,
    $MockDataDir,
    $ValidationDir,
    $CharacterizationDir,
    $DatasetDir,
    $BaselinesDir,
    $HybridModelsDir,
    $MonitorsDir,
    $EvaluationsDir,
    $PredictionsDir,
    $NotesDir
)
foreach ($OutputDirectory in $ExperimentOutputDirectories) {
    if (Test-Path -LiteralPath $OutputDirectory -PathType Container) {
        Get-ChildItem -LiteralPath $OutputDirectory -Force -ErrorAction Stop |
            Where-Object { $_.Name -like "${ExperimentId}*" } |
            ForEach-Object {
                Write-Host "Replacing same-ID output: $($_.FullName)" -ForegroundColor Yellow
                Remove-Item -LiteralPath $_.FullName -Recurse -Force -ErrorAction Stop
            }
    }
}

# ============================================================
# Create the folder structure.
# ============================================================
$DirectoriesToCreate = @(
    $ExperimentsRoot,
    $ConfigDir,
    $MockDataDir,
    $ValidationDir,
    $CharacterizationDir,
    $DatasetDir,
    $BaselinesDir,
    $HybridModelsDir,
    $MonitorsDir,
    $EvaluationsDir,
    $PredictionsDir,
    $NotesDir,
    $CharacterizationOutput,
    $BaselinesOutput,
    $HybridOutput,
    $MonitorOutput,
    $EvaluationOutput
)

foreach ($Directory in $DirectoriesToCreate) {
    New-Item -ItemType Directory -Path $Directory -Force | Out-Null
}

# Save the exact configuration used by this experiment.
Copy-Item -LiteralPath $SourceConfig -Destination $ExperimentConfig

Write-Host "==============================================" -ForegroundColor Green
Write-Host "Starting mock-data experiment $ExperimentId" -ForegroundColor Green
Write-Host "Generated data: $MockDataFile" -ForegroundColor Green
Write-Host "==============================================" -ForegroundColor Green

# ============================================================
# 0. Generate synthetic paired-sensor data.
# The generator writes a schema-compatible CSV with known
# injected sensor errors; every later stage is identical to
# the real-data pipeline.
# ============================================================
Write-Host "0. Generating mock data..." -ForegroundColor Cyan
$GeneratorArgs = @(
    "scripts\generate_mock_data.py",
    "--output", $MockDataFile,
    "--runs", $MockRuns,
    "--duration-seconds", $MockDurationSeconds,
    "--profile", $MockProfile,
    "--seed", $MockSeed
)
if ($EnableFaults) { $GeneratorArgs += "--enable-faults" }
& $Python @GeneratorArgs
if($LASTEXITCODE -ne 0){ throw "Mock data generation failed with exit code $LASTEXITCODE" }

# ============================================================
# 1. Validate the generated raw data.
# ============================================================
Write-Host "1. Validating raw data..." -ForegroundColor Cyan
& $Python scripts\validate_data.py `
    --input $MockDataFile `
    --config $ExperimentConfig `
    --output $ValidationFile
if($LASTEXITCODE -ne 0){ throw "Validation failed with exit code $LASTEXITCODE" }

# ============================================================
# 2. Characterize sensor behavior.
# ============================================================
Write-Host "2. Characterizing sensors..." -ForegroundColor Cyan
& $Python scripts\characterize.py `
    --input $MockDataFile `
    --config $ExperimentConfig `
    --output $CharacterizationOutput
if($LASTEXITCODE -ne 0){ throw "Characterization failed with exit code $LASTEXITCODE" }

# ============================================================
# 3. Synchronize, scale, split, and build model windows.
# ============================================================
Write-Host "3. Building synchronized dataset..." -ForegroundColor Cyan
& $Python scripts\build_dataset.py `
    --input $MockDataFile `
    --config $ExperimentConfig `
    --output $DatasetFile
if($LASTEXITCODE -ne 0){ throw "Dataset build failed with exit code $LASTEXITCODE" }

# ============================================================
# 3b. Profile training support and partition coverage.
# ============================================================
$SupportProfile = Join-Path $EvaluationsDir "${ExperimentId}_training_support.json"
Write-Host "3b. Profiling training support and OOD coverage..." -ForegroundColor Cyan
& $Python scripts\support_diagnostics.py `
    --dataset-dir $DatasetFilesDir `
    --output $SupportProfile
if($LASTEXITCODE -ne 0){ throw "Training-support diagnostics failed with exit code $LASTEXITCODE" }

# ============================================================
# 4. Train classical baseline models.
# ============================================================
Write-Host "4. Training baseline models..." -ForegroundColor Cyan
& $Python scripts\train_baselines.py `
    --input $DatasetFile `
    --config $ExperimentConfig `
    --output $BaselinesOutput
if($LASTEXITCODE -ne 0){ throw "Baseline training failed with exit code $LASTEXITCODE" }

# ============================================================
# 5. Train the hybrid thermal-observer plus TCN model.
# Mode (hybrid / no_physics / physical_only) comes from the
# config's ablation section, exactly like the real pipeline.
# ============================================================
Write-Host "5. Training hybrid model..." -ForegroundColor Cyan
& $Python scripts\train_hybrid.py `
    --input $DatasetFile `
    --config $ExperimentConfig `
    --output $HybridOutput
if($LASTEXITCODE -ne 0){ throw "Hybrid training failed with exit code $LASTEXITCODE" }

# ============================================================
# 6. Calibrate uncertainty intervals and fault thresholds.
# ============================================================
Write-Host "6. Calibrating monitor..." -ForegroundColor Cyan
& $Python scripts\calibrate_monitor.py `
    --input $DatasetFile `
    --model $HybridOutput `
    --config $ExperimentConfig `
    --output $MonitorOutput
if($LASTEXITCODE -ne 0){ throw "Monitor calibration failed with exit code $LASTEXITCODE" }

# ============================================================
# 7. Evaluate on the untouched test partition.
# ============================================================
Write-Host "7. Evaluating model..." -ForegroundColor Cyan
& $Python scripts\evaluate.py `
    --input $DatasetFile `
    --model $HybridOutput `
    --config $ExperimentConfig `
    --output $EvaluationOutput
if($LASTEXITCODE -ne 0){ throw "Evaluation failed with exit code $LASTEXITCODE" }

# ============================================================
# 8. Generate final CSV, plot, and scientific metrics report.
# predict.py is the generic predictor used for mock data;
# predict_real_data.py is the real-tree equivalent.
# ============================================================
Write-Host "8. Generating final predictions and visualization..." -ForegroundColor Cyan
$TestWindows = Join-Path $DatasetFilesDir "test.npz"

& $Python scripts\predict.py `
    --windows $TestWindows `
    --model $HybridOutput `
    --monitor $MonitorOutput `
    --output $PredictionCsv `
    --plot $PredictionPlot `
    --metrics $PredictionMetrics
if($LASTEXITCODE -ne 0){ throw "Prediction stage failed with exit code $LASTEXITCODE" }

# ============================================================
# 8b. Annotate predictions with training-support and OOD flags.
# ============================================================
Write-Host "8b. Adding training-support/OOD diagnostics..." -ForegroundColor Cyan
& $Python scripts\annotate_ood.py `
    --windows $TestWindows `
    --profile $SupportProfile `
    --predictions $PredictionCsv `
    --metrics $PredictionMetrics
if($LASTEXITCODE -ne 0){ throw "OOD annotation failed with exit code $LASTEXITCODE" }

# ============================================================
# 8c. Export the interactive HTML calibration explorer.
# ============================================================
Write-Host "8c. Exporting interactive HTML explorer..." -ForegroundColor Cyan
& $Python scripts\export_interactive_plot.py `
    --predictions $PredictionCsv `
    --output $PredictionExplorer
if($LASTEXITCODE -ne 0){ throw "Interactive explorer export failed with exit code $LASTEXITCODE" }

# ============================================================
# 8d. Append this experiment to the project results index.
# ============================================================
Write-Host "8d. Updating experiments_index.csv..." -ForegroundColor Cyan
& $Python scripts\build_results_index.py --append $PredictionMetrics --tree mock

# ============================================================
# 9. Create a notes file containing all calculated results.
# ============================================================
if (-not (Test-Path -LiteralPath $NotesFile)) {
    $ResultLines = @()

    function Add-ResultHeading {
        param([string]$Title)
        $script:ResultLines += ""
        $script:ResultLines += "### $Title"
    }

    function Add-JsonArtifact {
        param(
            [string]$Title,
            [string]$Path
        )
        Add-ResultHeading $Title
        if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
            $script:ResultLines += "Not found: $Path"
            return
        }
        try {
            $JsonObject = Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json
            $script:ResultLines += ($JsonObject | ConvertTo-Json -Depth 30)
        }
        catch {
            $script:ResultLines += "Could not parse ${Path}: $($_.Exception.Message)"
            $script:ResultLines += (Get-Content -LiteralPath $Path -Raw -Encoding UTF8)
        }
    }

    function Add-CsvArtifact {
        param(
            [string]$Title,
            [string]$Path
        )
        Add-ResultHeading $Title
        if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
            $script:ResultLines += "Not found: $Path"
            return
        }
        $script:ResultLines += (Get-Content -LiteralPath $Path -Raw -Encoding UTF8).TrimEnd()
    }

    Add-ResultHeading "Input and configuration"
    $ResultLines += "mock_data_csv: $MockDataFile"
    $ResultLines += "source_configuration: $SourceConfig"
    $ResultLines += "copied_experiment_configuration: $ExperimentConfig"
    $ResultLines += "mock_settings: runs=$MockRuns duration_seconds=$MockDurationSeconds profile=$MockProfile seed=$MockSeed faults=$EnableFaults"

    Add-JsonArtifact -Title "Validation report" -Path $ValidationFile
    Add-CsvArtifact -Title "Characterization summary" -Path (Join-Path $CharacterizationOutput "summary.csv")
    Add-CsvArtifact -Title "Characterization steps" -Path (Join-Path $CharacterizationOutput "steps.csv")
    Add-CsvArtifact -Title "Characterization plateaus" -Path (Join-Path $CharacterizationOutput "plateaus.csv")
    Add-JsonArtifact -Title "All baseline model metrics" -Path (Join-Path $BaselinesOutput "metrics.json")
    Add-JsonArtifact -Title "Hybrid training history" -Path (Join-Path $HybridOutput "best.history.json")
    Add-JsonArtifact -Title "Hybrid model configuration" -Path (Join-Path $HybridOutput "model_config.json")
    Add-JsonArtifact -Title "Conformal uncertainty calibration" -Path (Join-Path $MonitorOutput "conformal.json")
    Add-JsonArtifact -Title "Fault monitor configuration" -Path (Join-Path $MonitorOutput "monitor.json")
    Add-JsonArtifact -Title "Held-out evaluation metrics" -Path (Join-Path $EvaluationOutput "metrics.json")
    Add-JsonArtifact -Title "Prediction metrics" -Path $PredictionMetrics

    $ResultsText = $ResultLines -join [Environment]::NewLine

    @"
# $ExperimentId

## Date

$(Get-Date -Format "yyyy-MM-dd HH:mm:ss")

## Purpose

Describe what this mock-data experiment is testing.

## Source data

- Generated CSV: `$MockDataFile`
- Configuration: `$SourceConfig`
- Copied configuration used by this experiment: `$ExperimentConfig`
- Generator settings: runs=$MockRuns, duration=${MockDurationSeconds}s, profile=$MockProfile, seed=$MockSeed, faults=$EnableFaults

## Results

$ResultsText

## Observations

Record anything unusual about the plots, fault flags, or training process.
"@ | Set-Content -LiteralPath $NotesFile -Encoding UTF8
}

Write-Host "==============================================" -ForegroundColor Green
Write-Host "Mock-data experiment $ExperimentId completed." -ForegroundColor Green
Write-Host "All outputs were written under: $ExperimentsRoot" -ForegroundColor Green
Write-Host "=============================================="
