# ============================================================
# Experiment parameters. MUST stay at the very top of the file:
# PowerShell requires param() to be the first statement.
# Override from the command line, e.g.:
#   ./run_pipeline_real_data.ps1 -ExperimentNumber "030"
# ============================================================
param(
    [string]$ExperimentNumber = "temperature_run_001",
    [string]$RealDataRelativePath = "studio_uploads\your_temperature_dataset.csv",
    [string]$SourceConfigRelativePath = "configs\default.yaml",
    [string]$OutputRoot = ""
)

# Stop immediately if any command fails.
$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$ExperimentId = "ex_real_$ExperimentNumber"

# Make sure the script runs from the project root, even if launched from another directory.
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
Set-Location $ProjectRoot

# ============================================================
# Real-data input paths and separate output root.
# The CSV remains in real_data; generated outputs go to
# experiment_real_data and never enter the mock-data experiments.
# ============================================================
$RealDataFile = Join-Path $ProjectRoot "real_data\$RealDataRelativePath"
$SourceConfig = Join-Path $ProjectRoot $SourceConfigRelativePath
$ExperimentRoot = if ([string]::IsNullOrWhiteSpace($OutputRoot)) {
    Join-Path $ProjectRoot "experiment_real_data"
} else {
    [IO.Path]::GetFullPath($OutputRoot)
}

if (-not (Test-Path -LiteralPath $RealDataFile -PathType Leaf)) {
    throw "Real-data CSV not found: $RealDataFile"
}
if ([IO.Path]::GetExtension($RealDataFile).ToLowerInvariant() -ne ".csv") {
    throw "This pipeline expects a CSV file: $RealDataFile"
}
if (-not (Test-Path -LiteralPath $SourceConfig -PathType Leaf)) {
    throw "Configuration file not found: $SourceConfig"
}

# ============================================================
# Real-data experiment folder tree.
# There is no mock-data folder because the input already exists
# in real_data outside this output tree.
# ============================================================
$ConfigDir = Join-Path $ExperimentRoot "00_configs"
$ValidationDir = Join-Path $ExperimentRoot "01_validation"
$CharacterizationDir = Join-Path $ExperimentRoot "02_characterization"
$DatasetDir = Join-Path $ExperimentRoot "03_datasets"
$BaselinesDir = Join-Path $ExperimentRoot "04_baselines"
$HybridModelsDir = Join-Path $ExperimentRoot "05_hybrid_models"
$MonitorsDir = Join-Path $ExperimentRoot "06_monitors"
$EvaluationsDir = Join-Path $ExperimentRoot "07_evaluations"
$PredictionsDir = Join-Path $ExperimentRoot "08_predictions"
$NotesDir = Join-Path $ExperimentRoot "09_notes"

# ============================================================
# Experiment-specific output paths.
# ============================================================
$ExperimentConfig = Join-Path $ConfigDir "${ExperimentId}_config.yaml"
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
$PredictionTimeSeries = Join-Path $PredictionsDir "${ExperimentId}_interactive_time_series.html"
$PredictionResiduals = Join-Path $PredictionsDir "${ExperimentId}_interactive_residuals_over_time.html"
$PredictionAbsoluteError = Join-Path $PredictionsDir "${ExperimentId}_interactive_absolute_error_distribution.html"
$PredictionSupport = Join-Path $PredictionsDir "${ExperimentId}_interactive_training_support.html"
$PredictionModelDir = Join-Path $PredictionsDir "model"
$NotesFile = Join-Path $NotesDir "${ExperimentId}_notes.md"

# ============================================================
# ============================================================
# Overwrite-safe cleanup for this exact experiment ID.
# Rerunning the same ID replaces its prior artifacts without
# touching other experiment IDs or the source data.
# ============================================================
$ExperimentPathsToRemove = @(
    $ExperimentConfig,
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
    $PredictionTimeSeries,
    $PredictionResiduals,
    $PredictionAbsoluteError,
    $PredictionSupport,
    $PredictionModelDir,
    $NotesFile
)

foreach ($PathToRemove in $ExperimentPathsToRemove) {
    if (Test-Path -LiteralPath $PathToRemove) {
        Write-Host "Replacing existing artifact: $PathToRemove" -ForegroundColor Yellow
        Remove-Item -LiteralPath $PathToRemove -Recurse -Force -ErrorAction Stop
    }
}

# ============================================================
# Remove any additional same-ID files or directories that may have been added by future pipeline stages.
$ExperimentOutputDirectories = @(
    $ConfigDir,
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

# Create only the real-data output folders.
# ============================================================
$DirectoriesToCreate = @(
    $ExperimentRoot,
    $ConfigDir,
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
Write-Host "Starting real-data experiment $ExperimentId" -ForegroundColor Green
Write-Host "Input: $RealDataFile" -ForegroundColor Green
Write-Host "==============================================" -ForegroundColor Green

# ============================================================
# 1. Validate the real paired-sensor CSV.
# ============================================================
Write-Host "1. Validating real-data CSV..." -ForegroundColor Cyan
& $Python scripts\validate_data.py `
    --input $RealDataFile `
    --config $ExperimentConfig `
    --output $ValidationFile

# ============================================================
# 2. Characterize sensor behavior.
# ============================================================
Write-Host "2. Characterizing sensors..." -ForegroundColor Cyan
& $Python scripts\characterize.py `
    --input $RealDataFile `
    --config $ExperimentConfig `
    --output $CharacterizationOutput

# ============================================================
# 3. Synchronize, scale, split, and build model windows.
# The script creates ${ExperimentId}_dataset_files automatically.
# ============================================================
Write-Host "3. Building synchronized real-data dataset..." -ForegroundColor Cyan
& $Python scripts\build_dataset.py `
    --input $RealDataFile `
    --config $ExperimentConfig `
    --output $DatasetFile


# ============================================================
# 3b. Profile training support and partition coverage.
# This creates diagnostics only; it does not alter model inputs.
# ============================================================
$SupportProfile = Join-Path $EvaluationsDir "${ExperimentId}_training_support.json"
Write-Host "3b. Profiling training support and OOD coverage..." -ForegroundColor Cyan
& $Python scripts\support_diagnostics.py `
    --dataset-dir $DatasetFilesDir `
    --output $SupportProfile
$SupportExit = $LASTEXITCODE
if($SupportExit -ne 0){ throw "Training-support diagnostics failed with exit code $SupportExit" }


# ============================================================
# 4. Train classical baseline models.
# ============================================================
Write-Host "4. Training baseline models..." -ForegroundColor Cyan
& $Python scripts\train_baselines.py `
    --input $DatasetFile `
    --config $ExperimentConfig `
    --output $BaselinesOutput

# ============================================================
# 5. Train the hybrid thermal-observer plus TCN model.
# ============================================================
Write-Host "5. Training hybrid model..." -ForegroundColor Cyan
& $Python scripts\train_hybrid.py `
    --input $DatasetFile `
    --config $ExperimentConfig `
    --output $HybridOutput

# ============================================================
# 6. Calibrate uncertainty intervals and fault thresholds.
# ============================================================
Write-Host "6. Calibrating monitor..." -ForegroundColor Cyan
& $Python scripts\calibrate_monitor.py `
    --input $DatasetFile `
    --model $HybridOutput `
    --config $ExperimentConfig `
    --output $MonitorOutput

# ============================================================
# 7. Evaluate on the untouched test partition.
# ============================================================
Write-Host "7. Evaluating model..." -ForegroundColor Cyan
& $Python scripts\evaluate.py `
    --input $DatasetFile `
    --model $HybridOutput `
    --config $ExperimentConfig `
    --output $EvaluationOutput

# ============================================================
# 8. Generate final CSV, plot, and scientific metrics report.
# ============================================================
Write-Host "8. Generating final predictions and visualization..." -ForegroundColor Cyan
$TestWindows = Join-Path $DatasetFilesDir "test.npz"

& $Python scripts\predict_real_data.py `
    --windows $TestWindows `
    --model $HybridOutput `
    --monitor $MonitorOutput `
    --output $PredictionCsv `
    --plot $PredictionPlot `
    --metrics $PredictionMetrics
$OodExit = $LASTEXITCODE
if($OodExit -ne 0){ throw "OOD annotation failed with exit code $OodExit" }


# ============================================================
# 8b. Annotate predictions with training-support and OOD flags.
# Existing predictions and monitoring statuses remain unchanged.
# ============================================================
Write-Host "8b. Adding training-support/OOD diagnostics..." -ForegroundColor Cyan
& $Python scripts\annotate_ood.py `
    --windows $TestWindows `
    --profile $SupportProfile `
    --predictions $PredictionCsv `
    --metrics $PredictionMetrics

# ============================================================
# 8c. Export four standalone interactive diagnostics from the
# final CSV after OOD annotation so support flags are included.
# ============================================================
Write-Host "8c. Exporting four interactive HTML diagnostics..." -ForegroundColor Cyan
& $Python scripts\export_temperature_diagnostics.py `
    --predictions $PredictionCsv `
    --output-dir $PredictionsDir
$DiagnosticsExit = $LASTEXITCODE
if($DiagnosticsExit -ne 0){ throw "Interactive diagnostic export failed with exit code $DiagnosticsExit" }

# ============================================================
# 8d. Keep the established combined explorer for compatibility.
# ============================================================
Write-Host "8d. Exporting combined interactive HTML explorer..." -ForegroundColor Cyan
& $Python scripts\export_interactive_plot.py `
    --predictions $PredictionCsv `
    --output $PredictionExplorer
$ExplorerExit = $LASTEXITCODE
if($ExplorerExit -ne 0){ throw "Interactive explorer export failed with exit code $ExplorerExit" }

# ============================================================
# 8e. Export the deployable full-temperature bundle under
# 08_predictions\model alongside final prediction artifacts.
# ============================================================
Write-Host "8e. Exporting deployable temperature model bundle..." -ForegroundColor Cyan
& $Python scripts\export_temperature_model_bundle.py `
    --model-dir $HybridOutput `
    --dataset-dir $DatasetFilesDir `
    --monitor-dir $MonitorOutput `
    --config $ExperimentConfig `
    --split-manifest (Join-Path $DatasetFilesDir "split_manifest.json") `
    --output $PredictionModelDir
$BundleExit = $LASTEXITCODE
if($BundleExit -ne 0){ throw "Temperature model bundle export failed with exit code $BundleExit" }

# ============================================================
# 8f. Append this experiment to the project results index.
# ============================================================
Write-Host "8f. Updating experiments_index.csv..." -ForegroundColor Cyan
& $Python scripts\build_results_index.py --append $PredictionMetrics --tree real --output (Join-Path $ExperimentRoot "experiments_index.csv")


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
    $ResultLines += "real_data_csv: $RealDataFile"
    $ResultLines += "source_configuration: $SourceConfig"
    $ResultLines += "copied_experiment_configuration: $ExperimentConfig"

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

    # Include every numeric prediction statistic and every categorical status count.
    Add-ResultHeading "Prediction-file summary"
    if (Test-Path -LiteralPath $PredictionCsv -PathType Leaf) {
        try {
            $PredictionRows = @(Import-Csv -LiteralPath $PredictionCsv)
            $ResultLines += "source_file: $PredictionCsv"
            $ResultLines += "rows: $($PredictionRows.Count)"

            if ($PredictionRows.Count -gt 0) {
                $PropertyNames = @($PredictionRows[0].PSObject.Properties.Name)
                foreach ($PropertyName in $PropertyNames) {
                    $NumericValues = @()
                    foreach ($Row in $PredictionRows) {
                        $ParsedValue = 0.0
                        $TextValue = [string]$Row.$PropertyName
                        if ([double]::TryParse(
                            $TextValue,
                            [System.Globalization.NumberStyles]::Float,
                            [System.Globalization.CultureInfo]::InvariantCulture,
                            [ref]$ParsedValue
                        )) {
                            $NumericValues += $ParsedValue
                        }
                    }

                    if ($NumericValues.Count -gt 0) {
                        $Mean = ($NumericValues | Measure-Object -Average).Average
                        $Minimum = ($NumericValues | Measure-Object -Minimum).Minimum
                        $Maximum = ($NumericValues | Measure-Object -Maximum).Maximum
                        $SquaredDeviation = 0.0
                        foreach ($Value in $NumericValues) {
                            $SquaredDeviation += [math]::Pow(($Value - $Mean), 2)
                        }
                        $StandardDeviation = if ($NumericValues.Count -gt 1) {
                            [math]::Sqrt($SquaredDeviation / ($NumericValues.Count - 1))
                        } else { 0.0 }
                        $ResultLines += ("{0}: count={1}; mean={2}; std={3}; min={4}; max={5}" -f `
                            $PropertyName, $NumericValues.Count, `
                            ([math]::Round($Mean, 8)), `
                            ([math]::Round($StandardDeviation, 8)), `
                            ([math]::Round($Minimum, 8)), `
                            ([math]::Round($Maximum, 8)))
                    }
                }

                $StatusProperty = @("status", "fault_status", "monitor_status", "state") |
                    Where-Object { $PropertyNames -contains $_ } |
                    Select-Object -First 1
                if ($null -ne $StatusProperty) {
                    $ResultLines += "status_counts:"
                    foreach ($Group in @($PredictionRows | Group-Object -Property $StatusProperty | Sort-Object Name)) {
                        $ResultLines += "  $($Group.Name): $($Group.Count)"
                    }
                }
            }
        }
        catch {
            $ResultLines += "Could not summarize prediction file: $($_.Exception.Message)"
        }
    }
    else {
        $ResultLines += "Prediction CSV not found: $PredictionCsv"
    }

    $ResultsText = $ResultLines -join [Environment]::NewLine

    @"
# $ExperimentId

## Date

$(Get-Date -Format "yyyy-MM-dd HH:mm:ss")

## Purpose

Describe what this real-data experiment is testing.

## Source data

- CSV: `$RealDataFile`
- Configuration: `$SourceConfig`
- Copied configuration used by this experiment: `$ExperimentConfig`

## Results

$ResultsText

## Observations

Record anything unusual about the plots, data quality, fault flags, or training process.
"@ | Set-Content -LiteralPath $NotesFile -Encoding UTF8
}

Write-Host "==============================================" -ForegroundColor Green
Write-Host "Real-data experiment $ExperimentId completed." -ForegroundColor Green
Write-Host "All outputs were written under: $ExperimentRoot" -ForegroundColor Green
Write-Host "==============================================" -ForegroundColor Green











