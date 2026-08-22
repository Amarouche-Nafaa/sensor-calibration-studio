# Stop immediately if any command fails.
$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

# ============================================================
# CHANGE ONLY THIS NUMBER FOR EACH NEW EXPERIMENT.
# Use "001", then "002", then "003", and so on.
# ============================================================
$ExperimentNumber = "003"
$ExperimentId = "ex$ExperimentNumber"

# Make sure the script runs from the project root, even if launched
# from another working directory.
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

# ============================================================
# Main experiment directories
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
$NotesDir = Join-Path $ExperimentsRoot "10_notes"

# ============================================================
# Experiment-specific paths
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
$NotesFile = Join-Path $NotesDir "${ExperimentId}_notes.md"

# ============================================================
# Prevent accidental overwriting of an existing experiment.
# ============================================================
$ExperimentAlreadyExists = @(
    $ExperimentConfig,
    $MockDataFile,
    $DatasetFile,
    $BaselinesOutput,
    $HybridOutput,
    $MonitorOutput,
    $EvaluationOutput,
    $PredictionCsv
) | Where-Object { Test-Path $_ }

if (@($ExperimentAlreadyExists).Count -gt 0) {
    Write-Host "Experiment $ExperimentId already exists." -ForegroundColor Red
    Write-Host "The script stopped to protect your previous results." -ForegroundColor Red
    Write-Host "Change `$ExperimentNumber to a new value, such as 002." -ForegroundColor Yellow
    exit 1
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
Copy-Item "configs\default.yaml" $ExperimentConfig

Write-Host "==============================================" -ForegroundColor Green
Write-Host "Starting experiment $ExperimentId" -ForegroundColor Green
Write-Host "==============================================" -ForegroundColor Green

# ============================================================
# 0. Generate synthetic paired-sensor data.
# ============================================================
Write-Host "0. Generating mock data..." -ForegroundColor Cyan

python scripts\generate_mock_data.py `
    --output $MockDataFile `
    --runs 12 `
    --duration-seconds 900 `
    --reference-frequency-hz 2 `
    --cheap-frequency-hz 1 `
    --profile mixed `
    --seed 42

# ============================================================
# 1. Validate the generated raw data.
# ============================================================
Write-Host "1. Validating raw data..." -ForegroundColor Cyan

python scripts\validate_data.py `
    --input $MockDataFile `
    --config $ExperimentConfig `
    --output $ValidationFile

# ============================================================
# 2. Characterize sensor behavior.
# ============================================================
Write-Host "2. Characterizing sensors..." -ForegroundColor Cyan

python scripts\characterize.py `
    --input $MockDataFile `
    --config $ExperimentConfig `
    --output $CharacterizationOutput

# ============================================================
# 3. Synchronize, scale, split, and build model windows.
# The script creates ${ExperimentId}_dataset_files automatically.
# ============================================================
Write-Host "3. Building synchronized dataset..." -ForegroundColor Cyan

python scripts\build_dataset.py `
    --input $MockDataFile `
    --config $ExperimentConfig `
    --output $DatasetFile

# ============================================================
# 4. Train classical baseline models.
# ============================================================
Write-Host "4. Training baseline models..." -ForegroundColor Cyan

python scripts\train_baselines.py `
    --input $DatasetFile `
    --config $ExperimentConfig `
    --output $BaselinesOutput

# ============================================================
# 5. Train the hybrid thermal-observer plus TCN model.
# ============================================================
Write-Host "5. Training hybrid model..." -ForegroundColor Cyan

python scripts\train_hybrid.py `
    --input $DatasetFile `
    --config $ExperimentConfig `
    --output $HybridOutput

# ============================================================
# 6. Calibrate uncertainty intervals and fault thresholds.
# ============================================================
Write-Host "6. Calibrating monitor..." -ForegroundColor Cyan

python scripts\calibrate_monitor.py `
    --input $DatasetFile `
    --model $HybridOutput `
    --config $ExperimentConfig `
    --output $MonitorOutput

# ============================================================
# 7. Evaluate on the untouched test partition.
# ============================================================
Write-Host "7. Evaluating model..." -ForegroundColor Cyan

python scripts\evaluate.py `
    --input $DatasetFile `
    --model $HybridOutput `
    --config $ExperimentConfig `
    --output $EvaluationOutput

# ============================================================
# 8. Generate final CSV, plot, and scientific metrics report.
# ============================================================
Write-Host "8. Generating final predictions and visualization..." -ForegroundColor Cyan

$TestWindows = Join-Path $DatasetFilesDir "test.npz"

python scripts\predict.py `
    --windows $TestWindows `
    --model $HybridOutput `
    --monitor $MonitorOutput `
    --output $PredictionCsv `
    --plot $PredictionPlot `
    --metrics $PredictionMetrics

# ============================================================
# 9. Create a notes template for the experiment.
# ============================================================
if (-not (Test-Path $NotesFile)) {
    # Find every artifact belonging to this experiment. This works whether the
    # experiment ID is the folder name (for example ...\ex001\metrics.json)
    # or part of the filename (for example ex001_metrics.json).
    $ProjectRoot = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
    $ExperimentsRoot = Join-Path $ProjectRoot "experiments"
    $ExperimentPathToken = [regex]::Escape("\$ExperimentId\")

    $ExperimentFiles = @()
    if (Test-Path $ExperimentsRoot) {
        $ExperimentFiles = @(Get-ChildItem -Path $ExperimentsRoot -Recurse -File -ErrorAction SilentlyContinue |
            Where-Object {
                $_.FullName -match $ExperimentPathToken -or
                $_.Name -like "*$ExperimentId*"
            })
    }

    function Add-ResultHeading {
        param([string]$Title)
        $script:ResultLines += ""
        $script:ResultLines += "### $Title"
    }

    function Add-JsonArtifact {
        param(
            [string]$Title,
            [System.IO.FileInfo]$File
        )
        if ($null -eq $File) {
            $script:ResultLines += "${Title}: not found"
            return
        }
        Add-ResultHeading $Title
        try {
            $JsonObject = Get-Content -LiteralPath $File.FullName -Raw -Encoding UTF8 | ConvertFrom-Json
            $script:ResultLines += ($JsonObject | ConvertTo-Json -Depth 30)
        }
        catch {
            $script:ResultLines += "Could not parse $($File.FullName): $($_.Exception.Message)"
            $script:ResultLines += (Get-Content -LiteralPath $File.FullName -Raw -Encoding UTF8)
        }
    }

    function Add-CsvArtifact {
        param(
            [string]$Title,
            [System.IO.FileInfo]$File
        )
        if ($null -eq $File) {
            $script:ResultLines += "${Title}: not found"
            return
        }
        Add-ResultHeading $Title
        $script:ResultLines += (Get-Content -LiteralPath $File.FullName -Raw -Encoding UTF8).TrimEnd()
    }

    function Find-Artifact {
        param(
            [string]$Name,
            [string]$PathPart = $null
        )
        $Candidates = @($ExperimentFiles | Where-Object {
            $_.Name -eq $Name -and
            ([string]::IsNullOrWhiteSpace($PathPart) -or $_.FullName -like "*$PathPart*")
        })
        if ($Candidates.Count -gt 0) {
            return $Candidates[0]
        }
        return $null
    }

    # Every JSON artifact is copied into the notes file in formatted form.
    # This captures all calculated fields without requiring the script to know
    # each future metric name in advance.
    $script:ResultLines = @()
    $ValidationFile = @($ExperimentFiles | Where-Object {
        $_.Name -match "validation.*\.json$|raw_validation\.json$"
    } | Select-Object -First 1)
    $BaselineMetricsFile = Find-Artifact -Name "metrics.json" -PathPart "05_baselines"
    $HybridHistoryFile = Find-Artifact -Name "best.history.json" -PathPart "06_hybrid_models"
    $HybridConfigFile = Find-Artifact -Name "model_config.json" -PathPart "06_hybrid_models"
    $ConformalFile = Find-Artifact -Name "conformal.json" -PathPart "07_monitors"
    $MonitorFile = Find-Artifact -Name "monitor.json" -PathPart "07_monitors"
    $EvaluationMetricsFile = Find-Artifact -Name "metrics.json" -PathPart "08_evaluations"

    Add-JsonArtifact -Title "Validation report" -File $ValidationFile

    $CharacterizationSummary = Find-Artifact -Name "summary.csv" -PathPart "03_characterization"
    $CharacterizationSteps = Find-Artifact -Name "steps.csv" -PathPart "03_characterization"
    $CharacterizationPlateaus = Find-Artifact -Name "plateaus.csv" -PathPart "03_characterization"
    Add-CsvArtifact -Title "Characterization summary" -File $CharacterizationSummary
    Add-CsvArtifact -Title "Characterization steps" -File $CharacterizationSteps
    Add-CsvArtifact -Title "Characterization plateaus" -File $CharacterizationPlateaus

    Add-JsonArtifact -Title "All baseline model metrics" -File $BaselineMetricsFile
    Add-JsonArtifact -Title "Hybrid training history" -File $HybridHistoryFile
    Add-JsonArtifact -Title "Hybrid model configuration" -File $HybridConfigFile
    Add-JsonArtifact -Title "Conformal uncertainty calibration" -File $ConformalFile
    Add-JsonArtifact -Title "Fault monitor configuration" -File $MonitorFile
    Add-JsonArtifact -Title "Held-out evaluation metrics" -File $EvaluationMetricsFile

    # Summarize every numeric column and every categorical status in the
    # prediction CSV, so newly added prediction columns are captured too.
    $PredictionFile = @($ExperimentFiles | Where-Object {
        $_.Extension -eq ".csv" -and
        $_.FullName -like "*09_predictions*"
    } | Select-Object -First 1)

    if ($null -ne $PredictionFile) {
        Add-ResultHeading "Prediction-file summary"
        try {
            $PredictionRows = @(Import-Csv -LiteralPath $PredictionFile.FullName)
            $script:ResultLines += "source_file: $($PredictionFile.FullName)"
            $script:ResultLines += "rows: $($PredictionRows.Count)"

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
                        $script:ResultLines += ("{0}: count={1}; mean={2}; std={3}; min={4}; max={5}" -f `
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
                    $script:ResultLines += "status_counts:"
                    foreach ($Group in @($PredictionRows | Group-Object -Property $StatusProperty | Sort-Object Name)) {
                        $script:ResultLines += "  $($Group.Name): $($Group.Count)"
                    }
                }
            }
        }
        catch {
            $script:ResultLines += "Could not summarize prediction file: $($_.Exception.Message)"
        }
    }
    else {
        $script:ResultLines += "Prediction-file summary: prediction CSV not found"
    }

    $ResultsText = $ResultLines -join [Environment]::NewLine

    @"
# $ExperimentId

## Date

$(Get-Date -Format "yyyy-MM-dd HH:mm:ss")

## Purpose

Describe what this experiment is testing.

## Generator settings

- Runs: 12
- Duration per run: 900 seconds
- Reference frequency: 2 Hz
- Cheap-sensor frequency: 1 Hz
- Profile: mixed
- Random seed: 42

## Model settings

Record any changes made to the copied configuration file:
`$ExperimentConfig

## Results

$ResultsText

## Observations

Record anything unusual about the plots or training process.
"@ | Set-Content -Path $NotesFile -Encoding UTF8
}


Write-Host "==============================================" -ForegroundColor Green
Write-Host "Experiment $ExperimentId completed successfully." -ForegroundColor Green
Write-Host "Raw data:       $MockDataFile" -ForegroundColor Green
Write-Host "Dataset:        $DatasetFile" -ForegroundColor Green
Write-Host "Model:          $HybridOutput" -ForegroundColor Green
Write-Host "Monitor:        $MonitorOutput" -ForegroundColor Green
Write-Host "Predictions:    $PredictionCsv" -ForegroundColor Green
Write-Host "Plot:           $PredictionPlot" -ForegroundColor Green
Write-Host "Metrics:        $PredictionMetrics" -ForegroundColor Green
Write-Host "Notes:          $NotesFile" -ForegroundColor Green
Write-Host "==============================================" -ForegroundColor Green

