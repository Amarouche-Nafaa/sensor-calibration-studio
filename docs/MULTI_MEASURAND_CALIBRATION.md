# Multi-Measurand Calibration

The local studio supports paired calibration for relative humidity, pressure, named gas species, and custom scalar signals. The user chooses the measurand in the interface; the CSV itself does not need a measurand field.

## Required paired-data contract

Every scalar job maps these fields from the selected CSV:

| Field | Requirement |
|---|---|
| Timestamp | Parseable observation time |
| Low-cost value | Numeric sensor value to be calibrated |
| Reference value | Numeric paired reference value |
| Run / segment ID | User-defined sequence group used for split allocation |
| Sensor unit ID | Complete sensor-pair identifier used for the exclusive test holdout |

Condition and sensor-age fields are optional. The local studio does not request environmental or operating-context columns.

## Validation boundary

The scalar path performs mapping validation, group-aware allocation, error reporting, support/OOD annotation, and modality-specific diagnostic warnings. It does not establish regulatory compliance or remove unmeasured cross-sensitivities. Users must validate the model with representative reference data for the actual deployment conditions.

## Templates and command line

Editable CSV templates are available in `templates/`, and modality YAML examples are available in `configs/modalities/`. The graphical studio is the recommended path for normal use. Advanced users can run the generic command-line tool with their own local paths:

```powershell
.\.venv\Scripts\python.exe .\scripts\run_generic_calibration.py `
  --config .\configs\modalities\relative_humidity.yaml `
  --input D:\sensor_data\humidity_colocation.csv `
  --output D:\calibration_outputs\humidity_run_001
```

The output folder is selected by the user and should remain outside the repository.
