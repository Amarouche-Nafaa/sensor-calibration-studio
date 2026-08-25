# Local Calibration Product Quality Standard

The local software must treat every calibration run as a documented measurement process, not merely a model fit. Each run must preserve the raw-data identity, column map, units, reference source, split manifest, model version, calibration parameters, diagnostics, and deployable inference package. This supports a quality record and makes a result interpretable after the interactive session ends.

## Product requirements

| Area | Required local-software behavior |
|---|---|
| Data contract | Display required and recommended CSV columns for the selected modality; validate timestamps, unit declarations, required fields, numeric coverage, duplicate rows, and selected holdout keys before fitting. |
| Calibration design | Preserve complete runs; expose run, pair, site, and time holdouts; refuse invalid or leaking split designs. |
| Sensor lifecycle | Record sensor age, time since calibration, maintenance events, residual trend, data completeness, stuck values, rate anomalies, and user-review warnings. |
| Model artifact | Save an explicit model package that contains modality, units, transforms, baseline parameters, expected input fields, training-support bounds, version metadata, and a compatibility signature. |
| Inference | Apply a saved package to a new local CSV without reference values, validate schema/units, return calibrated values plus OOD and compatibility warnings, and never silently discard invalid rows. |
| Results | Save calibrated output, metrics, split manifest, configuration, model package, plots, quality report, and validation warnings in a single local job folder. |
| Visualization | Provide labeled interactive time-series, residual, absolute-error distribution, training-support/OOD, and modality-specific diagnostics. Users must be able to filter by run, pair, site, and partition. |
| Scope claims | Label diagnostics as diagnostic. The software must not claim regulatory certification, universal traceability, or fitness for a safety-critical purpose without external evidence. |

## Measurement-quality basis

The interface and artifacts should support a documented plan, explicit data-quality objectives, correction/collocation information, lifecycle records, data-processing traceability, and validation evidence. The EPA identifies range, rate-of-change, sticking, data completeness, timestamp alignment, periodic collocation, maintenance, and data review as important air-sensor quality-control considerations.[1]

NIST defines metrological traceability as a documented, unbroken chain of calibrations to a specified reference, with each link contributing to measurement uncertainty. Traceability alone does not demonstrate fitness for a particular purpose.[2]

## References

[1]: https://www.epa.gov/air-sensor-toolbox/quality-assurance-air-sensors "U.S. EPA: Quality Assurance for Air Sensors"

[2]: https://www.nist.gov/metrology/metrological-traceability "NIST: Metrological Traceability"
