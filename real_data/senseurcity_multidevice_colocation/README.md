# SensEURCity Multi-Device Colocation Dataset

Model-ready paired temperature data for the calibration pipeline, extracted from the
**SensEURCity** public dataset — the same source as `../senseurcity_antwerp_temperature/`,
but covering **5 sensor units, 2 cities, 2 seasons, and ~11 months of colocation data**
(the old file used 1 device, 1 city, 3.5 days).

## Source

- **Dataset**: SensEURCity v0.3 — multi-city air quality dataset collected 2020/2021
  using open low-cost AirSensEUR sensor systems (JRC / NILU / VITO et al.)
- **Record**: Zenodo record 17858205 (`senseurcity_data_v03.zip`, 5.7 GB)
  Concept DOI: 10.5281/zenodo.7256405 · Paper: *Scientific Data* 10, 313 (2023),
  doi:10.1038/s41597-023-02135-w
- **License**: CC-BY-4.0
- Only the colocation segments (sensor beside a reference-grade station) were extracted;
  deployment segments without a reference are excluded.

## What was extracted

| Signal | Source column | Role |
|---|---|---|
| Cheap temperature | `SHT31TE` — Sensirion SHT31 ambient temperature, minute-resampled | input |
| Reference temperature | `Ref.Temp` — reference AQMS temperature | target |

Devices & colocation periods (from `metadata_dates_fixed.csv` in the archive):

| sensor_unit_id | period | reference site | window | rows | runs | raw bias |
|---|---|---|---|---:|---:|---:|
| Antwerp_402723 | first | ANT_REF_R801 | 2020-04-03 → 2020-06-15 | 103,180 | 7 | +3.35 °C |
| Antwerp_402723 | second | ANT_REF_R801 | 2021-02-17 → 2021-04-15 | 81,994 | 4 | +3.85 °C |
| Antwerp_4043A7 | first | ANT_REF_R801 | 2020-04-02 → 2020-06-15 | 102,321 | 8 | +3.32 °C |
| Antwerp_4043A7 | second | ANT_REF_R801 | 2021-02-17 → 2021-04-15 | 82,504 | 5 | +2.05 °C |
| Antwerp_40499C | first | ANT_REF_R801 | 2020-04-01 → 2020-06-15 | 102,823 | 8 | +3.61 °C |
| Antwerp_40499C | second | ANT_REF_R801 | 2021-02-17 → 2021-04-15 | 80,758 | 5 | +2.30 °C |
| Oslo_649526 | first | OSL_REF_KVN | 2020-08-28 → 2020-10-14 | 50,216 | 2 | +2.36 °C |
| Oslo_649526 | second | OSL_REF_KVN | 2021-03-10 → 2021-04-09 | 10,619 | 21 | +2.88 °C |
| Oslo_652D3A | first | OSL_REF_KVN | 2020-08-28 → 2020-10-14 | 67,532 | 1 | +2.36 °C |
| Oslo_652D3A | second | OSL_REF_KVN | 2021-03-10 → 2021-04-09 | 10,619 | 21 | +3.14 °C |

**Total: 692,566 rows · 82 runs · 5 sensor units · 2 cities · 2 seasons (spring/summer 2020, late winter/spring 2021).**

Zagreb devices were inspected and excluded: their files contain no `Ref.Temp` column
(rural deployment without reference instrumentation).

## Processing steps (raw archive → this CSV)

1. Remote-extracted per-device CSVs from the Zenodo zip via HTTP range requests
   (no full 5.7 GB download).
2. Kept only rows inside the official colocation windows (`Location.ID` = reference site
   AND timestamp within the metadata window).
3. Parsed timestamps to UTC, dropped rows with missing cheap or reference temperature,
   deduplicated timestamps, sorted chronologically.
4. **Gap-aware run segmentation**: a new `run_id` starts at any gap > 10 min
   (the pipeline's `max_interpolation_gap_seconds: 600`). This yields *natural,
   physically independent* runs instead of the old file's arbitrary 10-hour cuts.
5. Dropped runs shorter than 360 samples (6 h) — too short for the 20-sample lookback
   plus meaningful train/test signal.
6. Rounded temperatures to 0.01 °C; wrote with LF line endings, no BOM.

## Schema (drop-in compatible with the pipeline)

```
timestamp,cheap_temperature_c,reference_temperature_c,run_id,condition_id,sensor_unit_id
2020-04-03T08:03:00Z,11.14,8.29,Antwerp_402723_first_ANT_REF_R801_001,Antwerp_first_colocation,Antwerp_402723
```

`run_id` values are unique across devices and periods, so group splits can never leak
across sensors or seasons. `condition_id` encodes city + colocation period.

## Notes / caveats

- Raw cheap-vs-reference bias is large (+2 to +4 °C, mostly solar-radiation heating of
  the Radiation Shield) — that is exactly the calibration task; the old Antwerp file
  showed the same ~+2.7 °C bias.
- Oslo "second" period is short and fragmented (21 runs of ~6–9 h) — useful as a
  hard generalization test, less so for training.
- `source_manifest.json` records the exact per-period extraction metadata.
