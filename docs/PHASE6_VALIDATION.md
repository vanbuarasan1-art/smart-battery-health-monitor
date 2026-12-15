# Phase 6 End-to-End Validation Report

## Scope and method

- Historical telemetry is replayed cell-by-cell using leave-one-cell-out (LOCO) models.
- For each held-out cell, SoH, drift, and thermal models are fitted using the other cells.
- Advisory alerts are evaluated alongside fixed static voltage and temperature thresholds.
- Static comparison limits: 2.5–4.25 V and 60 °C.
- Static threshold crossings are telemetry comparator results, not confirmed physical BMS protection actions.
- Per-sample replay outputs, alert events, SoH predictions, drift scores, and summary metrics are saved as Phase 6 artifacts.

## Historical LOCO metrics

- **Pooled SoH MAE**: 1.449 percentage points across 633 available labeled cycles.
- **Warning/Critical rate in held-out early-life evaluation windows**: 0/84 cell-cycles = 0.000 per 100.
- The early-life window follows the configured cycle and SoH criteria.
- This false-alarm proxy is not a fully adjudicated false-positive rate because the dataset has no fault annotations.
- Invalid sensor samples remain unavailable rather than being classified as healthy.

### Per-cell results

| cell_id | n_samples | n_cycles | n_unavailable_thermal_samples | n_unavailable_alert_samples | watch_cycles | warning_or_critical_cycles | critical_cycles | healthy_eval_cycles | false_warning_or_critical_cycles | false_warning_or_critical_per_100_healthy_cycles | first_warning_cycle | first_static_voltage_threshold_crossing_cycle | first_static_temperature_threshold_crossing_cycle | first_static_any_threshold_crossing_cycle | warning_lead_vs_voltage_threshold_crossing_min | warning_lead_vs_temperature_threshold_crossing_min | warning_lead_vs_any_threshold_crossing_min | first_static_voltage_trip_cycle | first_static_temperature_trip_cycle | first_static_any_trip_cycle | warning_lead_vs_voltage_trip_min | warning_lead_vs_temperature_trip_min | warning_lead_vs_any_static_trip_min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0005 | 591458 | 169 | 5 | 0 | 111 | 107 | 50 | 23 | 0 | 0 | 63 | 7 | N/A | 7 | -41490.834 | N/A | -41490.834 | 7 | N/A | 7 | -41490.834 | N/A | -41490.834 |
| B0006 | 591458 | 169 | 5 | 0 | 144 | 133 | 60 | 23 | 0 | 0 | 37 | 1 | N/A | 1 | -30515.93 | N/A | -30515.93 | 1 | N/A | 1 | -30515.93 | N/A | -30515.93 |
| B0007 | 591458 | 169 | 5 | 0 | 129 | 102 | 0 | 23 | 0 | 0 | 68 | 1 | N/A | 1 | -44501.25 | N/A | -44501.25 | 1 | N/A | 1 | -44501.25 | N/A | -44501.25 |
| B0018 | 314676 | 132 | 2 | 0 | 116 | 108 | 52 | 15 | 0 | 0 | 23 | 1 | N/A | 1 | -7599.215 | N/A | -7599.215 | 1 | N/A | 1 | -7599.215 | N/A | -7599.215 |

### SoH accuracy

| cell_id | n_soh_eval_cycles | soh_mae_pct_points | soh_rmse_pct_points |
| --- | --- | --- | --- |
| B0005 | 167 | 0.755 | 0.936 |
| B0006 | 167 | 1.234 | 1.52 |
| B0007 | 167 | 0.74 | 0.915 |
| B0018 | 132 | 3.495 | 3.776 |

### Advisory warning lead relative to static threshold crossings

- Positive lead: the advisory warning occurred before the threshold crossing.
- Zero lead: both events occurred at the same time.
- Negative lead: the threshold crossing occurred before the advisory warning.
- N/A: one or both events were absent.
- A negative lead is a chronological comparison, not proof of an actual BMS failure or protection event.

| comparison | cells_with_both_events | median_signed_lead_min | positive_lead_cells | negative_lead_cells |
| --- | --- | --- | --- | --- |
| voltage_threshold_crossing | 4 | -36003.382 | 0 | 4 |
| temperature_threshold_crossing | 0 | N/A | 0 | 0 |
| any_threshold_crossing | 4 | -36003.382 | 0 | 4 |

### Synthetic fault evidence from Phase 4

- **Trials**: 36 (synthetic only).
- **Warning/Critical detection rate**: 100.0%.
- **Static 60 °C threshold crossing rate**: 58.3%.
- **Median lead where the static temperature threshold crossed**: 27.940 min.

> Synthetic fault results are evaluation-only and do not establish real-world fault prediction performance.

## Limitations and safety

- NASA PCoE aging telemetry is not a controlled fault dataset.
- It supports SoH and aging/drift analysis but cannot establish true fault sensitivity, specificity, or real fault-warning lead time.
- Voltage and temperature threshold crossings are observed comparator events, not ground-truth failures. A static voltage crossing may occur during a normal discharge test endpoint.
- Synthetic gradual faults do not prove prediction of sudden internal shorts or thermal runaway.
- This pipeline does not replace certified battery protection hardware or control the BMS.
- Results from four laboratory cells do not establish fleet, battery-pack, or embedded-device performance.

**The pipeline remains advisory-only. Hardware protection thresholds are unchanged.**
