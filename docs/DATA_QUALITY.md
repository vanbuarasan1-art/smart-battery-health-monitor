# Phase 1 Data Quality & Static Baseline Report

- **Total sample rows ingested**: 2,089,050
- **Valid sample rows**: 2,089,033
- **Static BMS baseline limits**: `2.5` to `4.25 V`, `60.0 °C` max surface temperature

## 1. Per-Cell Validation Summary (Flagged, Never Silently Filled)

| cell_id | n_samples | n_cycles | n_valid_samples | valid_pct | missing_core | missing_ambient | non_monotonic_time | large_time_gap | out_of_range | stuck_voltage | stuck_temp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0005 | 591458 | 169 | 591453 | 99.999 | 0 | 0 | 0 | 2 | 5 | 0 | 0 |
| B0006 | 591458 | 169 | 591453 | 99.999 | 0 | 0 | 0 | 2 | 5 | 0 | 0 |
| B0007 | 591458 | 169 | 591453 | 99.999 | 0 | 0 | 0 | 2 | 5 | 0 | 0 |
| B0018 | 314676 | 132 | 314674 | 99.999 | 2 | 0 | 0 | 2 | 0 | 0 | 0 |

## 2. Observed Sampling Rates (Real Timestamps, Not 1 Hz)

| cell_id | step_type | n_intervals | dt_min_s | dt_median_s | dt_mean_s | dt_p95_s | dt_max_s | hz_median | hz_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0005 | charge | 541005 | 2.453 | 2.906 | 3.3771 | 3.234 | 63011.984 | 0.3441 | 0.2961 |
| B0005 | discharge | 50117 | 9.266 | 9.375 | 10.4907 | 18.766 | 20.5 | 0.1067 | 0.0953 |
| B0006 | charge | 541005 | 2.453 | 2.906 | 3.3771 | 3.234 | 63011.984 | 0.3441 | 0.2961 |
| B0006 | discharge | 50117 | 9.266 | 9.375 | 10.4907 | 18.766 | 20.5 | 0.1067 | 0.0953 |
| B0007 | charge | 541005 | 2.453 | 2.906 | 3.3771 | 3.234 | 63011.984 | 0.3441 | 0.2961 |
| B0007 | discharge | 50117 | 9.266 | 9.375 | 10.4907 | 18.766 | 20.5 | 0.1067 | 0.0953 |
| B0018 | charge | 279678 | 2.437 | 4.813 | 8.3157 | 6.937 | 868170.094 | 0.2078 | 0.1203 |
| B0018 | discharge | 34734 | 9.266 | 11.562 | 11.6634 | 13.6713 | 14.672 | 0.0865 | 0.0857 |

## 3. Discharge Capacity & SoH Span (Ground-Truth Metadata)

| cell_id | discharge_cycles | initial_cap_ah | final_cap_ah | initial_soh_pct | final_soh_pct | first_80pct_cycle |
| --- | --- | --- | --- | --- | --- | --- |
| B0005 | 168 | 1.8565 | 1.3251 | 92.82 | 66.25 | 75 |
| B0006 | 168 | 2.0353 | 1.1857 | 101.77 | 59.28 | 63 |
| B0007 | 168 | 1.8911 | 1.4325 | 94.55 | 71.62 | 86 |
| B0018 | 132 | 1.855 | 1.3411 | 92.75 | 67.05 | 45 |

## 4. Static-Threshold BMS Baseline Replay

| cell_id | total_samples | total_trip_samples | under_voltage_samples | over_voltage_samples | over_temp_samples | unavailable_samples | first_trip_cycle | first_trip_time_s | first_over_temp_cycle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0005 | 591458 | N/A | 7 | 11 | 0 | 0 | N/A | N/A | N/A |
| B0006 | 591458 | N/A | 170 | 9 | 0 | 0 | N/A | N/A | N/A |
| B0007 | 591458 | N/A | 404 | 10 | 0 | 0 | N/A | N/A | N/A |
| B0018 | 314676 | N/A | 132 | 7 | 0 | 2 | N/A | N/A | N/A |

## 5. Exploratory Plots

- `C:/Users/DELL/Downloads/AI_Project_PT/docs/plots/phase1_soh_fade.html`
- `C:/Users/DELL/Downloads/AI_Project_PT/docs/plots/phase1_sampling_rates.html`
- `C:/Users/DELL/Downloads/AI_Project_PT/docs/plots/phase1_voltage_temp_overview.html`
