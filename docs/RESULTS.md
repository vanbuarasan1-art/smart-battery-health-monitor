# Validation Results

## Phase 2: State of Health (SoH) Estimation & Uncertainty

- **Evaluation protocol**: Strict Leave-One-Cell-Out (LOCO) across 4 NASA PCoE cells (`B0005`, `B0006`, `B0007`, `B0018`).
- **Anti-leakage controls**: Features extracted exclusively from charge-phase curves (partial-curve voltage statistics, CC $dQ/dV$, charge-onset IR proxies, CC/CV durations, charge temperature rise). Full-discharge capacity (`soh_pct`) used only as evaluation label; scalers, imputers, and conformal intervals fit strictly inside each training fold.
- **Target**: $\le 2.0$ percentage points MAE on unseen cells.

### Per-Cell and Pooled LOCO Results

| model_name | cell_id | n_eval_cycles | n_unavailable_cycles | mae_pct | rmse_pct | max_abs_err_pct | bias_pct | coverage_pct | mean_width_pct | meets_2pct_target |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ridge | B0005 | 167 | 1 | 0.755 | 0.936 | 2.523 | 0.172 | 100.0 | 10.202 | True |
| lightgbm | B0005 | 167 | 1 | 1.452 | 1.977 | 13.907 | 0.215 | 100.0 | 21.758 | True |
| ridge | B0006 | 167 | 1 | 1.234 | 1.52 | 7.576 | -0.101 | 99.4 | 8.205 | True |
| lightgbm | B0006 | 167 | 1 | 4.644 | 5.378 | 19.651 | -2.519 | 53.9 | 20.568 | False |
| ridge | B0007 | 167 | 1 | 0.74 | 0.915 | 3.221 | 0.148 | 100.0 | 9.678 | True |
| lightgbm | B0007 | 167 | 1 | 1.616 | 2.213 | 18.612 | 1.277 | 100.0 | 19.668 | True |
| ridge | B0018 | 132 | 0 | 3.495 | 3.776 | 5.655 | -3.422 | 29.5 | 6.083 | False |
| lightgbm | B0018 | 132 | 0 | 2.083 | 2.681 | 11.861 | -1.795 | 100.0 | 21.563 | False |
| ridge | ALL_CELLS_POOLED | 633 | 3 | 1.449 | 2.009 | 7.576 | -0.656 | 85.2 | 8.678 | True |
| lightgbm | ALL_CELLS_POOLED | 633 | 3 | 2.469 | 3.384 | 19.651 | -0.645 | 87.8 | 20.852 | False |

### Key Observations

- **Ridge vs. LightGBM**: Ridge achieves **1.449 pp** pooled MAE (meeting the $\le 2.0$ pp target on `B0005` [0.755], `B0006` [1.234], and `B0007` [0.740]), whereas LightGBM reaches **2.469 pp** pooled MAE because tree ensembles cannot linearly extrapolate below the training SoH floor when holding out `B0006` (which fades to 59.3% SoH vs. 66.3–71.6% in the other cells).
- **Held-out `B0018` domain shift**: Both models show higher error on `B0018` (Ridge: 3.495 pp MAE with -3.422 pp bias, 29.5% conformal coverage; LightGBM: 2.083 pp MAE). `B0018` was cycled in a separate batch with a different EIS schedule and exhibits ~4 °C higher charge temperature rise (`~9.3 °C` vs. `~5.1 °C` at 80% SoH) and lower initial charge voltage (`~3.88 V` vs. `~3.93 V`), which shifts predictions trained purely on `B0005/6/7`.
- **Unavailable handling**: Cycles without a valid CC-CV charge trace (cycle 90 in `B0005/6/7` and truncated cycle 169) are explicitly scored as `unavailable` rather than imputed or reported healthy.

### Plots

- `C:/Users/DELL/Downloads/AI_Project_PT/docs/plots/phase2_soh_loco_predictions.html`
- `C:/Users/DELL/Downloads/AI_Project_PT/docs/plots/phase2_soh_error_comparison.html`

## Phase 3: Cell Drift Detection

- **Method**: Causal one-sided tabular CUSUM & robust MAD z-scores against each cell's first 12 usable cycles (`ic_peak_height`, `ic_area_partial`, `partial_v_window_duration_s`, `cc_duration_s`, `cc_cv_ratio`), plus batch-normalized peer comparison within matching `ambient_temp_c` buckets.
- **LOCO evaluation**: Peer trajectories and MAD scale floors fit strictly on the 3 training cells per fold.
- **Drifting cells flagged before 80% SoH**: **100.0%** (4/4; target $\ge 80\%$).

### Per-Cell Detection Cycle Relative to 80% SoH

| cell_id | first_80pct_cycle | self_drift_cycle | peer_drift_cycle | first_combined_drift_cycle | lead_cycles_before_80pct | soh_at_detection_pct | flagged_before_80pct | low_fade_cycles_le3pp | low_fade_drift_flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0005 | 75 | 63 | nan | 63 | 12 | 83.73 | True | 25 | 0 |
| B0006 | 63 | 37 | 27.0 | 27 | 36 | 93.42 | True | 1 | 0 |
| B0007 | 86 | 68 | nan | 68 | 18 | 84.15 | True | 25 | 0 |
| B0018 | 45 | 33 | 23.0 | 23 | 22 | 85.57 | True | 1 | 0 |

### Limitations

- All 4 NASA cells in this cohort age continuously at 24 °C with no stationary healthy-forever control cell; early low-fade cycles (`<= 3.0 pp` loss from initial complete cycle) show zero false drift flags (`0/52` across the 4 cells), and stationary operating-variation immunity is additionally verified in unit tests.
- Using only 3 peer cells in LOCO means peer MAD can be wide when 1 of the 3 training peers (`B0006` or `B0018`) itself degrades rapidly, making `self_baseline_cusum` the primary detector when all cells age at broadly similar rates.

- Plot: `C:/Users/DELL/Downloads/AI_Project_PT/docs/plots/phase3_drift_detection.html`

## Phase 4: Thermal Residual Model & Synthetic Fault Injection

- **Model**: Causal `dt`-aware current EMAs ($\tau \in \{60, 300, 900, 1800\}$ s) + Ridge regression predicting $T_{\text{surf}} - T_{\text{amb}}$, trained strictly on healthy early cycles (`cycle 2..25`, `SoH >= 88%`) of the 3 training cells in each LOCO fold.
- **Healthy LOCO False-Alarm Rate (Real Telemetry)**: **0 / 84** cycles = **0.00 per 100 healthy cell-cycles** (target $< 1$ per 100).

### Healthy LOCO Thermal Residual Accuracy (Real NASA Telemetry)

| cell_id | healthy_eval_cycles | mae_c | rmse_c | p95_residual_c | watch_cycles | false_warning_or_critical_cycles | false_wc_per_100_cycles |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B0005 | 23 | 0.48 | 0.783 | 1.562 | 1 | 0 | 0.0 |
| B0006 | 23 | 0.458 | 0.822 | 1.323 | 1 | 0 | 0.0 |
| B0007 | 23 | 0.473 | 0.89 | 1.933 | 15 | 0 | 0.0 |
| B0018 | 15 | 0.665 | 0.849 | 0.321 | 0 | 0 | 0.0 |

### Controlled Synthetic Fault Injection Summary (**SYNTHETIC DATA ONLY**)

> [!WARNING]
> Every result below uses **synthetically injected faults** (`is_synthetic=True`) superimposed on held-out NASA cycles `10–15`. These results evaluate model sensitivity to gradual thermal anomalies and are **not** evidence of real thermal runaway prediction.

- **Injected fault detection rate (Warning/Critical)**: **100.0%** (Watch+: **100.0%**; target $\ge 90\%$, across 36 synthetic trials).
- **Static 60 °C BMS trip rate on same synthetic trials**: **58.3%**.
- **Median lead time over 60 °C static cutoff (on trials where static cutoff trips)**: **27.94 min** (target $\ge 5.0$ min).

#### By Synthetic Fault Type

| is_synthetic | fault_type | n_trials | detected_warning_pct | baseline_60c_pct | median_lead_min |
| --- | --- | --- | --- | --- | --- |
| True | added_heating | 12 | 100.0 | 75.0 | 25.98 |
| True | raised_resistance | 12 | 100.0 | 66.7 | 102.63 |
| True | reduced_cooling | 12 | 100.0 | 33.3 | 177.76 |

#### All Synthetic Fault Trials (`is_synthetic=True`)

| is_synthetic | cell_id | fault_type | severity | magnitude | detected_watch_plus | detected_warning_plus | baseline_60c_tripped | time_to_warning_min | lead_time_min | peak_temp_c | peak_residual_smooth_c |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| True | B0005 | added_heating | small | 1.0 | True | True | False | 21.41 | nan | 58.58 | 26.35 |
| True | B0005 | added_heating | medium | 2.0 | True | True | True | 15.14 | 27.07 | 78.58 | 46.35 |
| True | B0005 | added_heating | large | 3.5 | True | True | True | 11.8 | 14.99 | 108.58 | 76.35 |
| True | B0005 | raised_resistance | small | 0.25 | True | True | False | 30.86 | nan | 58.21 | 23.08 |
| True | B0005 | raised_resistance | medium | 0.55 | True | True | True | 19.01 | 177.32 | 81.86 | 46.71 |
| True | B0005 | raised_resistance | large | 0.9 | True | True | True | 14.95 | 25.92 | 109.45 | 74.3 |
| True | B0005 | reduced_cooling | small | 0.55 | True | True | False | 220.93 | nan | 48.32 | 13.38 |
| True | B0005 | reduced_cooling | medium | 0.72 | True | True | False | 70.89 | nan | 54.95 | 19.77 |
| True | B0005 | reduced_cooling | large | 0.85 | True | True | True | 54.63 | 177.89 | 66.8 | 31.97 |
| True | B0006 | added_heating | small | 1.0 | True | True | False | 21.17 | nan | 58.85 | 26.18 |
| True | B0006 | added_heating | medium | 2.0 | True | True | True | 14.67 | 27.87 | 78.85 | 46.18 |
| True | B0006 | added_heating | large | 3.5 | True | True | True | 11.4 | 15.25 | 108.85 | 76.18 |
| True | B0006 | raised_resistance | small | 0.25 | True | True | False | 31.44 | nan | 58.63 | 23.33 |
| True | B0006 | raised_resistance | medium | 0.55 | True | True | True | 18.68 | 177.95 | 82.37 | 47.06 |
| True | B0006 | raised_resistance | large | 0.9 | True | True | True | 14.48 | 26.38 | 110.07 | 74.74 |
| True | B0006 | reduced_cooling | small | 0.55 | True | True | False | 223.16 | nan | 48.99 | 13.61 |
| True | B0006 | reduced_cooling | medium | 0.72 | True | True | False | 67.92 | nan | 55.89 | 20.46 |
| True | B0006 | reduced_cooling | large | 0.85 | True | True | True | 56.85 | 177.64 | 68.24 | 32.78 |
| True | B0007 | added_heating | small | 1.0 | True | True | True | 20.94 | 216.22 | 60.17 | 26.1 |
| True | B0007 | added_heating | medium | 2.0 | True | True | True | 14.76 | 27.94 | 80.17 | 46.1 |
| True | B0007 | added_heating | large | 3.5 | True | True | True | 11.56 | 15.36 | 110.17 | 76.1 |
| True | B0007 | raised_resistance | small | 0.25 | True | True | False | 31.15 | nan | 59.31 | 24.54 |
| True | B0007 | raised_resistance | medium | 0.55 | True | True | True | 18.9 | 178.04 | 82.54 | 47.76 |
| True | B0007 | raised_resistance | large | 0.9 | True | True | True | 14.76 | 27.94 | 109.65 | 74.86 |
| True | B0007 | reduced_cooling | small | 0.55 | True | True | False | 219.34 | nan | 50.46 | 15.29 |
| True | B0007 | reduced_cooling | medium | 0.72 | True | True | False | 67.24 | nan | 57.26 | 22.09 |
| True | B0007 | reduced_cooling | large | 0.85 | True | True | True | 56.65 | 176.86 | 69.09 | 33.8 |
| True | B0018 | added_heating | small | 1.0 | True | True | False | 23.29 | nan | 57.72 | 22.37 |
| True | B0018 | added_heating | medium | 2.0 | True | True | True | 16.52 | 25.98 | 77.72 | 42.37 |
| True | B0018 | added_heating | large | 3.5 | True | True | True | 12.8 | 13.85 | 107.72 | 72.37 |
| True | B0018 | raised_resistance | small | 0.25 | True | True | False | 33.05 | nan | 57.29 | 22.0 |
| True | B0018 | raised_resistance | medium | 0.55 | True | True | True | 20.69 | 177.82 | 80.87 | 45.56 |
| True | B0018 | raised_resistance | large | 0.9 | True | True | True | 16.26 | 24.43 | 108.38 | 73.05 |
| True | B0018 | reduced_cooling | small | 0.55 | True | True | False | 227.65 | nan | 46.48 | 10.99 |
| True | B0018 | reduced_cooling | medium | 0.72 | True | True | False | 217.0 | nan | 51.97 | 16.64 |
| True | B0018 | reduced_cooling | large | 0.85 | True | True | True | 55.53 | 415.44 | 61.39 | 26.43 |

- Plot: `C:/Users/DELL/Downloads/AI_Project_PT/docs/plots/phase4_thermal_residuals_and_faults.html`

## Phase 6: End-to-End Integration and Validation

- Final LOCO replay metrics and limitations: [`PHASE6_VALIDATION.md`](PHASE6_VALIDATION.md).
