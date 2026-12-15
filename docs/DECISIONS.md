# Architecture & Implementation Decisions

## 2026-12-15 — Initial Setup & Phase 1 Defaults

1. **PRD Location**: `docs/PRD.md` was not present in the initial workspace; `instruction.md` contains the full PRD and serves as the authoritative specification alongside `Antigravity build prompt.md`.
2. **Python Runtime**: Created a dedicated `.venv` using Python 3.13 (64-bit), satisfying the `Python 3.11+` requirement with full binary wheel support for `lightgbm`, `scipy`, `pyarrow`, and `streamlit`.
3. **Dataset Selection (Phase 1)**: Started with the 4 baseline room-temperature NASA PCoE 18650 cells (`B0005.mat`, `B0006.mat`, `B0007.mat`, `B0018.mat`, 2.0 Ah rated capacity). Loader uses a generic `BaseBatteryLoader` interface so Severson LFP and bench CSV/Parquet loaders can be plugged in without changing downstream schema or validators.
4. **Common Schema & EIS Cycles**:
   - Every sample row conforms to `cell_id, cycle, time_s, voltage_v, current_a, surface_temp_c, ambient_temp_c, step_type`.
   - NASA PCoE `.mat` files also include `impedance` (EIS frequency-sweep) entries alongside `charge` and `discharge` time-series steps. EIS entries lack `Voltage_measured`/`Time` waveforms and are excluded from the time-series sample stream (cycle indices reflect sequential operational charge/discharge cycles, with original raw cycle index preserved in cycle metadata).
   - Ground-truth discharge `capacity_ah` is extracted strictly into a separate `cycle_metadata.parquet` table—never as a column in the sample stream—to prevent accidental target leakage into Phase 2+ models.
5. **Non-Silent Validation**: Missing (`NaN`/`inf`), stuck, out-of-range, and non-monotonic timestamp values are explicitly flagged in boolean flag columns and summarized in `docs/DATA_QUALITY.md`. Data is never forward-filled, interpolated, or silently dropped.
6. **Stuck-Sensor Heuristic During CC/CV**: During the constant-voltage (CV) phase of lithium-ion charging, terminal voltage is intentionally held near 4.2 V while current tapers; similarly, temperature changes slowly. Stuck checks for `voltage_v` exclude CV plateau samples (`voltage_v >= 4.18 V` and tapering current) so valid CC/CV charging is not misflagged as a frozen voltage sensor.
7. **Sensor Range vs. Static BMS Cutoffs**: Physical sensor plausibility bounds (`1.5–4.5 V`, `-20–100 °C`) are wider than the static BMS protection limits (`2.5–4.25 V`, `60 °C`) so real BMS threshold trips (e.g., NASA deep discharges to 2.2–2.5 V) remain valid readings that the baseline BMS can detect and score.

## 2026-12-15 — Phase 2 SoH Estimation Defaults

8. **Charge-Only Feature Scope (Anti-Leakage)**: All Phase 2 per-cycle SoH features (`cc_duration_s`, `cv_duration_s`, `partial_v_*`, `ic_*` over `3.90–4.16 V`, `ir_charge_onset_ohm`/`ir_prepulse_ohm`, and `charge_temp_*`) are computed exclusively from the `charge` step (`src/features/cycle_features.py`). `extract_cycle_features()` does not accept `cycle_metadata` or `capacity_ah`, guaranteeing zero full-discharge leakage.
9. **Multi-Segment Charge Selection**: Where a single cycle contains two charge segments separated by a large pause (`B0005/6/7` cycles 12 and 31; `B0018` cycles 46 and 56), the extractor selects the contiguous segment containing an active CC phase rather than merging across hours/days of rest.
10. **Uncertainty Calibration Without Test Leakage**: Ridge uses inner leave-one-cell-out split-conformal residuals (90% target coverage), and LightGBM uses Conformalized Quantile Regression (CQR with `q05`/`q95` + inner-cell calibration), fit strictly on training cells in each outer LOCO fold.

## 2026-12-15 — Phase 3 Drift Detection Defaults

11. **Degradation-Directional Monitored Features**: Self-baseline CUSUM and peer comparison monitor intrinsic aging indicators (`ic_peak_height`, `ic_area_partial`, `partial_v_window_duration_s`, `cc_duration_s`, `cc_cv_ratio`) using one-sided degradation z-scores/CUSUM (`configs/models.yaml`). This prevents false drift alerts from temporary capacity recovery bumps or rest-schedule thermal swings (`charge_temp_rise_c`).
12. **Early-Life Baseline & Scale Floor**: Each cell's baseline uses its first 12 complete usable cycles (automatically skipping partial cycle 1 where `ic_*` is `NaN`). Dispersion uses MAD floored by a training-cell pooled relative MAD so flat early windows do not cause noisy z-score spikes.
13. **Batch-Invariant Peer Comparison**: Peer comparison groups cells by 5 °C `ambient_temp_c` buckets and compares each cell's relative fractional change from its own early-life baseline (`deg_delta`) against cycle-matched training peers (cycles `<= c` only), canceling out cell-to-cell / batch baseline offsets (e.g., `B0006` 101.8% vs. `B0005` 92.8% initial SoH, or `B0018` batch offsets).

## 2026-12-15 — Phase 4 Thermal Residual & Fault Injection Defaults

14. **Exogenous Causal Thermal Observer (No Voltage / Faulted-T Feedback)**: `ThermalResidualModel` predicts $T_{\text{surf}} - T_{\text{amb}}$ solely from current ($I^2, |I|, I$) and causal `dt`-aware EMAs ($\tau \in \{60, 300, 900, 1800\}$ s) rather than feeding potentially faulted $T_{\text{meas}}(t-1)$ or terminal voltage $V(t)$ back into $\hat{T}$. This preserves open-loop residual growth during slow heating faults and avoids masking `raised_resistance` voltage sag.
15. **Time-Based Persistence (120 s / 5 samples)**: Thermal severity escalation requires `persistence_s = 120.0` s and `min_persistence_samples = 5`, suppressing short 20–80 s end-of-deep-discharge polarization peaks (observed on `B0007` below 2.5 V) while preserving ~29+ min median lead time on gradual faults.
16. **Missing Ambient Degradation**: When `ambient_temp_c` is non-finite, `ThermalResidualModel` sets `ambient_missing = True`, lowers `thermal_confidence` from `1.0` to `0.5`, and falls back to the training-fold median ambient temperature.

## 2026-12-15 — Phase 5 Alert Engine, Replay & Dashboard Defaults

17. **Causal Cycle-to-Sample Attachment**: In `AlertEngine.evaluate()`, charge-only SoH and Drift results for `cycle = c` become causally active during the `discharge` step of `cycle = c` (after charge finishes) and for `cycle = c + 1` onward; during `charge` of `cycle = c`, only completed cycle `c - 1` states are read.
18. **Persistence, Hysteresis & Dual-Watch Synergy**: Sample-level escalation requires `escalate_min_samples = 2` (on top of `ThermalResidualModel`'s 120 s persistence) and cycle-level SoH escalation requires `2` consecutive cycles. De-escalation requires clearing both hysteresis margins (`1.5 pp` SoH, `0.8 °C` thermal) and a `120 s` / `5`-sample cooldown to prevent alert chatter. Two simultaneous `watch` modalities escalate to `warning`.
19. **LOCO Replay & Dashboard Separation**: `src/eval/replay.py` always trains SoH, Drift, and Thermal models strictly on `cell_id != target_cell` and never mutates raw data. Synthetic fault replays and dashboard views are gated behind explicit `is_synthetic=True` provenance flags and UI warning banners.

## 2026-12-15 — Phase 6 End-to-End Validation

20. **Four-Cell LOCO Integration Replay**: Phase 6 orchestrates the existing per-cell replay for every available cell, preserving prior phase implementations and saving its full replay artifacts under `phase6_*` names rather than overwriting Phase 1–5 outputs.
21. **Interpretation of Historical Metrics**: Historical static voltage/temperature trips are event comparators, not fault labels. False-warning rates are measured only in the held-out early-life evaluation window and are labeled as a proxy; synthetic fault detection and lead-time results remain separate and explicitly synthetic.
