# Role

You are a senior ML engineer with battery management system experience. Build the project described in `docs/PRD.md`. Read it fully before doing anything. If this prompt and the PRD conflict, tell me and ask.

# Project

A lightweight Python pipeline that reads multi-cycle voltage, current and surface temperature data from lithium-ion cells and:

1. Estimates State of Health (SoH) per cycle, with an uncertainty range
2. Detects cell drift from its own early-life baseline and from peer cells
3. Detects temperature rise that current and ambient conditions do not explain
4. Raises Watch, Warning or Critical alerts earlier than a static-threshold baseline

It is an advisory layer only. It never controls or overrides hardware protection.

# How to work

- Start with a written implementation plan and task list. Wait for my approval before writing code.
- Build one phase at a time. After each phase, run the tests, show me the results and stop.
- Keep the code simple and readable. Add a dependency only when it clearly earns its place.
- Never invent data, results or metrics. If a dataset is missing or a target is not met, say so.
- Ask me when a decision changes the architecture. Otherwise choose a sensible default and record it in `docs/DECISIONS.md`.

# Stack

Python 3.11+, pandas, NumPy, SciPy, scikit-learn, LightGBM, Plotly, Streamlit, pytest. Settings live in YAML files, not in code.

# Structure

```
configs/            thresholds, paths, model settings
data/raw/           original files, never edited, not committed
data/processed/     cleaned Parquet files
src/ingest/         dataset loaders and validation
src/features/       per-cycle and streaming features
src/models/         soh.py, drift.py, thermal.py
src/alerts/         severity and persistence logic
src/baseline/       static-threshold BMS
src/eval/           splits, metrics, fault injection, replay
app/                Streamlit dashboard
tests/
docs/
```

# Data

- Start with the NASA PCoE Li-ion aging dataset (18650 cells, .mat files). Tell me exactly which files to download and where to put them if you cannot fetch them.
- Common schema: `cell_id, cycle, time_s, voltage_v, current_a, surface_temp_c, ambient_temp_c, step_type`.
- Validate for missing, stuck, out-of-range and non-monotonic timestamp values. Flag them; do not silently fill them.
- Keep the loader interface generic so the Severson dataset and my own bench data can be added later.
- Report the real sampling rate. Do not assume 1 Hz.

# Phases

**Phase 1: Data and baseline.** Loader, validation, exploratory plots, and a static-threshold baseline (default limits: 2.5 to 4.25 V and 60 °C, all configurable).
Done when: all NASA cells replay end to end and a data-quality report exists.

**Phase 2: SoH.** Features: partial-curve voltage statistics, incremental capacity (dQ/dV), internal resistance proxy, constant-current and constant-voltage charge durations, temperature rise. Compare ridge regression with LightGBM, using quantiles or conformal intervals for uncertainty.
Done when: error on held-out cells is reported against the target of 2 percentage points mean absolute error.

**Phase 3: Drift.** Robust z-scores or CUSUM on features against each cell's first N usable cycles, plus comparison with cells tested under the same conditions.
Done when: detection cycle is reported per cell, relative to the 80% SoH point.

**Phase 4: Thermal.** Predict expected temperature from current, ambient temperature and recent history, trained on healthy cycles only. Score the residual and its rate of rise. Build a fault injector for gradual added heating, raised resistance and reduced cooling.
Done when: detection rate, false alarms and lead time over the baseline are reported for several fault sizes.

**Phase 5: Alerts, replay and dashboard.** Combine the three outputs, require persistence before escalating, and give each alert the cell, severity, reason and confidence. Dashboard shows SoH trends, temperature residuals and alert history.
Done when: one command replays a cell and compares our alert times with the baseline.

**Phase 6: Lightweight check.** Measure model size, memory and inference time. Report what would be needed to run on a Cortex-M4-class microcontroller (limits: 200 KB model, 64 KB working memory). Do not port yet.

# Rules that protect the results

- Split train and test by cell, never by cycle or row.
- Never use a cycle's own measured capacity, or anything derived from its full discharge, as an input when estimating that cycle's SoH.
- Features at time t use only data available at or before t.
- Fit scalers and thresholds on training cells only.
- Label every result from injected faults as synthetic. It is not evidence of real thermal runaway prediction.
- With few cells, use leave-one-cell-out and report per-cell results, not only the average.
- On bad or missing data, report "unavailable", never "healthy".

# Targets (proposed, not guaranteed)

| Metric | Target |
| --- | --- |
| SoH mean absolute error, unseen cells | 2 points or less |
| Injected thermal faults detected | 90% or more |
| Median lead time over static cutoff | 5 minutes or more |
| Drifting cells flagged before 80% SoH | 80% or more |
| False Warning or Critical alerts | Under 1 per 100 healthy cell-cycles |

# Final deliverables

Working code, tests, a README with setup and run commands, and `docs/RESULTS.md` with metrics, plots and limitations.

Begin with the implementation plan only.
