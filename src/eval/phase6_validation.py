
"""LOCO end-to-end replay and final validation reporting for Phase 6.

Static voltage and temperature events are reported as threshold crossings.
They are not treated as confirmed physical BMS protection actions.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.baseline.static_bms import StaticBMSLimits
from src.config import load_config, resolve_path
from src.eval.replay import replay_cell


WARNING_SEVERITIES = ("warning", "critical")
WATCH_SEVERITIES = ("watch", "warning", "critical")


def _first_event(
    df: pd.DataFrame,
    mask: pd.Series,
) -> dict[str, Any] | None:
    """Return the earliest valid event based on elapsed time."""

    if df.empty or mask is None:
        return None

    matched = df.loc[mask.fillna(False)].copy()

    if matched.empty:
        return None

    matched["time_s"] = pd.to_numeric(
        matched["time_s"],
        errors="coerce",
    )

    matched["cycle"] = pd.to_numeric(
        matched["cycle"],
        errors="coerce",
    )

    matched = matched.loc[
        np.isfinite(matched["time_s"])
        & np.isfinite(matched["cycle"])
    ]

    if matched.empty:
        return None

    matched = matched.sort_values(
        ["time_s", "cycle"],
        kind="stable",
    )

    row = matched.iloc[0]

    return {
        "cycle": int(row["cycle"]),
        "time_s": float(row["time_s"]),
    }


def _lead_minutes(
    warning: dict[str, Any] | None,
    baseline_event: dict[str, Any] | None,
) -> float:
    """Calculate signed advisory warning lead time in minutes.

    Positive: warning occurred before the threshold crossing.
    Zero: both events occurred at the same time.
    Negative: warning occurred after the threshold crossing.
    """

    if warning is None or baseline_event is None:
        return np.nan

    try:
        warning_time = float(warning["time_s"])
        event_time = float(baseline_event["time_s"])
    except (KeyError, TypeError, ValueError):
        return np.nan

    if not np.isfinite(warning_time) or not np.isfinite(event_time):
        return np.nan

    return (event_time - warning_time) / 60.0


def _boolean_column(
    df: pd.DataFrame,
    preferred: str,
    fallback: str,
) -> pd.Series:
    """Read a boolean event column, supporting legacy replay files."""

    column = preferred if preferred in df.columns else fallback

    if column not in df.columns:
        raise ValueError(
            f"Replay output is missing both '{preferred}' and '{fallback}'."
        )

    return df[column].fillna(False).astype(bool)


def _cell_metrics(
    replay_df: pd.DataFrame,
    soh_df: pd.DataFrame,
    cycle_metadata: pd.DataFrame,
    healthy_max_cycle: int,
    healthy_min_soh_pct: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Calculate alert, threshold-crossing and SoH metrics for one cell."""

    if replay_df.empty:
        raise ValueError("Cannot calculate Phase 6 metrics from empty replay data.")

    required_replay = {
        "cell_id",
        "cycle",
        "time_s",
        "alert_severity",
    }

    missing = required_replay - set(replay_df.columns)

    if missing:
        raise ValueError(
            "Replay output is missing columns: "
            + ", ".join(sorted(missing))
        )

    watch = replay_df["alert_severity"].isin(WATCH_SEVERITIES)
    warning = replay_df["alert_severity"].isin(WARNING_SEVERITIES)

    # Prefer explicitly named threshold columns.
    # Fall back to legacy names for compatibility with older replay files.
    voltage_crossing = (
        _boolean_column(
            replay_df,
            "threshold_under_voltage",
            "trip_under_voltage",
        )
        | _boolean_column(
            replay_df,
            "threshold_over_voltage",
            "trip_over_voltage",
        )
    )

    temperature_crossing = _boolean_column(
        replay_df,
        "threshold_over_temp",
        "trip_over_temp",
    )

    any_crossing = (
        _boolean_column(
            replay_df,
            "any_threshold_crossing",
            "any_trip",
        )
        if "any_threshold_crossing" in replay_df.columns
        else voltage_crossing | temperature_crossing
    )

    first_warning = _first_event(replay_df, warning)
    first_voltage_crossing = _first_event(
        replay_df,
        voltage_crossing,
    )
    first_temperature_crossing = _first_event(
        replay_df,
        temperature_crossing,
    )
    first_any_crossing = _first_event(
        replay_df,
        any_crossing,
    )

    cell_id = str(replay_df["cell_id"].iloc[0])

    # Aggregate sample alerts to cycle-level alerts.
    cycle_alerts = replay_df.assign(
        _watch=watch.to_numpy(),
        _warning=warning.to_numpy(),
        _critical=(
            replay_df["alert_severity"] == "critical"
        ).to_numpy(),
    ).groupby("cycle", sort=True).agg(
        watch=("_watch", "any"),
        warning=("_warning", "any"),
        critical=("_critical", "any"),
    )

    # Identify early-life evaluation cycles.
    metadata = cycle_metadata.copy()

    metadata["soh_pct"] = pd.to_numeric(
        metadata["soh_pct"],
        errors="coerce",
    )

    metadata["cycle"] = pd.to_numeric(
        metadata["cycle"],
        errors="coerce",
    )

    labels = metadata.loc[
        (metadata["cell_id"].astype(str) == cell_id)
        & (metadata["step_type"] == "discharge")
        & np.isfinite(metadata["soh_pct"])
        & np.isfinite(metadata["cycle"])
        & (metadata["cycle"] >= 3)
        & (metadata["cycle"] <= healthy_max_cycle)
        & (metadata["soh_pct"] >= healthy_min_soh_pct),
        ["cycle", "soh_pct"],
    ].drop_duplicates("cycle")

    eligible_cycles = labels["cycle"].astype(int).tolist()

    false_warning_cycles = int(
        cycle_alerts.reindex(
            eligible_cycles,
            fill_value=False,
        )["warning"].sum()
    )

    false_warning_rate = (
        100.0 * false_warning_cycles / len(eligible_cycles)
        if eligible_cycles
        else np.nan
    )

    # SoH accuracy.
    if not soh_df.empty:
        required_soh = {
            "soh_status",
            "soh_pct",
            "soh_pred_pct",
        }

        missing_soh = required_soh - set(soh_df.columns)

        if missing_soh:
            raise ValueError(
                "SoH output is missing columns: "
                + ", ".join(sorted(missing_soh))
            )

        actual_soh = pd.to_numeric(
            soh_df["soh_pct"],
            errors="coerce",
        )

        predicted_soh = pd.to_numeric(
            soh_df["soh_pred_pct"],
            errors="coerce",
        )

        valid_mask = (
            (soh_df["soh_status"] == "available")
            & np.isfinite(actual_soh)
            & np.isfinite(predicted_soh)
        )

        soh_errors = (
            predicted_soh.loc[valid_mask].to_numpy(dtype=float)
            - actual_soh.loc[valid_mask].to_numpy(dtype=float)
        )
    else:
        soh_errors = np.array([], dtype=float)

    soh_mae = (
        float(np.mean(np.abs(soh_errors)))
        if len(soh_errors)
        else np.nan
    )

    soh_rmse = (
        float(np.sqrt(np.mean(soh_errors ** 2)))
        if len(soh_errors)
        else np.nan
    )

    warning_voltage_lead = _lead_minutes(
        first_warning,
        first_voltage_crossing,
    )

    warning_temperature_lead = _lead_minutes(
        first_warning,
        first_temperature_crossing,
    )

    warning_any_lead = _lead_minutes(
        first_warning,
        first_any_crossing,
    )

    metrics = {
        "cell_id": cell_id,
        "n_samples": int(len(replay_df)),
        "n_cycles": int(replay_df["cycle"].nunique()),

        "n_unavailable_thermal_samples": (
            int(
                (
                    replay_df["thermal_status"] == "unavailable"
                ).sum()
            )
            if "thermal_status" in replay_df.columns
            else 0
        ),

        "n_unavailable_alert_samples": int(
            (
                replay_df["alert_severity"] == "unavailable"
            ).sum()
        ),

        "watch_cycles": int(cycle_alerts["watch"].sum()),
        "warning_or_critical_cycles": int(
            cycle_alerts["warning"].sum()
        ),
        "critical_cycles": int(cycle_alerts["critical"].sum()),

        "healthy_eval_cycles": int(len(eligible_cycles)),
        "false_warning_or_critical_cycles": false_warning_cycles,
        "false_warning_or_critical_per_100_healthy_cycles": (
            false_warning_rate
        ),

        "first_warning_cycle": (
            first_warning["cycle"]
            if first_warning
            else None
        ),

        # New explicit threshold-crossing metric names.
        "first_static_voltage_threshold_crossing_cycle": (
            first_voltage_crossing["cycle"]
            if first_voltage_crossing
            else None
        ),

        "first_static_temperature_threshold_crossing_cycle": (
            first_temperature_crossing["cycle"]
            if first_temperature_crossing
            else None
        ),

        "first_static_any_threshold_crossing_cycle": (
            first_any_crossing["cycle"]
            if first_any_crossing
            else None
        ),

        "warning_lead_vs_voltage_threshold_crossing_min": (
            warning_voltage_lead
        ),

        "warning_lead_vs_temperature_threshold_crossing_min": (
            warning_temperature_lead
        ),

        "warning_lead_vs_any_threshold_crossing_min": (
            warning_any_lead
        ),

        # Legacy aliases retained for compatibility.
        "first_static_voltage_trip_cycle": (
            first_voltage_crossing["cycle"]
            if first_voltage_crossing
            else None
        ),

        "first_static_temperature_trip_cycle": (
            first_temperature_crossing["cycle"]
            if first_temperature_crossing
            else None
        ),

        "first_static_any_trip_cycle": (
            first_any_crossing["cycle"]
            if first_any_crossing
            else None
        ),

        "warning_lead_vs_voltage_trip_min": warning_voltage_lead,
        "warning_lead_vs_temperature_trip_min": (
            warning_temperature_lead
        ),
        "warning_lead_vs_any_static_trip_min": warning_any_lead,
    }

    soh_metrics = {
        "cell_id": cell_id,
        "n_soh_eval_cycles": int(len(soh_errors)),
        "soh_mae_pct_points": soh_mae,
        "soh_rmse_pct_points": soh_rmse,
    }

    return metrics, soh_metrics


def _format_table(df: pd.DataFrame) -> str:
    """Format a DataFrame as a Markdown table."""

    if df.empty:
        return "_No evaluable rows._"

    columns = list(df.columns)

    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]

    for row in df.to_dict(orient="records"):
        values = []

        for column in columns:
            value = row[column]

            if value is None:
                values.append("N/A")

            elif isinstance(value, (float, np.floating)):
                if not np.isfinite(value):
                    values.append("N/A")
                else:
                    values.append(
                        f"{float(value):.3f}".rstrip("0").rstrip(".")
                    )

            else:
                values.append(str(value))

        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)


def _synthetic_summary(
    fault_path: Path,
) -> dict[str, Any] | None:
    """Summarize Phase 4 synthetic fault results separately."""

    if not fault_path.exists():
        return None

    faults = pd.read_parquet(fault_path)

    if faults.empty:
        return None

    required = {
        "lead_time_min",
        "detected_warning_plus",
        "baseline_60c_tripped",
    }

    missing = required - set(faults.columns)

    if missing:
        raise ValueError(
            "Synthetic fault results are missing columns: "
            + ", ".join(sorted(missing))
        )

    lead = pd.to_numeric(
        faults["lead_time_min"],
        errors="coerce",
    )

    valid_lead = lead[np.isfinite(lead)]

    return {
        "trials": int(len(faults)),

        "warning_detection_pct": (
            100.0
            * float(
                faults["detected_warning_plus"]
                .fillna(False)
                .astype(bool)
                .mean()
            )
        ),

        "static_temperature_crossing_pct": (
            100.0
            * float(
                faults["baseline_60c_tripped"]
                .fillna(False)
                .astype(bool)
                .mean()
            )
        ),

        "median_lead_min_when_static_crossed": (
            float(valid_lead.median())
            if not valid_lead.empty
            else np.nan
        ),
    }


def _write_validation_report(
    report_path: Path,
    cell_metrics: pd.DataFrame,
    soh_metrics: pd.DataFrame,
    limits: StaticBMSLimits,
    synthetic: dict[str, Any] | None,
) -> None:
    """Generate the final Phase 6 Markdown validation report."""

    pooled_soh = soh_metrics[
        soh_metrics["n_soh_eval_cycles"] > 0
    ]

    total_healthy = int(
        cell_metrics["healthy_eval_cycles"].sum()
    )

    total_false = int(
        cell_metrics[
            "false_warning_or_critical_cycles"
        ].sum()
    )

    false_rate = (
        100.0 * total_false / total_healthy
        if total_healthy
        else np.nan
    )

    pooled_soh_n = int(
        pooled_soh["n_soh_eval_cycles"].sum()
    )

    pooled_soh_mae = (
        float(
            np.average(
                pooled_soh["soh_mae_pct_points"],
                weights=pooled_soh["n_soh_eval_cycles"],
            )
        )
        if pooled_soh_n
        else np.nan
    )

    lead_columns = [
        "warning_lead_vs_voltage_threshold_crossing_min",
        "warning_lead_vs_temperature_threshold_crossing_min",
        "warning_lead_vs_any_threshold_crossing_min",
    ]

    lead_rows = []

    for column in lead_columns:
        values = pd.to_numeric(
            cell_metrics[column],
            errors="coerce",
        ).dropna()

        lead_rows.append(
            {
                "comparison": column.replace(
                    "warning_lead_vs_", ""
                ).replace("_min", ""),
                "cells_with_both_events": int(len(values)),
                "median_signed_lead_min": (
                    float(values.median())
                    if not values.empty
                    else np.nan
                ),
                "positive_lead_cells": int((values > 0).sum()),
                "negative_lead_cells": int((values < 0).sum()),
            }
        )

    lines = [
        "# Phase 6 End-to-End Validation Report",
        "",
        "## Scope and method",
        "",
        "- Historical telemetry is replayed cell-by-cell using leave-one-cell-out (LOCO) models.",
        "- For each held-out cell, SoH, drift, and thermal models are fitted using the other cells.",
        "- Advisory alerts are evaluated alongside fixed static voltage and temperature thresholds.",
        (
            f"- Static comparison limits: "
            f"{limits.voltage_min_v:g}–{limits.voltage_max_v:g} V "
            f"and {limits.surface_temp_max_c:g} °C."
        ),
        "- Static threshold crossings are telemetry comparator results, not confirmed physical BMS protection actions.",
        "- Per-sample replay outputs, alert events, SoH predictions, drift scores, and summary metrics are saved as Phase 6 artifacts.",
        "",
        "## Historical LOCO metrics",
        "",
    ]

    if np.isfinite(pooled_soh_mae):
        lines.append(
            f"- **Pooled SoH MAE**: {pooled_soh_mae:.3f} percentage points "
            f"across {pooled_soh_n} available labeled cycles."
        )
    else:
        lines.append(
            "- **Pooled SoH MAE**: unavailable; no eligible labeled cycles."
        )

    if np.isfinite(false_rate):
        lines.append(
            f"- **Warning/Critical rate in held-out early-life evaluation windows**: "
            f"{total_false}/{total_healthy} cell-cycles = "
            f"{false_rate:.3f} per 100."
        )
    else:
        lines.append(
            "- **Warning/Critical rate in held-out early-life evaluation windows**: unavailable."
        )

    lines.extend(
        [
            "- The early-life window follows the configured cycle and SoH criteria.",
            "- This false-alarm proxy is not a fully adjudicated false-positive rate because the dataset has no fault annotations.",
            "- Invalid sensor samples remain unavailable rather than being classified as healthy.",
            "",
            "### Per-cell results",
            "",
            _format_table(cell_metrics),
            "",
            "### SoH accuracy",
            "",
            _format_table(soh_metrics),
            "",
            "### Advisory warning lead relative to static threshold crossings",
            "",
            "- Positive lead: the advisory warning occurred before the threshold crossing.",
            "- Zero lead: both events occurred at the same time.",
            "- Negative lead: the threshold crossing occurred before the advisory warning.",
            "- N/A: one or both events were absent.",
            "- A negative lead is a chronological comparison, not proof of an actual BMS failure or protection event.",
            "",
            _format_table(pd.DataFrame(lead_rows)),
            "",
            "### Synthetic fault evidence from Phase 4",
            "",
        ]
    )

    if synthetic is None:
        lines.append(
            "_No synthetic fault results artifact was available._"
        )
    else:
        lines.extend(
            [
                f"- **Trials**: {synthetic['trials']} (synthetic only).",
                f"- **Warning/Critical detection rate**: {synthetic['warning_detection_pct']:.1f}%.",
                f"- **Static 60 °C threshold crossing rate**: {synthetic['static_temperature_crossing_pct']:.1f}%.",
            ]
        )

        median_lead = synthetic[
            "median_lead_min_when_static_crossed"
        ]

        if np.isfinite(median_lead):
            lines.append(
                f"- **Median lead where the static temperature threshold crossed**: {median_lead:.3f} min."
            )
        else:
            lines.append(
                "- **Median lead where the static temperature threshold crossed**: unavailable."
            )

        lines.extend(
            [
                "",
                "> Synthetic fault results are evaluation-only and do not establish real-world fault prediction performance.",
            ]
        )

    lines.extend(
        [
            "",
            "## Limitations and safety",
            "",
            "- NASA PCoE aging telemetry is not a controlled fault dataset.",
            "- It supports SoH and aging/drift analysis but cannot establish true fault sensitivity, specificity, or real fault-warning lead time.",
            "- Voltage and temperature threshold crossings are observed comparator events, not ground-truth failures. A static voltage crossing may occur during a normal discharge test endpoint.",
            "- Synthetic gradual faults do not prove prediction of sudden internal shorts or thermal runaway.",
            "- This pipeline does not replace certified battery protection hardware or control the BMS.",
            "- Results from four laboratory cells do not establish fleet, battery-pack, or embedded-device performance.",
            "",
            "**The pipeline remains advisory-only. Hardware protection thresholds are unchanged.**",
            "",
        ]
    )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def _upsert_results_link(
    results_path: Path,
    report_path: Path,
) -> None:
    """Insert or update the Phase 6 report link in RESULTS.md."""

    marker = "## Phase 6: End-to-End Integration and Validation"

    existing = (
        results_path.read_text(encoding="utf-8")
        if results_path.exists()
        else "# Validation Results\n"
    )

    section = "\n".join(
        [
            marker,
            "",
            f"- Final LOCO replay metrics and limitations: "
            f"[`{report_path.name}`]({report_path.name}).",
        ]
    )

    if marker in existing:
        head = existing.split(marker, 1)[0].rstrip()
        updated = head + "\n\n" + section + "\n"
    else:
        updated = existing.rstrip() + "\n\n" + section + "\n"

    results_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_path.write_text(
        updated,
        encoding="utf-8",
    )


def run_phase6(
    base_cfg_path: str | Path = "configs/base.yaml",
    features_cfg_path: str | Path = "configs/features.yaml",
    models_cfg_path: str | Path = "configs/models.yaml",
    alerts_cfg_path: str | Path = "configs/alerts.yaml",
) -> dict[str, Any]:
    """Run full historical LOCO replays and write Phase 6 artifacts."""

    base_cfg = load_config(base_cfg_path)
    models_cfg = load_config(models_cfg_path)

    processed_dir = resolve_path(
        base_cfg["paths"]["processed_dir"]
    )

    reports_dir = resolve_path(
        base_cfg["paths"]["reports_dir"]
    )

    samples_path = (
        processed_dir / "nasa_pcoe_samples.parquet"
    )

    cycles_path = (
        processed_dir / "nasa_pcoe_cycles.parquet"
    )

    missing = [
        path
        for path in (samples_path, cycles_path)
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Phase 6 requires Phase 1 processed inputs; missing: "
            + ", ".join(str(path) for path in missing)
        )

    samples = pd.read_parquet(samples_path)
    cycle_metadata = pd.read_parquet(cycles_path)

    cells = list(
        dict.fromkeys(
            samples["cell_id"].astype(str).tolist()
        )
    )

    if len(cells) < 2:
        raise ValueError(
            "Phase 6 LOCO replay requires at least two cells."
        )

    thermal_cfg = models_cfg.get("thermal", {})

    healthy_max_cycle = int(
        thermal_cfg.get("healthy_max_cycle", 25)
    )

    healthy_min_soh_pct = float(
        thermal_cfg.get("healthy_min_soh_pct", 88.0)
    )

    limits = StaticBMSLimits.from_config(base_cfg)

    processed_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics_rows: list[dict[str, Any]] = []
    soh_rows: list[dict[str, Any]] = []

    events_parts: list[pd.DataFrame] = []
    soh_parts: list[pd.DataFrame] = []
    drift_parts: list[pd.DataFrame] = []

    replay_paths: list[Path] = []

    for index, cell_id in enumerate(cells, start=1):
        print(
            f"[Phase 6] Processing cell {index}/{len(cells)}: {cell_id}"
        )

        result = replay_cell(
            cell_id,
            base_cfg_path=base_cfg_path,
            features_cfg_path=features_cfg_path,
            models_cfg_path=models_cfg_path,
            alerts_cfg_path=alerts_cfg_path,
            save_outputs=False,
        )

        replay_df = result["replay_df"]

        replay_path = (
            processed_dir
            / f"phase6_replay_{cell_id}.parquet"
        )

        replay_df.to_parquet(
            replay_path,
            index=False,
        )

        replay_paths.append(replay_path)

        metrics, soh_metrics = _cell_metrics(
            replay_df,
            result["soh_preds"],
            cycle_metadata,
            healthy_max_cycle,
            healthy_min_soh_pct,
        )

        metrics_rows.append(metrics)
        soh_rows.append(soh_metrics)

        events_parts.append(result["alert_events"])
        soh_parts.append(result["soh_preds"])
        drift_parts.append(result["drift_scores"])

    cell_metrics = pd.DataFrame(metrics_rows)
    soh_metrics = pd.DataFrame(soh_rows)

    events = (
        pd.concat(events_parts, ignore_index=True)
        if events_parts
        else pd.DataFrame()
    )

    soh_predictions = (
        pd.concat(soh_parts, ignore_index=True)
        if soh_parts
        else pd.DataFrame()
    )

    drift_scores = (
        pd.concat(drift_parts, ignore_index=True)
        if drift_parts
        else pd.DataFrame()
    )

    # Save Phase 6 outputs.
    metrics_path = (
        processed_dir / "phase6_cell_metrics.parquet"
    )

    soh_metrics_path = (
        processed_dir / "phase6_soh_metrics.parquet"
    )

    events_path = (
        processed_dir / "phase6_alert_events.parquet"
    )

    soh_path = (
        processed_dir / "phase6_soh_predictions.parquet"
    )

    drift_path = (
        processed_dir / "phase6_drift_scores.parquet"
    )

    cell_metrics.to_parquet(
        metrics_path,
        index=False,
    )

    soh_metrics.to_parquet(
        soh_metrics_path,
        index=False,
    )

    events.to_parquet(
        events_path,
        index=False,
    )

    soh_predictions.to_parquet(
        soh_path,
        index=False,
    )

    drift_scores.to_parquet(
        drift_path,
        index=False,
    )

    # Generate final report.
    report_path = (
        reports_dir / "PHASE6_VALIDATION.md"
    )

    synthetic = _synthetic_summary(
        processed_dir / "phase4_synthetic_fault_results.parquet"
    )

    _write_validation_report(
        report_path,
        cell_metrics,
        soh_metrics,
        limits,
        synthetic,
    )

    _upsert_results_link(
        reports_dir / "RESULTS.md",
        report_path,
    )

    return {
        "cell_metrics": cell_metrics,
        "soh_metrics": soh_metrics,
        "cell_metrics_parquet": metrics_path,
        "soh_metrics_parquet": soh_metrics_path,
        "alert_events_parquet": events_path,
        "soh_predictions_parquet": soh_path,
        "drift_scores_parquet": drift_path,
        "report_path": report_path,
        "replay_paths": replay_paths,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Phase 6 end-to-end battery validation."
    )

    parser.add_argument(
        "--base-config",
        default="configs/base.yaml",
    )

    parser.add_argument(
        "--features-config",
        default="configs/features.yaml",
    )

    parser.add_argument(
        "--models-config",
        default="configs/models.yaml",
    )

    parser.add_argument(
        "--alerts-config",
        default="configs/alerts.yaml",
    )

    args = parser.parse_args()

    result = run_phase6(
        args.base_config,
        args.features_config,
        args.models_config,
        args.alerts_config,
    )

    print("\n=== PHASE 6 CELL METRICS ===")
    print(
        result["cell_metrics"].to_string(index=False)
    )

    print("\n=== PHASE 6 SOH METRICS ===")
    print(
        result["soh_metrics"].to_string(index=False)
    )

    print(
        f"\nPhase 6 report: {result['report_path']}"
    )


if __name__ == "__main__":
    main()
