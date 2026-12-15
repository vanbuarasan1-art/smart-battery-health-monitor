"""Phase 4 evaluation: LOCO healthy thermal baseline, false alarms, and synthetic fault lead time."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.baseline.static_bms import StaticBMSBaseline, StaticBMSLimits
from src.config import load_config, resolve_path
from src.eval.fault_injector import build_fault_specs_from_config, inject_thermal_fault
from src.eval.splits import leave_one_cell_out_splits, validate_no_cell_overlap
from src.features.streaming_features import extract_streaming_features
from src.models.thermal import ThermalConfig, ThermalResidualModel


def _format_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for row in df.to_dict(orient="records"):
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def _upsert_results_section(results_path: Path, section_md: str) -> None:
    marker = "## Phase 4: Thermal Residual Model & Synthetic Fault Injection"
    existing = results_path.read_text(encoding="utf-8") if results_path.exists() else "# Validation Results\n"
    if marker in existing:
        head = existing.split(marker)[0].rstrip()
        tail = ""
        rest = existing.split(marker, 1)[1]
        for next_hdr in ("## Phase 5:", "## Phase 6:"):
            if next_hdr in rest:
                idx = rest.index(next_hdr)
                tail = "\n\n" + rest[idx:].lstrip()
                break
        updated = head + "\n\n" + section_md.strip() + tail + "\n"
    else:
        updated = existing.rstrip() + "\n\n" + section_md.strip() + "\n"
    results_path.write_text(updated, encoding="utf-8")


def _generate_phase4_plot(
    example_trace: pd.DataFrame,
    fault_df: pd.DataFrame,
    plots_dir: Path,
) -> Path:
    plots_dir.mkdir(parents=True, exist_ok=True)
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Example Synthetic Fault (B0005 Medium Added Heating): Temp & Residual",
            "Synthetic Fault Lead Time Over 60 °C Static Cutoff (min)",
        ),
    )

    if not example_trace.empty:
        rel_min = (example_trace["time_s"] - example_trace["synthetic_fault_start_time_s"]) / 60.0
        fig.add_trace(
            go.Scatter(x=rel_min, y=example_trace["surface_temp_c"], name="Measured Temp (Synthetic)"),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=rel_min, y=example_trace["expected_temp_c"], name="Expected Temp (Model)", line={"dash": "dot"}),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=rel_min, y=example_trace["thermal_residual_smooth_c"], name="Smoothed Residual (°C)"),
            row=1,
            col=1,
        )
        fig.add_hline(y=60.0, line_dash="dash", line_color="red", annotation_text="60 °C Cutoff", row=1, col=1)

    with_lead = fault_df[fault_df["lead_time_min"].notna()]
    for sev, grp in with_lead.groupby("severity", sort=False):
        fig.add_trace(
            go.Bar(x=grp["fault_type"] + " (" + grp["cell_id"] + ")", y=grp["lead_time_min"], name=f"Lead {sev}"),
            row=1,
            col=2,
        )
    fig.add_hline(y=5.0, line_dash="dash", line_color="green", annotation_text="5 min target", row=1, col=2)

    fig.update_xaxes(title_text="Minutes Since Fault Start", row=1, col=1)
    fig.update_yaxes(title_text="Temperature / Residual (°C)", row=1, col=1)
    fig.update_yaxes(title_text="Lead Time (minutes)", row=1, col=2)
    fig.update_layout(
        title="Phase 4 Thermal Residual Monitoring & Synthetic Fault Evaluation",
        template="plotly_white",
        height=520,
    )
    out_path = plots_dir / "phase4_thermal_residuals_and_faults.html"
    fig.write_html(str(out_path))
    return out_path


def run_phase4(
    base_cfg_path: str | Path = "configs/base.yaml",
    features_cfg_path: str | Path = "configs/features.yaml",
    models_cfg_path: str | Path = "configs/models.yaml",
) -> dict[str, Any]:
    base_cfg = load_config(base_cfg_path)
    feat_cfg = load_config(features_cfg_path)
    models_cfg = load_config(models_cfg_path)

    processed_dir = resolve_path(base_cfg["paths"]["processed_dir"])
    reports_dir = resolve_path(base_cfg["paths"]["reports_dir"])
    plots_dir = resolve_path(base_cfg["paths"]["plots_dir"])

    samples_df = pd.read_parquet(processed_dir / "nasa_pcoe_samples.parquet")
    cycles_df = pd.read_parquet(processed_dir / "nasa_pcoe_cycles.parquet")

    tcfg = ThermalConfig.from_config(models_cfg, feat_cfg)
    limits = StaticBMSLimits.from_config(base_cfg)
    baseline_bms = StaticBMSBaseline(limits)

    # Identify healthy cycles from cycle metadata (only used to select healthy training/eval cycles)
    dis = cycles_df[
        (cycles_df["step_type"] == "discharge") & cycles_df["soh_pct"].notna()
    ][["cell_id", "cycle", "soh_pct"]]
    healthy_pairs = set(
        zip(
            dis.loc[
                (dis["cycle"] >= 2)
                & (dis["cycle"] <= tcfg.healthy_max_cycle)
                & (dis["soh_pct"] >= tcfg.healthy_min_soh_pct),
                "cell_id",
            ].astype(str),
            dis.loc[
                (dis["cycle"] >= 2)
                & (dis["cycle"] <= tcfg.healthy_max_cycle)
                & (dis["soh_pct"] >= tcfg.healthy_min_soh_pct),
                "cycle",
            ].astype(int),
        )
    )

    is_healthy_row = [
        (str(cid), int(cyc)) in healthy_pairs
        for cid, cyc in zip(samples_df["cell_id"], samples_df["cycle"])
    ]
    healthy_df = samples_df.loc[is_healthy_row].copy().reset_index(drop=True)
    healthy_feats = extract_streaming_features(healthy_df, feat_cfg)

    healthy_metrics: list[dict[str, Any]] = []
    fault_results: list[dict[str, Any]] = []
    healthy_scored_parts: list[pd.DataFrame] = []
    example_trace = pd.DataFrame()

    for train_idx, test_idx, held_out_cell in leave_one_cell_out_splits(healthy_df):
        tr_df = healthy_df.iloc[train_idx].copy()
        te_df = healthy_df.iloc[test_idx].copy()
        validate_no_cell_overlap(tr_df, te_df)

        tr_feats = healthy_feats.iloc[train_idx]
        te_feats = healthy_feats.iloc[test_idx]

        model = ThermalResidualModel(tcfg, feat_cfg).fit(tr_df, streaming_feats=tr_feats)
        scored_healthy = model.score(te_df, streaming_feats=te_feats)
        scored_healthy["held_out_cell"] = held_out_cell
        healthy_scored_parts.append(scored_healthy)

        valid_h = scored_healthy[scored_healthy["thermal_status"] == "available"]
        # False Warning or Critical alerts per healthy cell-cycle (exclude cycle 2 warmup)
        eval_cycles = valid_h[valid_h["cycle"] >= 3]
        n_eval_cyc = int(eval_cycles["cycle"].nunique())
        cyc_alert_flags = (
            eval_cycles.groupby("cycle")["thermal_severity"]
            .apply(lambda s: bool(s.isin(["warning", "critical"]).any()))
        )
        n_false_wc_cycles = int(cyc_alert_flags.sum())
        n_watch_cycles = int(
            eval_cycles.groupby("cycle")["thermal_severity"]
            .apply(lambda s: bool((s == "watch").any()))
            .sum()
        )
        res_vals = valid_h["thermal_residual_c"].to_numpy(dtype=float)

        healthy_metrics.append(
            {
                "cell_id": held_out_cell,
                "healthy_eval_cycles": n_eval_cyc,
                "mae_c": round(float(np.mean(np.abs(res_vals))), 3),
                "rmse_c": round(float(np.sqrt(np.mean(res_vals**2))), 3),
                "p95_residual_c": round(float(np.percentile(res_vals, 95)), 3),
                "watch_cycles": n_watch_cycles,
                "false_warning_or_critical_cycles": n_false_wc_cycles,
                "false_wc_per_100_cycles": round(100.0 * n_false_wc_cycles / max(n_eval_cyc, 1), 2),
            }
        )

        # Synthetic fault injection on held-out cell window (cycles 10..15)
        window_df = te_df[te_df["cycle"].between(10, 15)].copy().reset_index(drop=True)
        cyc11_rows = window_df[window_df["cycle"] == 11]
        if cyc11_rows.empty:
            continue
        fault_start_t = float(cyc11_rows["time_s"].iloc[0])

        for spec in build_fault_specs_from_config(models_cfg, start_time_s=fault_start_t):
            faulted = inject_thermal_fault(window_df, spec)
            f_scored = model.score(faulted)
            bms_eval = baseline_bms.evaluate_samples(faulted)

            post_fault = f_scored["time_s"] >= fault_start_t
            wc_hits = f_scored[post_fault & f_scored["thermal_severity"].isin(["warning", "critical"])]
            watch_hits = f_scored[post_fault & f_scored["thermal_severity"].isin(["watch", "warning", "critical"])]
            bms_ot_hits = faulted[post_fault & bms_eval["trip_over_temp"]]

            t_wc = float(wc_hits["time_s"].iloc[0]) if not wc_hits.empty else np.nan
            t_watch = float(watch_hits["time_s"].iloc[0]) if not watch_hits.empty else np.nan
            t_bms = float(bms_ot_hits["time_s"].iloc[0]) if not bms_ot_hits.empty else np.nan

            lead_min = (
                (t_bms - t_wc) / 60.0
                if (np.isfinite(t_bms) and np.isfinite(t_wc))
                else np.nan
            )

            fault_results.append(
                {
                    "is_synthetic": True,
                    "cell_id": held_out_cell,
                    "fault_type": spec.fault_type,
                    "severity": spec.severity,
                    "magnitude": spec.magnitude,
                    "detected_watch_plus": not watch_hits.empty,
                    "detected_warning_plus": not wc_hits.empty,
                    "baseline_60c_tripped": not bms_ot_hits.empty,
                    "time_to_warning_min": round((t_wc - fault_start_t) / 60.0, 2)
                    if np.isfinite(t_wc)
                    else np.nan,
                    "lead_time_min": round(lead_min, 2) if np.isfinite(lead_min) else np.nan,
                    "peak_temp_c": round(float(faulted["surface_temp_c"].max()), 2),
                    "peak_residual_smooth_c": round(
                        float(f_scored["thermal_residual_smooth_c"].max()), 2
                    ),
                }
            )

            if (
                held_out_cell == "B0005"
                and spec.fault_type == "added_heating"
                and spec.severity == "medium"
            ):
                example_trace = pd.concat(
                    [
                        faulted[["time_s", "surface_temp_c", "synthetic_fault_start_time_s"]],
                        f_scored[["expected_temp_c", "thermal_residual_smooth_c"]],
                    ],
                    axis=1,
                )

    healthy_metrics_df = pd.DataFrame(healthy_metrics)
    fault_df = pd.DataFrame(fault_results)
    healthy_scored_df = pd.concat(healthy_scored_parts, ignore_index=True)

    # Aggregate metrics
    total_h_cyc = int(healthy_metrics_df["healthy_eval_cycles"].sum())
    total_fa_cyc = int(healthy_metrics_df["false_warning_or_critical_cycles"].sum())
    pooled_fa_per_100 = round(100.0 * total_fa_cyc / max(total_h_cyc, 1), 2)

    det_rate_wc = round(100.0 * float(fault_df["detected_warning_plus"].mean()), 1)
    det_rate_watch = round(100.0 * float(fault_df["detected_watch_plus"].mean()), 1)
    bms_trip_rate = round(100.0 * float(fault_df["baseline_60c_tripped"].mean()), 1)
    valid_leads = fault_df["lead_time_min"].dropna()
    med_lead_min = round(float(valid_leads.median()), 2) if not valid_leads.empty else np.nan

    by_fault_type = (
        fault_df.groupby("fault_type", sort=False)
        .agg(
            n_trials=("cell_id", "count"),
            detected_warning_pct=("detected_warning_plus", lambda s: round(100.0 * s.mean(), 1)),
            baseline_60c_pct=("baseline_60c_tripped", lambda s: round(100.0 * s.mean(), 1)),
            median_lead_min=("lead_time_min", lambda s: round(float(s.dropna().median()), 2) if s.dropna().size else np.nan),
        )
        .reset_index()
    )
    by_fault_type.insert(0, "is_synthetic", True)

    healthy_out = processed_dir / "phase4_healthy_thermal_scores.parquet"
    fault_out = processed_dir / "phase4_synthetic_fault_results.parquet"
    healthy_scored_df.to_parquet(healthy_out, index=False)
    fault_df.to_parquet(fault_out, index=False)

    plot_path = _generate_phase4_plot(example_trace, fault_df, plots_dir)
    results_path = reports_dir / "RESULTS.md"

    section_md = "\n".join(
        [
            "## Phase 4: Thermal Residual Model & Synthetic Fault Injection",
            "",
            "- **Model**: Causal `dt`-aware current EMAs ($\\tau \\in \\{60, 300, 900, 1800\\}$ s) + Ridge regression predicting $T_{\\text{surf}} - T_{\\text{amb}}$, trained strictly on healthy early cycles (`cycle 2..25`, `SoH >= 88%`) of the 3 training cells in each LOCO fold.",
            f"- **Healthy LOCO False-Alarm Rate (Real Telemetry)**: **{total_fa_cyc} / {total_h_cyc}** cycles = **{pooled_fa_per_100:.2f} per 100 healthy cell-cycles** (target $< 1$ per 100).",
            "",
            "### Healthy LOCO Thermal Residual Accuracy (Real NASA Telemetry)",
            "",
            _format_table(healthy_metrics_df),
            "",
            "### Controlled Synthetic Fault Injection Summary (**SYNTHETIC DATA ONLY**)",
            "",
            "> [!WARNING]",
            "> Every result below uses **synthetically injected faults** (`is_synthetic=True`) superimposed on held-out NASA cycles `10–15`. These results evaluate model sensitivity to gradual thermal anomalies and are **not** evidence of real thermal runaway prediction.",
            "",
            f"- **Injected fault detection rate (Warning/Critical)**: **{det_rate_wc:.1f}%** (Watch+: **{det_rate_watch:.1f}%**; target $\\ge 90\\%$, across {len(fault_df)} synthetic trials).",
            f"- **Static 60 °C BMS trip rate on same synthetic trials**: **{bms_trip_rate:.1f}%**.",
            f"- **Median lead time over 60 °C static cutoff (on trials where static cutoff trips)**: **{med_lead_min} min** (target $\\ge 5.0$ min).",
            "",
            "#### By Synthetic Fault Type",
            "",
            _format_table(by_fault_type),
            "",
            "#### All Synthetic Fault Trials (`is_synthetic=True`)",
            "",
            _format_table(fault_df),
            "",
            f"- Plot: `{plot_path.as_posix()}`",
        ]
    )
    _upsert_results_section(results_path, section_md)

    return {
        "healthy_scores_parquet": healthy_out,
        "fault_results_parquet": fault_out,
        "healthy_metrics": healthy_metrics_df,
        "fault_results": fault_df,
        "by_fault_type": by_fault_type,
        "pooled_false_wc_per_100": pooled_fa_per_100,
        "detection_rate_warning_pct": det_rate_wc,
        "median_lead_min": med_lead_min,
        "plot_path": plot_path,
        "results_path": results_path,
    }


if __name__ == "__main__":
    res = run_phase4()
    print("=== Healthy LOCO Metrics ===")
    print(res["healthy_metrics"].to_string(index=False))
    print(f"Pooled false Warning/Critical per 100 healthy cycles: {res['pooled_false_wc_per_100']}")
    print("\n=== Synthetic Fault Summary (is_synthetic=True) ===")
    print(res["by_fault_type"].to_string(index=False))
    print(f"Overall Warning+ detection: {res['detection_rate_warning_pct']}%, Median lead over 60C: {res['median_lead_min']} min")
