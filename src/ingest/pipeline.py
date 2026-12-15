"""Phase 1 end-to-end ingestion, validation, static-baseline replay, and reporting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.baseline.static_bms import StaticBMSBaseline, StaticBMSLimits
from src.config import load_config, resolve_path
from src.ingest.nasa_pcoe import NasaPcoeLoader
from src.ingest.validate import validate_samples


def _generate_exploratory_plots(
    samples_df: pd.DataFrame,
    cycles_df: pd.DataFrame,
    sampling_stats: list[dict[str, Any]],
    plots_dir: Path,
) -> list[Path]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    # 1. Capacity & SoH fade curves
    discharge_meta = cycles_df[
        (cycles_df["step_type"] == "discharge") & cycles_df["soh_pct"].notna()
    ].copy()
    fig_soh = go.Figure()
    for cell_id, grp in discharge_meta.groupby("cell_id", sort=False):
        fig_soh.add_trace(
            go.Scatter(
                x=grp["cycle"],
                y=grp["soh_pct"],
                mode="lines+markers",
                marker={"size": 4},
                name=cell_id,
            )
        )
    fig_soh.add_hline(y=80.0, line_dash="dash", line_color="red", annotation_text="80% SoH")
    fig_soh.update_layout(
        title="NASA PCoE Cells: Discharge State of Health (SoH %) vs. Cycle",
        xaxis_title="Operational Cycle",
        yaxis_title="SoH (% of 2.0 Ah rated)",
        template="plotly_white",
    )
    soh_path = plots_dir / "phase1_soh_fade.html"
    fig_soh.write_html(str(soh_path))
    created.append(soh_path)

    # 2. Real sampling rates (dt_median_s and effective Hz)
    samp_df = pd.DataFrame(sampling_stats)
    fig_sr = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Median Sampling Interval (s)", "Effective Sampling Rate (Hz)"),
    )
    if not samp_df.empty:
        for step_type, grp in samp_df.groupby("step_type", sort=False):
            fig_sr.add_trace(
                go.Bar(x=grp["cell_id"], y=grp["dt_median_s"], name=f"{step_type} dt (s)"),
                row=1,
                col=1,
            )
            fig_sr.add_trace(
                go.Bar(x=grp["cell_id"], y=grp["hz_median"], name=f"{step_type} Hz"),
                row=1,
                col=2,
            )
    fig_sr.update_layout(
        title="Observed DAQ Sampling Intervals & Rates (Not 1 Hz)",
        barmode="group",
        template="plotly_white",
    )
    sr_path = plots_dir / "phase1_sampling_rates.html"
    fig_sr.write_html(str(sr_path))
    created.append(sr_path)

    # 3. Early vs late discharge voltage & surface temperature for each cell
    fig_vt = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Discharge Voltage Trajectory (Early vs Late)", "Discharge Surface Temp (°C)"),
    )
    valid_dis = samples_df[(samples_df["step_type"] == "discharge") & samples_df["is_valid_sample"]]
    for cell_id, grp in valid_dis.groupby("cell_id", sort=False):
        cycles = sorted(grp["cycle"].unique())
        if not cycles:
            continue
        for label, cyc in [("early", cycles[0]), ("late", cycles[-1])]:
            sub = grp[grp["cycle"] == cyc]
            rel_t = sub["time_s"] - sub["time_s"].iloc[0]
            dash = "solid" if label == "early" else "dot"
            fig_vt.add_trace(
                go.Scatter(
                    x=rel_t,
                    y=sub["voltage_v"],
                    mode="lines",
                    line={"dash": dash},
                    name=f"{cell_id} cyc {cyc} ({label})",
                ),
                row=1,
                col=1,
            )
            fig_vt.add_trace(
                go.Scatter(
                    x=rel_t,
                    y=sub["surface_temp_c"],
                    mode="lines",
                    line={"dash": dash},
                    name=f"{cell_id} cyc {cyc} ({label})",
                    showlegend=False,
                ),
                row=1,
                col=2,
            )
    fig_vt.update_xaxes(title_text="Step Elapsed Time (s)", row=1, col=1)
    fig_vt.update_xaxes(title_text="Step Elapsed Time (s)", row=1, col=2)
    fig_vt.update_yaxes(title_text="Voltage (V)", row=1, col=1)
    fig_vt.update_yaxes(title_text="Surface Temp (°C)", row=1, col=2)
    fig_vt.update_layout(
        title="Early vs. Aged Discharge Profiles Across NASA Cells",
        template="plotly_white",
    )
    vt_path = plots_dir / "phase1_voltage_temp_overview.html"
    fig_vt.write_html(str(vt_path))
    created.append(vt_path)

    return created


def _format_markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    if not rows:
        return "_No rows._"
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    body = []
    for r in rows:
        vals = []
        for c in columns:
            v = r.get(c)
            if isinstance(v, float):
                vals.append(f"{v:.4f}".rstrip("0").rstrip(".") if pd.notna(v) else "N/A")
            elif v is None or (isinstance(v, float) and pd.isna(v)):
                vals.append("N/A")
            else:
                vals.append(str(v))
        body.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *body])


def write_data_quality_report(
    report_path: Path,
    quality_report: dict[str, Any],
    baseline_summary: pd.DataFrame,
    cycles_df: pd.DataFrame,
    limits: StaticBMSLimits,
    plot_paths: list[Path],
) -> None:
    """Write Phase 1 data-quality, sampling-rate, and baseline-replay report."""
    report_path.parent.mkdir(parents=True, exist_ok=True)

    # Summarize SoH span per cell
    soh_rows: list[dict[str, Any]] = []
    dis = cycles_df[(cycles_df["step_type"] == "discharge") & cycles_df["soh_pct"].notna()]
    for cell_id, grp in dis.groupby("cell_id", sort=False):
        below_80 = grp[grp["soh_pct"] <= 80.0]
        soh_rows.append(
            {
                "cell_id": cell_id,
                "discharge_cycles": int(len(grp)),
                "initial_cap_ah": round(float(grp["capacity_ah"].iloc[0]), 4),
                "final_cap_ah": round(float(grp["capacity_ah"].iloc[-1]), 4),
                "initial_soh_pct": round(float(grp["soh_pct"].iloc[0]), 2),
                "final_soh_pct": round(float(grp["soh_pct"].iloc[-1]), 2),
                "first_80pct_cycle": int(below_80["cycle"].iloc[0]) if not below_80.empty else "Not reached",
            }
        )

    lines = [
        "# Phase 1 Data Quality & Static Baseline Report",
        "",
        f"- **Total sample rows ingested**: {quality_report['total_samples']:,}",
        f"- **Valid sample rows**: {quality_report['total_valid_samples']:,}",
        f"- **Static BMS baseline limits**: `{limits.voltage_min_v}` to `{limits.voltage_max_v} V`, `{limits.surface_temp_max_c} °C` max surface temperature",
        "",
        "## 1. Per-Cell Validation Summary (Flagged, Never Silently Filled)",
        "",
        _format_markdown_table(
            quality_report["per_cell"],
            [
                "cell_id",
                "n_samples",
                "n_cycles",
                "n_valid_samples",
                "valid_pct",
                "missing_core",
                "missing_ambient",
                "non_monotonic_time",
                "large_time_gap",
                "out_of_range",
                "stuck_voltage",
                "stuck_temp",
            ],
        ),
        "",
        "## 2. Observed Sampling Rates (Real Timestamps, Not 1 Hz)",
        "",
        _format_markdown_table(
            quality_report["sampling_stats"],
            [
                "cell_id",
                "step_type",
                "n_intervals",
                "dt_min_s",
                "dt_median_s",
                "dt_mean_s",
                "dt_p95_s",
                "dt_max_s",
                "hz_median",
                "hz_mean",
            ],
        ),
        "",
        "## 3. Discharge Capacity & SoH Span (Ground-Truth Metadata)",
        "",
        _format_markdown_table(
            soh_rows,
            [
                "cell_id",
                "discharge_cycles",
                "initial_cap_ah",
                "final_cap_ah",
                "initial_soh_pct",
                "final_soh_pct",
                "first_80pct_cycle",
            ],
        ),
        "",
        "## 4. Static-Threshold BMS Baseline Replay",
        "",
        _format_markdown_table(
            baseline_summary.to_dict(orient="records"),
            [
                "cell_id",
                "total_samples",
                "total_trip_samples",
                "under_voltage_samples",
                "over_voltage_samples",
                "over_temp_samples",
                "unavailable_samples",
                "first_trip_cycle",
                "first_trip_time_s",
                "first_over_temp_cycle",
            ],
        ),
        "",
        "## 5. Exploratory Plots",
        "",
        *[f"- `{p.as_posix()}`" for p in plot_paths],
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_phase1(config_path: str | Path = "configs/base.yaml") -> dict[str, Any]:
    """Execute Phase 1 ingestion, validation, static baseline replay, plots, and report."""
    cfg = load_config(config_path)
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    plots_dir = resolve_path(cfg["paths"]["plots_dir"])

    processed_dir.mkdir(parents=True, exist_ok=True)

    nasa_cfg = cfg.get("nasa_pcoe", {})
    loader = NasaPcoeLoader(
        rated_capacity_ah=float(nasa_cfg.get("rated_capacity_ah", 2.0)),
        include_step_types=tuple(nasa_cfg.get("include_step_types", ("charge", "discharge"))),
    )
    dataset = loader.load_all(raw_dir)

    validated_df, quality_report = validate_samples(dataset.samples, cfg)

    limits = StaticBMSLimits.from_config(cfg)
    baseline = StaticBMSBaseline(limits)
    baseline_samples = baseline.evaluate_samples(validated_df)
    baseline_summary = baseline.summarize_cells(validated_df)

    export_df = pd.concat([validated_df, baseline_samples], axis=1)
    samples_parquet = processed_dir / "nasa_pcoe_samples.parquet"
    cycles_parquet = processed_dir / "nasa_pcoe_cycles.parquet"
    baseline_parquet = processed_dir / "nasa_pcoe_baseline_summary.parquet"

    export_df.to_parquet(samples_parquet, index=False)
    dataset.cycle_metadata.to_parquet(cycles_parquet, index=False)
    baseline_summary.to_parquet(baseline_parquet, index=False)

    plot_paths = _generate_exploratory_plots(
        validated_df,
        dataset.cycle_metadata,
        quality_report["sampling_stats"],
        plots_dir,
    )
    report_path = reports_dir / "DATA_QUALITY.md"
    write_data_quality_report(
        report_path=report_path,
        quality_report=quality_report,
        baseline_summary=baseline_summary,
        cycles_df=dataset.cycle_metadata,
        limits=limits,
        plot_paths=plot_paths,
    )

    return {
        "samples_parquet": samples_parquet,
        "cycles_parquet": cycles_parquet,
        "baseline_parquet": baseline_parquet,
        "report_path": report_path,
        "plot_paths": plot_paths,
        "quality_report": quality_report,
        "baseline_summary": baseline_summary,
    }


if __name__ == "__main__":
    res = run_phase1()
    print(f"Phase 1 complete. Report written to {res['report_path']}")
