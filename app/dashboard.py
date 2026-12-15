"""Streamlit dashboard for the advisory battery early-warning pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config, resolve_path
from src.eval.replay import replay_cell


@st.cache_data(show_spinner="Running LOCO cell replay...")
def load_or_run_replay(
    cell_id: str,
    fault_type: str | None,
    severity: str,
    fault_cycle: int,
) -> dict:
    """Load cached replay Parquet if available for real mode, else run LOCO replay."""
    base_cfg = load_config("configs/base.yaml")
    proc_dir = resolve_path(base_cfg["paths"]["processed_dir"])
    tag = f"{cell_id}_synthetic_{fault_type}_{severity}" if fault_type else cell_id

    r_path = proc_dir / f"replay_{tag}.parquet"
    e_path = proc_dir / f"replay_{tag}_events.parquet"
    s_path = proc_dir / f"replay_{tag}_soh.parquet"
    d_path = proc_dir / f"replay_{tag}_drift.parquet"

    if r_path.exists() and e_path.exists() and s_path.exists() and d_path.exists() and not fault_type:
        replay_df = pd.read_parquet(r_path)
        events_df = pd.read_parquet(e_path)
        soh_df = pd.read_parquet(s_path)
        drift_df = pd.read_parquet(d_path)
        return {
            "replay_df": replay_df,
            "alert_events": events_df,
            "soh_preds": soh_df,
            "drift_scores": drift_df,
            "is_synthetic": False,
        }

    res = replay_cell(
        cell_id=cell_id,
        fault_type=fault_type,
        fault_severity=severity,
        fault_cycle=fault_cycle,
        save_outputs=True,
    )
    return {
        "replay_df": res["replay_df"],
        "alert_events": res["alert_events"],
        "soh_preds": res["soh_preds"],
        "drift_scores": res["drift_scores"],
        "is_synthetic": fault_type is not None,
    }


def _downsample_for_plot(df: pd.DataFrame, max_points: int = 8000) -> pd.DataFrame:
    """Stride-downsample large time series while preserving all non-normal alert samples."""
    if len(df) <= max_points:
        return df
    step = max(1, len(df) // max_points)
    stride_mask = pd.Series(False, index=df.index)
    stride_mask.iloc[::step] = True
    alert_mask = df["alert_severity"].isin(["watch", "warning", "critical", "unavailable"]) | df["any_trip"]
    return df[stride_mask | alert_mask]


def main() -> None:
    st.set_page_config(page_title="Battery Early-Warning Advisory Monitor", layout="wide")
    st.title("Battery Early-Warning Advisory Monitor")
    st.caption("Advisory layer only — never modifies or overrides static hardware BMS protection.")

    with st.sidebar:
        st.header("Replay Controls")
        cell_id = st.selectbox("Cell ID (LOCO Held-Out)", ["B0005", "B0006", "B0007", "B0018"])
        mode = st.radio(
            "Data Source Mode",
            ["Real Dataset Observation", "Controlled Synthetic Fault Test"],
        )
        fault_type = None
        severity = "medium"
        fault_cycle = 11
        if mode == "Controlled Synthetic Fault Test":
            fault_type = st.selectbox(
                "Synthetic Fault Type",
                ["added_heating", "raised_resistance", "reduced_cooling"],
            )
            severity = st.selectbox("Fault Severity", ["small", "medium", "large"], index=1)
            fault_cycle = st.number_input("Fault Start Cycle", min_value=3, max_value=24, value=11)

    data = load_or_run_replay(cell_id, fault_type, severity, int(fault_cycle))
    replay_df: pd.DataFrame = data["replay_df"]
    events_df: pd.DataFrame = data["alert_events"]
    soh_df: pd.DataFrame = data["soh_preds"]
    drift_df: pd.DataFrame = data["drift_scores"]
    is_synth: bool = bool(data["is_synthetic"])

    if is_synth:
        st.warning(
            f"**SYNTHETIC FAULT TEST ACTIVE (`is_synthetic=True`)**: `{fault_type}` (`{severity}`) injected at cycle `{fault_cycle}` on `{cell_id}` cycles `{fault_cycle - 1}–{fault_cycle + 4}`. Synthetic results test sensitivity and are **not** evidence of real thermal runaway prediction."
        )
    else:
        st.info(
            f"**REAL DATASET OBSERVATIONS (`is_synthetic=False`)**: Unmodified NASA PCoE telemetry for `{cell_id}`, scored by LOCO models trained strictly on the other 3 cells."
        )

    # Top KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    avail_soh = soh_df[soh_df["soh_status"] == "available"]
    latest_soh = f"{avail_soh['soh_pred_pct'].iloc[-1]:.1f}%" if not avail_soh.empty else "Unavailable"
    unavail_cyc = int((soh_df["soh_status"] == "unavailable").sum())

    drift_hits = drift_df[drift_df["combined_drift_flag"]]
    first_drift_cyc = int(drift_hits["cycle"].iloc[0]) if not drift_hits.empty else None
    peak_res = replay_df["thermal_residual_smooth_c"].max()

    adv_warn = replay_df[replay_df["alert_severity"].isin(["warning", "critical"])]
    bms_ot = replay_df[replay_df["trip_over_temp"]]
    first_adv_warn_cyc = int(adv_warn["cycle"].iloc[0]) if not adv_warn.empty else None
    first_bms_ot_cyc = int(bms_ot["cycle"].iloc[0]) if not bms_ot.empty else None

    c1.metric("Latest Predicted SoH", latest_soh, f"{unavail_cyc} unavail cycles")
    c2.metric("First Drift Cycle", str(first_drift_cyc) if first_drift_cyc else "None")
    c3.metric("Peak Thermal Residual", f"{peak_res:.2f} °C" if pd.notna(peak_res) else "N/A")
    c4.metric("First Advisory Warning", f"Cycle {first_adv_warn_cyc}" if first_adv_warn_cyc else "None")
    c5.metric("Static 60 °C BMS Trip", f"Cycle {first_bms_ot_cyc}" if first_bms_ot_cyc else "None")

    tab_soh, tab_drift, tab_thermal, tab_alerts = st.tabs(
        ["SoH & Uncertainty", "Drift Detection", "Thermal Residuals", "Alert History & Baseline"]
    )

    with tab_soh:
        fig_soh = go.Figure()
        gt = soh_df[soh_df["soh_pct"].notna()].sort_values("cycle")
        fig_soh.add_trace(
            go.Scatter(x=gt["cycle"], y=gt["soh_pct"], mode="lines", name="Measured SoH (%)", line={"color": "black"})
        )
        av = avail_soh.sort_values("cycle")
        if not av.empty:
            fig_soh.add_trace(
                go.Scatter(x=av["cycle"], y=av["soh_pred_pct"], mode="lines", name="Ridge LOCO Pred (%)", line={"color": "#1f77b4"})
            )
            fig_soh.add_trace(
                go.Scatter(
                    x=pd.concat([av["cycle"], av["cycle"].iloc[::-1]]),
                    y=pd.concat([av["soh_high_pct"], av["soh_low_pct"].iloc[::-1]]),
                    fill="toself",
                    fillcolor="rgba(31,119,180,0.15)",
                    line={"color": "rgba(255,255,255,0)"},
                    name="90% Conformal Interval",
                )
            )
        unav = soh_df[soh_df["soh_status"] == "unavailable"]
        if not unav.empty:
            fig_soh.add_trace(
                go.Scatter(
                    x=unav["cycle"],
                    y=[80.0] * len(unav),
                    mode="markers",
                    marker={"symbol": "x", "size": 10, "color": "orange"},
                    name="Unavailable Cycle",
                )
            )
        fig_soh.add_hline(y=80.0, line_dash="dash", line_color="red", annotation_text="80% SoH")
        fig_soh.update_layout(xaxis_title="Cycle", yaxis_title="SoH (%)", template="plotly_white")
        st.plotly_chart(fig_soh, use_container_width=True)

    with tab_drift:
        fig_dr = make_subplots(specs=[[{"secondary_y": True}]])
        ds = drift_df.sort_values("cycle")
        fig_dr.add_trace(go.Scatter(x=ds["cycle"], y=ds["self_cusum"], name="Self CUSUM", line={"color": "#d62728"}), secondary_y=False)
        fig_dr.add_trace(go.Scatter(x=ds["cycle"], y=ds["peer_z"], name="Peer z-score", line={"color": "#1f77b4", "dash": "dot"}), secondary_y=True)
        if first_drift_cyc:
            fig_dr.add_vline(x=first_drift_cyc, line_color="green", line_dash="solid", annotation_text=f"Drift @ {first_drift_cyc}")
        fig_dr.update_layout(xaxis_title="Cycle", template="plotly_white")
        fig_dr.update_yaxes(title_text="Self CUSUM", secondary_y=False)
        fig_dr.update_yaxes(title_text="Peer z-score", secondary_y=True)
        st.plotly_chart(fig_dr, use_container_width=True)

    with tab_thermal:
        cyc_min, cyc_max = int(replay_df["cycle"].min()), int(replay_df["cycle"].max())
        if cyc_max > cyc_min:
            sel_range = st.slider("Cycle Window", cyc_min, cyc_max, (cyc_min, min(cyc_max, cyc_min + 25)))
            th_view = replay_df[replay_df["cycle"].between(sel_range[0], sel_range[1])]
        else:
            th_view = replay_df
        th_plot = _downsample_for_plot(th_view)
        t_hours = (th_plot["time_s"] - th_plot["time_s"].iloc[0]) / 3600.0 if not th_plot.empty else []

        fig_th = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=("Measured vs. Expected Surface Temp (°C)", "Smoothed Residual (°C) & RoR (°C/min)"))
        fig_th.add_trace(go.Scatter(x=t_hours, y=th_plot["surface_temp_c"], name="Measured Temp (°C)"), row=1, col=1)
        fig_th.add_trace(go.Scatter(x=t_hours, y=th_plot["expected_temp_c"], name="Expected Temp (°C)", line={"dash": "dot"}), row=1, col=1)
        fig_th.add_hline(y=60.0, line_dash="dash", line_color="red", annotation_text="Static 60 °C Cutoff", row=1, col=1)
        fig_th.add_trace(go.Scatter(x=t_hours, y=th_plot["thermal_residual_smooth_c"], name="Residual Smooth (°C)"), row=2, col=1)
        fig_th.add_trace(go.Scatter(x=t_hours, y=th_plot["thermal_ror_c_per_min"], name="RoR (°C/min)"), row=2, col=1)
        fig_th.update_xaxes(title_text="Elapsed Window Time (hours)", row=2, col=1)
        fig_th.update_layout(template="plotly_white", height=600)
        st.plotly_chart(fig_th, use_container_width=True)

    with tab_alerts:
        st.subheader("Advisory vs. Static BMS Comparison")
        comp_rows = [
            {
                "System": "Advisory Pipeline",
                "First Watch": f"Cycle {int(replay_df[replay_df['alert_severity'].isin(['watch','warning','critical'])]['cycle'].iloc[0])}"
                if replay_df["alert_severity"].isin(["watch", "warning", "critical"]).any()
                else "None",
                "First Warning+": f"Cycle {first_adv_warn_cyc} @ {adv_warn['time_s'].iloc[0]:.1f}s"
                if not adv_warn.empty
                else "None",
                "Reason / Signal": str(adv_warn["alert_reason"].iloc[0]) if not adv_warn.empty else "—",
            },
            {
                "System": "Static BMS Baseline (2.5–4.25 V, 60 °C)",
                "First Watch": "N/A (no pre-trip stage)",
                "First Warning+": f"Over-Temp Cycle {first_bms_ot_cyc} @ {bms_ot['time_s'].iloc[0]:.1f}s"
                if not bms_ot.empty
                else (
                    f"Voltage Trip Cycle {int(replay_df[replay_df['any_trip']]['cycle'].iloc[0])}"
                    if replay_df["any_trip"].any()
                    else "None"
                ),
                "Reason / Signal": "Static limit cutoff",
            },
        ]
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True)

        st.subheader("Alert Transition History")
        if events_df.empty:
            st.write("No alert transitions recorded.")
        else:
            sevs = st.multiselect(
                "Filter Severity",
                sorted(events_df["severity"].unique()),
                default=sorted(events_df["severity"].unique()),
            )
            st.dataframe(events_df[events_df["severity"].isin(sevs)], use_container_width=True)


if __name__ == "__main__":
    main()
