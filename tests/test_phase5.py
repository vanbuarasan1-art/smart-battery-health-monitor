"""Phase 5 tests: alert persistence/hysteresis, unavailability, cell replay CLI, and dashboard smoke test."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.alerts.engine import AlertConfig, AlertEngine
from src.config import load_config, resolve_path
from src.eval.replay import replay_cell


def _make_thermal_stream(n: int = 20, dt_s: float = 30.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cell_id": ["C1"] * n,
            "cycle": [5] * n,
            "time_s": np.arange(n, dtype=float) * dt_s,
            "step_type": ["discharge"] * n,
            "thermal_status": ["available"] * n,
            "ambient_missing": [False] * n,
            "thermal_confidence": [1.0] * n,
            "thermal_residual_smooth_c": [0.5] * n,
            "thermal_ror_c_per_min": [0.05] * n,
            "thermal_severity": ["normal"] * n,
        }
    )


def test_alert_persistence_and_hysteresis_prevent_chatter() -> None:
    engine = AlertEngine(AlertConfig.from_config(load_config("configs/alerts.yaml")))
    th = _make_thermal_stream(20, dt_s=30.0)

    # Single-sample warning spike at idx 2 must NOT escalate (escalate_min_samples=2)
    th.loc[2, "thermal_severity"] = "warning"
    th.loc[2, "thermal_residual_smooth_c"] = 6.2

    # Sustained warning at idx 4..6 -> escalates at idx 5
    th.loc[4:6, "thermal_severity"] = "warning"
    th.loc[4:6, "thermal_residual_smooth_c"] = 6.2

    # At idx 7..9: thermal_severity drops to normal, but residual stays inside hysteresis band (4.9 >= 5.4 - 0.8 = 4.6)
    th.loc[7:9, "thermal_residual_smooth_c"] = 4.9
    # At idx 10..15: clears hysteresis (2.0 < 4.6) for 150s (>= 120s cooldown, >= 5 samples) -> de-escalates at idx 14
    th.loc[10:, "thermal_residual_smooth_c"] = 2.0

    alerts, events = engine.evaluate(th)
    assert alerts.loc[2, "alert_severity"] == "normal"
    assert alerts.loc[5, "alert_severity"] == "warning"
    assert alerts.loc[8, "alert_severity"] == "warning"  # hysteresis hold
    assert alerts.loc[11, "alert_severity"] == "warning"  # cooldown hold (< 120s)
    assert alerts.loc[15, "alert_severity"] == "normal"  # de-escalated cleanly
    assert "thermal_warning" in alerts.loc[5, "alert_reason"]
    assert not events.empty


def test_dual_watch_synergy_and_unavailable_propagation() -> None:
    engine = AlertEngine(AlertConfig.from_config(load_config("configs/alerts.yaml")))
    th = _make_thermal_stream(6, dt_s=30.0)
    th.loc[:, "thermal_severity"] = "watch"
    th.loc[:, "thermal_residual_smooth_c"] = 4.2
    th.loc[4, "thermal_status"] = "unavailable"
    th.loc[5, "ambient_missing"] = True
    th.loc[5, "thermal_confidence"] = 0.5

    drift_df = pd.DataFrame(
        {
            "cell_id": ["C1"],
            "cycle": [5],
            "drift_status": ["available"],
            "self_drift_flag": [True],
            "peer_drift_flag": [False],
        }
    )
    soh_df = pd.DataFrame(
        {
            "cell_id": ["C1"],
            "cycle": [5],
            "soh_status": ["available"],
            "soh_pred_pct": [88.0],
            "soh_uncertainty_width_pct": [6.0],
        }
    )

    alerts, _ = engine.evaluate(th, soh_df=soh_df, drift_df=drift_df)
    # Dual watch (thermal=watch + drift=watch) escalates to warning by idx 1
    assert alerts.loc[1, "alert_severity"] == "warning"
    assert "self_drift" in alerts.loc[1, "alert_reason"]
    assert alerts.loc[5, "alert_confidence"] < alerts.loc[1, "alert_confidence"]

    # When all modalities unavailable (no cycle state + unavailable thermal) -> unavailable
    th_bad = _make_thermal_stream(3, dt_s=30.0)
    th_bad["thermal_status"] = "unavailable"
    alerts_bad, _ = engine.evaluate(th_bad)
    assert (alerts_bad["alert_severity"] == "unavailable").all()
    assert (alerts_bad["alert_confidence"] == 0.0).all()


def test_replay_real_and_synthetic_b0005() -> None:
    proc_dir = resolve_path(load_config("configs/base.yaml")["paths"]["processed_dir"])
    if not (proc_dir / "nasa_pcoe_samples.parquet").exists():
        pytest.skip("Processed Phase 1 Parquet files not present")

    real_res = replay_cell("B0005", save_outputs=True)
    rsum = real_res["summary"]
    assert rsum["is_synthetic"] is False
    assert rsum["n_samples"] == 591458
    assert rsum["advisory_first_warning"] is not None
    assert rsum["lead_before_80pct_soh_cycles"] is not None and rsum["lead_before_80pct_soh_cycles"] > 0

    synth_res = replay_cell("B0005", fault_type="added_heating", fault_severity="medium", fault_cycle=11, save_outputs=True)
    ssum = synth_res["summary"]
    assert ssum["is_synthetic"] is True
    assert bool(synth_res["replay_df"]["is_synthetic"].all())
    assert ssum["lead_over_static_overtemp_min"] is not None and ssum["lead_over_static_overtemp_min"] >= 5.0


def test_dashboard_module_imports_and_downsample() -> None:
    import app.dashboard as dash

    df = pd.DataFrame(
        {
            "x": range(200),
            "alert_severity": ["normal"] * 199 + ["warning"],
            "any_trip": [False] * 200,
        }
    )
    sampled = dash._downsample_for_plot(df, max_points=50)
    assert "warning" in set(sampled["alert_severity"])
