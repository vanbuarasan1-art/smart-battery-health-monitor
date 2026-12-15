"""Phase 6 tests: LOCO orchestration, event metrics, and final report artifacts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import src.eval.phase6_validation as phase6


def _mock_replay(cell_id: str) -> dict:
    if cell_id == "A":
        replay = pd.DataFrame(
            {
                "cell_id": ["A"] * 4,
                "cycle": [3, 4, 4, 4],
                "time_s": [0.0, 60.0, 120.0, 180.0],
                "thermal_status": ["available", "available", "available", "unavailable"],
                "alert_severity": ["normal", "warning", "normal", "unavailable"],
                "trip_under_voltage": [False, False, True, False],
                "trip_over_voltage": [False] * 4,
                "trip_over_temp": [False, False, False, True],
                "any_trip": [False, False, True, True],
            }
        )
        soh = pd.DataFrame(
            {
                "cell_id": ["A", "A"],
                "cycle": [3, 4],
                "soh_status": ["available", "available"],
                "soh_pred_pct": [94.0, 91.0],
                "soh_pct": [95.0, 93.0],
            }
        )
        event_rows = pd.DataFrame(
            [{"cell_id": "A", "cycle": 4, "severity": "warning"}]
        )
        drift = pd.DataFrame([{"cell_id": "A", "cycle": 4}])
    else:
        replay = pd.DataFrame(
            {
                "cell_id": ["B", "B"],
                "cycle": [3, 4],
                "time_s": [0.0, 60.0],
                "thermal_status": ["available", "available"],
                "alert_severity": ["normal", "normal"],
                "trip_under_voltage": [False, False],
                "trip_over_voltage": [False, False],
                "trip_over_temp": [False, False],
                "any_trip": [False, False],
            }
        )
        soh = pd.DataFrame(
            {
                "cell_id": ["B"],
                "cycle": [3],
                "soh_status": ["available"],
                "soh_pred_pct": [94.0],
                "soh_pct": [95.0],
            }
        )
        event_rows = pd.DataFrame(columns=["cell_id", "cycle", "severity"])
        drift = pd.DataFrame([{"cell_id": "B", "cycle": 3}])
    return {
        "replay_df": replay,
        "soh_preds": soh,
        "alert_events": event_rows,
        "drift_scores": drift,
    }


def test_cell_metrics_exclude_unavailable_and_measure_signed_lead() -> None:
    result = _mock_replay("A")
    replay = result["replay_df"]
    soh = result["soh_preds"]
    metadata = pd.DataFrame(
        {
            "cell_id": ["A", "A"],
            "cycle": [3, 4],
            "step_type": ["discharge", "discharge"],
            "soh_pct": [95.0, 93.0],
        }
    )

    metrics, soh_metrics = phase6._cell_metrics(replay, soh, metadata, 25, 88.0)

    assert metrics["healthy_eval_cycles"] == 2
    assert metrics["false_warning_or_critical_cycles"] == 1
    assert metrics["false_warning_or_critical_per_100_healthy_cycles"] == 50.0
    assert metrics["n_unavailable_thermal_samples"] == 1
    assert metrics["n_unavailable_alert_samples"] == 1
    assert metrics["warning_lead_vs_voltage_trip_min"] == 1.0
    assert metrics["warning_lead_vs_temperature_trip_min"] == 2.0
    assert soh_metrics["n_soh_eval_cycles"] == 2
    assert soh_metrics["soh_mae_pct_points"] == 1.5


def test_run_phase6_replays_each_cell_and_writes_final_artifacts(
    tmp_path: Path, monkeypatch
) -> None:
    processed = tmp_path / "processed"
    reports = tmp_path / "docs"
    processed.mkdir()
    pd.DataFrame({"cell_id": ["A", "B"]}).to_parquet(
        processed / "nasa_pcoe_samples.parquet", index=False
    )
    pd.DataFrame(
        {
            "cell_id": ["A", "A", "B", "B"],
            "cycle": [3, 4, 3, 4],
            "step_type": ["discharge"] * 4,
            "soh_pct": [95.0, 93.0, 95.0, 93.0],
        }
    ).to_parquet(processed / "nasa_pcoe_cycles.parquet", index=False)

    def fake_load_config(path):
        if str(path).endswith("base.yaml"):
            return {
                "paths": {
                    "processed_dir": str(processed),
                    "reports_dir": str(reports),
                },
                "baseline_bms": {
                    "voltage_min_v": 2.5,
                    "voltage_max_v": 4.25,
                    "surface_temp_max_c": 60.0,
                },
            }
        if str(path).endswith("models.yaml"):
            return {"thermal": {"healthy_max_cycle": 25, "healthy_min_soh_pct": 88.0}}
        return {}

    calls = []

    def fake_replay(cell_id, **kwargs):
        calls.append(cell_id)
        return _mock_replay(cell_id)

    monkeypatch.setattr(phase6, "load_config", fake_load_config)
    monkeypatch.setattr(phase6, "replay_cell", fake_replay)

    result = phase6.run_phase6()

    assert calls == ["A", "B"]
    assert len(result["replay_paths"]) == 2
    assert all(path.exists() for path in result["replay_paths"])
    assert Path(result["cell_metrics_parquet"]).exists()
    assert Path(result["soh_metrics_parquet"]).exists()
    assert Path(result["alert_events_parquet"]).exists()
    assert Path(result["soh_predictions_parquet"]).exists()
    assert Path(result["drift_scores_parquet"]).exists()
    report = Path(result["report_path"]).read_text(encoding="utf-8")
    assert "thermal runaway" in report
    assert "Synthetic" in report
    assert "50" in report
    assert (reports / "RESULTS.md").exists()
