"""Phase 2 tests: anti-leakage, unavailability, LOCO splits, Ridge/LightGBM, and end-to-end eval."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import load_config, resolve_path
from src.eval.phase2_soh import run_phase2
from src.eval.splits import leave_one_cell_out_splits, validate_no_cell_overlap
from src.features.cycle_features import FEATURE_COLUMNS, extract_cycle_features
from src.models.soh import LightGBMSoHEstimator, RidgeSoHEstimator


def _make_synthetic_charge_cycle(
    cell_id: str,
    cycle: int,
    cc_dur_s: float = 1800.0,
    cv_dur_s: float = 1200.0,
    dt_s: float = 10.0,
) -> pd.DataFrame:
    n_cc = int(cc_dur_s / dt_s)
    n_cv = int(cv_dur_s / dt_s)
    t_cc = np.arange(n_cc, dtype=float) * dt_s
    t_cv = cc_dur_s + np.arange(n_cv, dtype=float) * dt_s
    t = np.concatenate([t_cc, t_cv])

    v_cc = np.linspace(3.5, 4.19, n_cc)
    v_cv = np.full(n_cv, 4.20)
    v = np.concatenate([v_cc, v_cv])

    i_cc = np.full(n_cc, 1.5)
    # Include initial step jump so IR proxy triggers cleanly
    i_cc[0] = 0.0
    i_cv = np.linspace(1.4, 0.06, n_cv)
    i = np.concatenate([i_cc, i_cv])

    temp = 24.0 + 3.0 * np.sin(np.linspace(0, np.pi, len(t)))
    return pd.DataFrame(
        {
            "cell_id": [cell_id] * len(t),
            "cycle": [cycle] * len(t),
            "time_s": t + cycle * 10000.0,
            "voltage_v": v,
            "current_a": i,
            "surface_temp_c": temp,
            "ambient_temp_c": np.full(len(t), 24.0),
            "step_type": ["charge"] * len(t),
            "is_valid_sample": [True] * len(t),
            "flag_large_time_gap": [False] * len(t),
        }
    )


def test_anti_leakage_discharge_removal_leaves_features_identical() -> None:
    fcfg = load_config("configs/features.yaml")
    chg = _make_synthetic_charge_cycle("C1", 1)
    dis = chg.copy()
    dis["step_type"] = "discharge"
    dis["voltage_v"] = np.linspace(4.2, 2.5, len(dis))
    dis["current_a"] = -2.0
    dis["time_s"] = dis["time_s"] + 5000.0

    with_dis = pd.concat([chg, dis], ignore_index=True)
    feats_with = extract_cycle_features(with_dis, fcfg)
    feats_only_chg = extract_cycle_features(chg, fcfg)

    pd.testing.assert_frame_equal(feats_with, feats_only_chg)


def test_unavailable_cycle_never_predicts_healthy() -> None:
    fcfg = load_config("configs/features.yaml")
    rows = []
    targets = []
    for cid_idx, cid in enumerate(["A", "B"]):
        for cyc in range(1, 16):
            cc = 2000.0 - cyc * 40.0 - cid_idx * 50.0
            cv = 1000.0 + cyc * 25.0
            rows.append(_make_synthetic_charge_cycle(cid, cyc, cc_dur_s=cc, cv_dur_s=cv))
            targets.append({"cell_id": cid, "cycle": cyc, "soh_pct": 95.0 - cyc * 1.2})

    df_samples = pd.concat(rows, ignore_index=True)
    feats = extract_cycle_features(df_samples, fcfg)
    train_df = feats[feats["cell_id"] == "A"].merge(pd.DataFrame(targets), on=["cell_id", "cycle"])

    # Corrupt cycle 5 of test cell B to be discharge-only (missing charge)
    test_feats = feats[feats["cell_id"] == "B"].copy()
    test_feats.loc[test_feats["cycle"] == 5, "soh_feature_status"] = "unavailable"
    test_feats.loc[test_feats["cycle"] == 5, FEATURE_COLUMNS] = np.nan

    for model in (RidgeSoHEstimator(), LightGBMSoHEstimator(lgb_params={"n_estimators": 20, "min_child_samples": 3})):
        model.fit(train_df)
        pred = model.predict(test_feats)
        row5 = pred[pred["cycle"] == 5].iloc[0]
        assert row5["soh_status"] == "unavailable"
        assert np.isnan(row5["soh_pred_pct"])
        avail = pred[pred["soh_status"] == "available"]
        assert (avail["soh_low_pct"] <= avail["soh_pred_pct"]).all()
        assert (avail["soh_pred_pct"] <= avail["soh_high_pct"]).all()


def test_loco_splits_have_zero_cell_overlap() -> None:
    df = pd.DataFrame({"cell_id": ["C1", "C1", "C2", "C2", "C3", "C3"], "x": range(6)})
    seen_held_out = []
    for tr_idx, te_idx, held in leave_one_cell_out_splits(df):
        validate_no_cell_overlap(df.iloc[tr_idx], df.iloc[te_idx])
        seen_held_out.append(held)
    assert seen_held_out == ["C1", "C2", "C3"]


def test_phase2_end_to_end_if_processed_data_exists() -> None:
    base_cfg = load_config("configs/base.yaml")
    proc_dir = resolve_path(base_cfg["paths"]["processed_dir"])
    if not (proc_dir / "nasa_pcoe_samples.parquet").exists():
        pytest.skip("Processed Phase 1 Parquet files not present")

    out = run_phase2()
    assert Path(out["predictions_parquet"]).exists()
    assert Path(out["results_path"]).exists()
    assert len(out["plot_paths"]) == 2
    assert not out["metrics"].empty
