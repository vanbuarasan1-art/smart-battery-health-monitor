"""Phase 4 tests: strict causality, ambient-missing confidence, unavailability, fault injection, and LOCO eval."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import load_config, resolve_path
from src.eval.fault_injector import SyntheticFaultSpec, inject_thermal_fault
from src.eval.phase4_thermal import run_phase4
from src.features.streaming_features import extract_streaming_features
from src.models.thermal import ThermalConfig, ThermalResidualModel


def _make_synthetic_cell_stream(
    cell_id: str = "T1", n_cycles: int = 3, dt_s: float = 10.0
) -> pd.DataFrame:
    rows = []
    t_cursor = 0.0
    for cyc in range(1, n_cycles + 1):
        # 30-min charge + 30-min discharge
        n_step = int(1800 / dt_s)
        for st, cur in [("charge", 1.5), ("discharge", -2.0)]:
            t = t_cursor + np.arange(n_step, dtype=float) * dt_s
            temp = 24.0 + (4.0 if st == "charge" else 11.0) * (1.0 - np.exp(-np.arange(n_step) * dt_s / 600.0))
            v = np.linspace(3.5, 4.2, n_step) if st == "charge" else np.linspace(4.2, 3.0, n_step)
            rows.append(
                pd.DataFrame(
                    {
                        "cell_id": [cell_id] * n_step,
                        "cycle": [cyc] * n_step,
                        "time_s": t,
                        "voltage_v": v,
                        "current_a": np.full(n_step, cur),
                        "surface_temp_c": temp,
                        "ambient_temp_c": np.full(n_step, 24.0),
                        "step_type": [st] * n_step,
                        "is_valid_sample": [True] * n_step,
                    }
                )
            )
            t_cursor = float(t[-1]) + dt_s
    return pd.concat(rows, ignore_index=True)


def test_strict_causality_future_mutation_leaves_past_identical() -> None:
    fcfg = load_config("configs/features.yaml")
    mcfg = load_config("configs/models.yaml")
    train_df = _make_synthetic_cell_stream("TRAIN", n_cycles=4)
    test_df = _make_synthetic_cell_stream("TEST", n_cycles=3)

    model = ThermalResidualModel(ThermalConfig.from_config(mcfg, fcfg), fcfg).fit(train_df)
    feats_orig = extract_streaming_features(test_df, fcfg)
    score_orig = model.score(test_df, streaming_feats=feats_orig)

    cut_idx = len(test_df) // 2
    mutated = test_df.copy()
    mutated.loc[cut_idx:, "surface_temp_c"] += 45.0
    mutated.loc[cut_idx:, "current_a"] *= -3.0

    feats_mut = extract_streaming_features(mutated, fcfg)
    score_mut = model.score(mutated, streaming_feats=feats_mut)

    pd.testing.assert_frame_equal(feats_orig.iloc[:cut_idx], feats_mut.iloc[:cut_idx])
    pd.testing.assert_frame_equal(score_orig.iloc[:cut_idx], score_mut.iloc[:cut_idx])


def test_missing_ambient_lowers_confidence_and_invalid_reports_unavailable() -> None:
    fcfg = load_config("configs/features.yaml")
    mcfg = load_config("configs/models.yaml")
    train_df = _make_synthetic_cell_stream("TRAIN", n_cycles=3)
    test_df = _make_synthetic_cell_stream("TEST", n_cycles=2)

    test_df.loc[10:20, "ambient_temp_c"] = np.nan
    test_df.loc[30, "surface_temp_c"] = np.nan
    test_df.loc[31, "is_valid_sample"] = False

    model = ThermalResidualModel(ThermalConfig.from_config(mcfg, fcfg), fcfg).fit(train_df)
    scored = model.score(test_df)

    assert (scored.loc[10:20, "ambient_missing"]).all()
    assert (scored.loc[10:20, "thermal_confidence"] < 1.0).all()
    assert (scored.loc[30:31, "thermal_status"] == "unavailable").all()
    assert (scored.loc[30:31, "thermal_severity"] == "unavailable").all()
    assert (scored.loc[30:31, "thermal_confidence"] == 0.0).all()


@pytest.mark.parametrize("fault_type,mag", [("added_heating", 2.0), ("raised_resistance", 0.5), ("reduced_cooling", 0.7)])
def test_synthetic_fault_injector_physics_and_tagging(fault_type: str, mag: float) -> None:
    df = _make_synthetic_cell_stream("TEST", n_cycles=3)
    start_t = float(df.loc[df["cycle"] == 2, "time_s"].iloc[0])
    spec = SyntheticFaultSpec(
        fault_type=fault_type,
        severity="medium",
        magnitude=mag,
        start_time_s=start_t,
        ramp_duration_s=600.0,
    )
    faulted = inject_thermal_fault(df, spec)
    assert bool(faulted["is_synthetic"].all())
    assert (faulted["synthetic_fault_type"] == fault_type).all()

    pre = faulted["time_s"] < start_t
    post = faulted["time_s"] > start_t + 600.0
    assert np.allclose(faulted.loc[pre, "surface_temp_c"], df.loc[pre, "surface_temp_c"])
    assert (faulted.loc[post, "surface_temp_c"] > df.loc[post, "surface_temp_c"]).all()
    assert float((faulted.loc[post, "surface_temp_c"] - df.loc[post, "surface_temp_c"]).max()) > 5.0
    if fault_type == "raised_resistance":
        assert not np.allclose(faulted.loc[post, "voltage_v"], df.loc[post, "voltage_v"])


def test_phase4_end_to_end_nasa_loco() -> None:
    base_cfg = load_config("configs/base.yaml")
    proc_dir = resolve_path(base_cfg["paths"]["processed_dir"])
    if not (proc_dir / "nasa_pcoe_samples.parquet").exists():
        pytest.skip("Processed Phase 1 Parquet files not present")

    out = run_phase4()
    assert Path(out["healthy_scores_parquet"]).exists()
    assert Path(out["fault_results_parquet"]).exists()
    assert Path(out["plot_path"]).exists()
    assert bool(out["fault_results"]["is_synthetic"].all())
    assert out["pooled_false_wc_per_100"] < 1.0
