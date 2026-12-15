"""Phase 3 tests: batch-offset immunity, normal variation false alarms, unavailability, and NASA LOCO drift."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import load_config, resolve_path
from src.eval.phase3_drift import run_phase3
from src.models.drift import DriftConfig, DriftDetector


def _make_feature_cell(
    cell_id: str,
    n_cycles: int = 80,
    base_scale: float = 1.0,
    ambient_c: float = 24.0,
    drift_start: int | None = None,
    drift_rate_per_cycle: float = 0.006,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cycles = np.arange(1, n_cycles + 1, dtype=int)
    deg = np.zeros(n_cycles, dtype=float)
    if drift_start is not None:
        mask = cycles >= drift_start
        deg[mask] = (cycles[mask] - drift_start + 1) * drift_rate_per_cycle

    # Normal operating noise + temporary positive recovery bump at cycles 25-27
    noise = rng.normal(0.0, 0.01, size=n_cycles)
    recovery = np.where((cycles >= 25) & (cycles <= 27), 0.04, 0.0)
    factor = np.clip(1.0 - deg + noise + recovery, 0.4, 1.2)

    return pd.DataFrame(
        {
            "cell_id": [cell_id] * n_cycles,
            "cycle": cycles,
            "soh_feature_status": ["available"] * n_cycles,
            "ambient_temp_c": np.full(n_cycles, ambient_c),
            "ic_peak_height": 5.2 * base_scale * factor,
            "ic_area_partial": 1.0 * base_scale * factor,
            "partial_v_window_duration_s": 2350.0 * base_scale * factor,
            "cc_duration_s": 3100.0 * base_scale * factor,
            "cc_cv_ratio": 0.37 * factor,
            # Operating-variation distractor (must not trigger drift)
            "charge_temp_rise_c": 5.0 + rng.uniform(-2.0, 4.0, size=n_cycles),
        }
    )


def test_batch_offset_and_normal_variations_no_false_drift() -> None:
    cfg = DriftConfig.from_config(load_config("configs/models.yaml"))
    train_df = pd.concat(
        [
            _make_feature_cell("P1", n_cycles=120, base_scale=1.00, seed=1),
            _make_feature_cell("P2", n_cycles=120, base_scale=1.15, seed=2),
        ],
        ignore_index=True,
    )
    # Held-out healthy cell from a different batch (base_scale=1.35) with normal fluctuations
    test_healthy = _make_feature_cell("BATCH_B_HEALTHY", n_cycles=120, base_scale=1.35, seed=9)

    det = DriftDetector(cfg).fit(train_df)
    scored = det.score(test_healthy)

    post_base = scored[scored["drift_status"] == "available"]
    false_alerts = int(post_base["combined_drift_flag"].sum())
    assert len(post_base) >= 100
    assert false_alerts == 0, f"Expected 0 false drift flags on stationary cell, got {false_alerts}"


def test_ambient_mismatch_disables_peer_comparison_safely() -> None:
    cfg = DriftConfig.from_config(load_config("configs/models.yaml"))
    train_df = pd.concat(
        [
            _make_feature_cell("P1", n_cycles=60, ambient_c=24.0, seed=1),
            _make_feature_cell("P2", n_cycles=60, ambient_c=24.0, seed=2),
        ],
        ignore_index=True,
    )
    hot_cell = _make_feature_cell("HOT_45C", n_cycles=60, ambient_c=45.0, drift_start=25, seed=3)

    det = DriftDetector(cfg).fit(train_df)
    scored = det.score(hot_cell)
    assert scored["peer_z"].isna().all()
    assert not scored["peer_drift_flag"].any()
    assert scored["self_drift_flag"].any()


def test_unavailable_baseline_and_bad_cycles_propagate_unavailable() -> None:
    cfg = DriftConfig.from_config(load_config("configs/models.yaml"))
    train_df = _make_feature_cell("P1", n_cycles=40, seed=1)
    det = DriftDetector(cfg).fit(train_df)

    short_cell = _make_feature_cell("SHORT", n_cycles=8, seed=2)
    res_short = det.score(short_cell)
    assert (res_short["drift_status"] == "unavailable").all()
    assert not res_short["combined_drift_flag"].any()

    corrupt_cell = _make_feature_cell("CORRUPT", n_cycles=30, seed=3)
    corrupt_cell.loc[corrupt_cell["cycle"] == 20, "soh_feature_status"] = "unavailable"
    res_corrupt = det.score(corrupt_cell)
    assert res_corrupt.loc[res_corrupt["cycle"] == 20, "drift_status"].iloc[0] == "unavailable"


def test_phase3_end_to_end_nasa_loco() -> None:
    base_cfg = load_config("configs/base.yaml")
    proc_dir = resolve_path(base_cfg["paths"]["processed_dir"])
    if not (proc_dir / "phase2_cycle_features.parquet").exists():
        pytest.skip("Processed Phase 2 features Parquet not present")

    out = run_phase3()
    assert Path(out["scores_parquet"]).exists()
    assert Path(out["plot_path"]).exists()
    assert out["flagged_before_80pct_rate"] >= 80.0
    assert (out["summary"]["low_fade_drift_flags"] == 0).all()
