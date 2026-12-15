"""Phase 1 tests: loader schema, validation flags, sampling rates, baseline BMS, and NASA replay."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.baseline.static_bms import StaticBMSBaseline, StaticBMSLimits
from src.config import load_config, resolve_path
from src.ingest.base import COMMON_SCHEMA_COLUMNS
from src.ingest.nasa_pcoe import NasaPcoeLoader
from src.ingest.pipeline import run_phase1
from src.ingest.validate import compute_sampling_stats, validate_samples


def _make_sample_df(n: int = 30, dt: float = 5.0) -> pd.DataFrame:
    t = np.arange(n, dtype=float) * dt
    return pd.DataFrame(
        {
            "cell_id": ["TEST01"] * n,
            "cycle": [1] * n,
            "time_s": t,
            "voltage_v": np.linspace(3.4, 4.1, n),
            "current_a": np.full(n, 1.5),
            "surface_temp_c": np.linspace(24.0, 29.0, n),
            "ambient_temp_c": np.full(n, 24.0),
            "step_type": ["charge"] * n,
        }
    )


def test_validation_flags_without_silent_fill() -> None:
    cfg = load_config()
    df = _make_sample_df(40, dt=5.0)
    # Inject 1 missing value, 1 out-of-range voltage, 1 non-monotonic timestamp, and stuck temp
    df.loc[2, "voltage_v"] = np.nan
    df.loc[5, "voltage_v"] = 9.0
    df.loc[8, "time_s"] = df.loc[7, "time_s"] - 1.0
    df.loc[12:35, "surface_temp_c"] = 27.0

    flagged, report = validate_samples(df, cfg)

    assert flagged.loc[2, "flag_missing"]
    assert np.isnan(flagged.loc[2, "voltage_v"]), "Missing value must not be filled"
    assert flagged.loc[5, "flag_out_of_range"]
    assert flagged.loc[5, "voltage_v"] == 9.0, "Out-of-range value must be preserved"
    assert flagged.loc[8, "flag_non_monotonic_time"]
    assert flagged.loc[35, "flag_stuck_temp"]
    assert not flagged.loc[0, "flag_stuck_voltage"]
    assert report["per_cell"][0]["missing_core"] == 1


def test_cv_plateau_not_flagged_as_stuck_voltage() -> None:
    cfg = load_config()
    df = _make_sample_df(25, dt=5.0)
    df["voltage_v"] = 4.205
    df["current_a"] = np.linspace(1.4, 0.05, 25)
    df["step_type"] = "charge"

    flagged, _ = validate_samples(df, cfg)
    assert not flagged["flag_stuck_voltage"].any()


def test_sampling_rate_does_not_assume_1hz() -> None:
    df = _make_sample_df(20, dt=9.5)
    stats = compute_sampling_stats(df)
    assert len(stats) == 1
    assert pytest.approx(stats.loc[0, "dt_median_s"], rel=1e-6) == 9.5
    assert pytest.approx(stats.loc[0, "hz_median"], rel=1e-6) == 1.0 / 9.5


def test_static_bms_baseline_trips_and_unavailable() -> None:
    df = _make_sample_df(6, dt=10.0)
    df.loc[1, "voltage_v"] = 2.40  # under-voltage
    df.loc[2, "voltage_v"] = 4.30  # over-voltage
    df.loc[3, "surface_temp_c"] = 61.5  # over-temp
    df.loc[4, "voltage_v"] = np.nan  # unavailable

    bms = StaticBMSBaseline(StaticBMSLimits(voltage_min_v=2.5, voltage_max_v=4.25, surface_temp_max_c=60.0))
    res = bms.evaluate_samples(df)

    assert bool(res.loc[1, "trip_under_voltage"])
    assert bool(res.loc[2, "trip_over_voltage"])
    assert bool(res.loc[3, "trip_over_temp"])
    assert res.loc[4, "baseline_status"] == "unavailable"
    assert res.loc[0, "baseline_status"] == "normal"


def test_nasa_pcoe_end_to_end_phase1() -> None:
    cfg = load_config()
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    if not list(raw_dir.glob("*.mat")):
        pytest.skip("NASA PCoE .mat files not present")

    loader = NasaPcoeLoader()
    ds = loader.load_cell(raw_dir / "B0005.mat")
    assert list(ds.samples.columns) == COMMON_SCHEMA_COLUMNS
    assert "capacity_ah" not in ds.samples.columns
    assert not ds.cycle_metadata.empty

    out = run_phase1()
    assert Path(out["samples_parquet"]).exists()
    assert Path(out["cycles_parquet"]).exists()
    assert Path(out["report_path"]).exists()
    assert len(out["plot_paths"]) == 3
    for p in out["plot_paths"]:
        assert Path(p).exists()
    assert len(out["baseline_summary"]) == 4
