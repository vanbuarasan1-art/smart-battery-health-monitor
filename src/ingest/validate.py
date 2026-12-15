"""Telemetry validation and real sampling-rate reporting (flag-only, never silent fill)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _contiguous_run_lengths(mask_equal_prev: pd.Series) -> pd.Series:
    """Return the length of each run of identical values (1 for first element of a run)."""
    # New group starts wherever value differs from previous
    group_id = (~mask_equal_prev).cumsum()
    return group_id.groupby(group_id).transform("size")


def _flag_stuck_series(
    values: pd.Series,
    segment_keys: pd.DataFrame,
    min_run: int,
    exclude_mask: pd.Series | None = None,
) -> pd.Series:
    """Flag runs of >= `min_run` identical finite values within the same step segment."""
    if min_run <= 1 or values.empty:
        return pd.Series(False, index=values.index)

    same_seg = pd.Series(True, index=values.index)
    for col in segment_keys.columns:
        same_seg &= segment_keys[col] == segment_keys[col].shift(1)

    finite = np.isfinite(values)
    equal_prev = same_seg & finite & finite.shift(1, fill_value=False) & (values == values.shift(1))
    if exclude_mask is not None:
        equal_prev &= ~exclude_mask & ~exclude_mask.shift(1, fill_value=False)

    run_len = _contiguous_run_lengths(equal_prev)
    flagged = finite & (run_len >= min_run)
    if exclude_mask is not None:
        flagged &= ~exclude_mask
    return flagged


def compute_sampling_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute real intra-step sampling intervals and rates per cell and step_type.

    Never assumes 1 Hz; ignores cross-step gaps and non-positive intervals when
    estimating the active DAQ sampling interval.
    """
    if df.empty:
        return pd.DataFrame()

    work = df[["cell_id", "cycle", "step_type", "time_s"]].copy()
    same_step = (
        (work["cell_id"] == work["cell_id"].shift(1))
        & (work["cycle"] == work["cycle"].shift(1))
        & (work["step_type"] == work["step_type"].shift(1))
    )
    work["dt_s"] = work["time_s"] - work["time_s"].shift(1)
    intra = work[same_step & np.isfinite(work["dt_s"]) & (work["dt_s"] > 0)].copy()

    rows: list[dict[str, Any]] = []
    for (cell_id, step_type), grp in intra.groupby(["cell_id", "step_type"], sort=False):
        dt = grp["dt_s"].to_numpy(dtype=float)
        dt_med = float(np.median(dt))
        dt_mean = float(np.mean(dt))
        rows.append(
            {
                "cell_id": cell_id,
                "step_type": step_type,
                "n_intervals": int(len(dt)),
                "dt_min_s": float(np.min(dt)),
                "dt_median_s": dt_med,
                "dt_mean_s": dt_mean,
                "dt_p95_s": float(np.percentile(dt, 95)),
                "dt_max_s": float(np.max(dt)),
                "hz_median": (1.0 / dt_med) if dt_med > 0 else np.nan,
                "hz_mean": (1.0 / dt_mean) if dt_mean > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def validate_samples(
    df: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Flag missing, stuck, out-of-range, and non-monotonic timestamps without modifying raw values."""
    val_cfg = cfg.get("validation", {})
    out = df.copy()

    core_cols = ["time_s", "voltage_v", "current_a", "surface_temp_c"]
    missing_core = pd.Series(False, index=out.index)
    for col in core_cols:
        missing_core |= ~np.isfinite(out[col])
    out["flag_missing"] = missing_core
    out["flag_missing_ambient"] = ~np.isfinite(out["ambient_temp_c"])

    # Timestamp checks per cell in recorded order
    same_cell = out["cell_id"] == out["cell_id"].shift(1)
    dt_cell = out["time_s"] - out["time_s"].shift(1)
    out["flag_non_monotonic_time"] = (
        same_cell & np.isfinite(out["time_s"]) & np.isfinite(out["time_s"].shift(1)) & (dt_cell <= 0)
    )

    same_step = (
        same_cell
        & (out["cycle"] == out["cycle"].shift(1))
        & (out["step_type"] == out["step_type"].shift(1))
    )
    max_gap_s = float(val_cfg.get("max_dt_gap_s", 60.0))
    out["flag_large_time_gap"] = (
        same_step & np.isfinite(dt_cell) & (dt_cell > max_gap_s)
    )

    # Physical sensor range checks (broader than BMS protection thresholds)
    v_lo, v_hi = val_cfg.get("voltage_range_v", [1.5, 4.5])
    i_lo, i_hi = val_cfg.get("current_range_a", [-10.0, 10.0])
    ts_lo, ts_hi = val_cfg.get("surface_temp_range_c", [-20.0, 100.0])
    ta_lo, ta_hi = val_cfg.get("ambient_temp_range_c", [-20.0, 80.0])

    v_oor = np.isfinite(out["voltage_v"]) & ((out["voltage_v"] < v_lo) | (out["voltage_v"] > v_hi))
    i_oor = np.isfinite(out["current_a"]) & ((out["current_a"] < i_lo) | (out["current_a"] > i_hi))
    ts_oor = np.isfinite(out["surface_temp_c"]) & (
        (out["surface_temp_c"] < ts_lo) | (out["surface_temp_c"] > ts_hi)
    )
    ta_oor = np.isfinite(out["ambient_temp_c"]) & (
        (out["ambient_temp_c"] < ta_lo) | (out["ambient_temp_c"] > ta_hi)
    )
    out["flag_out_of_range"] = v_oor | i_oor | ts_oor | ta_oor

    # Stuck sensor checks within contiguous step segments
    stuck_cfg = val_cfg.get("stuck_min_samples", {})
    seg_keys = out[["cell_id", "cycle", "step_type"]]
    cv_v_thr = float(val_cfg.get("cv_voltage_threshold_v", 4.18))
    cv_i_max = float(val_cfg.get("cv_current_abs_max_a", 1.55))

    is_cv_plateau = (
        (out["step_type"] == "charge")
        & np.isfinite(out["voltage_v"])
        & (out["voltage_v"] >= cv_v_thr)
        & np.isfinite(out["current_a"])
        & (out["current_a"].abs() <= cv_i_max)
    )
    out["flag_stuck_voltage"] = _flag_stuck_series(
        out["voltage_v"],
        seg_keys,
        min_run=int(stuck_cfg.get("voltage_v", 15)),
        exclude_mask=is_cv_plateau,
    )

    is_rest = out["current_a"].abs() <= 0.1
    out["flag_stuck_temp"] = _flag_stuck_series(
        out["surface_temp_c"],
        seg_keys,
        min_run=int(stuck_cfg.get("surface_temp_c", 20)),
        exclude_mask=is_rest,
    )
    out["flag_stuck_sensor"] = out["flag_stuck_voltage"] | out["flag_stuck_temp"]

    out["is_valid_sample"] = ~(
        out["flag_missing"]
        | out["flag_non_monotonic_time"]
        | out["flag_out_of_range"]
        | out["flag_stuck_sensor"]
    )

    sampling_df = compute_sampling_stats(out)
    per_cell_summary: list[dict[str, Any]] = []
    for cell_id, grp in out.groupby("cell_id", sort=False):
        per_cell_summary.append(
            {
                "cell_id": cell_id,
                "n_samples": int(len(grp)),
                "n_cycles": int(grp["cycle"].nunique()),
                "n_valid_samples": int(grp["is_valid_sample"].sum()),
                "valid_pct": round(100.0 * float(grp["is_valid_sample"].mean()), 3),
                "missing_core": int(grp["flag_missing"].sum()),
                "missing_ambient": int(grp["flag_missing_ambient"].sum()),
                "non_monotonic_time": int(grp["flag_non_monotonic_time"].sum()),
                "large_time_gap": int(grp["flag_large_time_gap"].sum()),
                "out_of_range": int(grp["flag_out_of_range"].sum()),
                "stuck_voltage": int(grp["flag_stuck_voltage"].sum()),
                "stuck_temp": int(grp["flag_stuck_temp"].sum()),
            }
        )

    report = {
        "total_samples": int(len(out)),
        "total_valid_samples": int(out["is_valid_sample"].sum()),
        "per_cell": per_cell_summary,
        "sampling_stats": sampling_df.to_dict(orient="records"),
    }
    return out, report
