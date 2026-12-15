"""Causal, leak-free per-cycle feature extraction for SoH estimation.

Strictly uses charge-phase partial-curve, dQ/dV, resistance proxy, duration, and
temperature features. Never accesses measured discharge capacity or full-discharge data.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


FEATURE_COLUMNS: list[str] = [
    "cc_duration_s",
    "cv_duration_s",
    "total_active_charge_s",
    "cc_cv_ratio",
    "cv_to_total_frac",
    "cv_current_decay_slope",
    "partial_v_window_duration_s",
    "partial_v_mean",
    "partial_v_std",
    "partial_v_q25",
    "partial_v_q50",
    "partial_v_q75",
    "partial_dv_dt",
    "ic_peak_height",
    "ic_peak_voltage",
    "ic_area_partial",
    "ic_mean",
    "ic_std",
    "ir_charge_onset_ohm",
    "ir_prepulse_ohm",
    "charge_temp_rise_c",
    "charge_temp_end_minus_start_c",
    "charge_temp_excess_mean_c",
    "charge_temp_peak_c",
]


def _select_best_charge_segment(
    chg: pd.DataFrame, cc_i_min: float, cv_v_min: float
) -> pd.DataFrame:
    """Split on large time gaps or non-monotonic jumps and keep the best active CC segment."""
    if chg.empty:
        return chg
    if "flag_large_time_gap" in chg.columns:
        breaks = chg["flag_large_time_gap"].fillna(False).to_numpy(dtype=bool)
    else:
        dt = chg["time_s"].diff().fillna(0.0).to_numpy()
        breaks = (dt > 60.0) | (dt < 0.0)
    seg_ids = np.cumsum(breaks)
    if seg_ids.max() == 0:
        return chg

    # Prefer the segment containing a real CC phase; tie-break by sample count
    best_seg = 0
    best_score = (-1, -1)
    for seg_id in np.unique(seg_ids):
        sub = chg.iloc[seg_ids == seg_id]
        n_cc = int(((sub["current_a"] >= cc_i_min) & (sub["voltage_v"] < cv_v_min)).sum())
        score = (1 if n_cc >= 10 else 0, n_cc + len(sub))
        if score > best_score:
            best_score = score
            best_seg = int(seg_id)
    return chg.iloc[seg_ids == best_seg]


def _sum_masked_dt(t: np.ndarray, mask: np.ndarray) -> float:
    """Sum true time intervals where samples belong to `mask` (no 1 Hz assumption)."""
    if t.size < 2:
        return 0.0
    dt = np.diff(t)
    valid_dt = np.isfinite(dt) & (dt > 0)
    active_interval = mask[:-1] & valid_dt
    return float(np.sum(dt[active_interval]))


def _compute_ic_features(
    t_cc: np.ndarray,
    v_cc: np.ndarray,
    i_cc: np.ndarray,
    v_lo: float,
    v_hi: float,
    dv: float,
    savgol_win: int,
    savgol_poly: int,
) -> dict[str, float]:
    """Compute incremental capacity (dQ/dV) metrics over a fixed CC voltage window."""
    nan_res = {
        "ic_peak_height": np.nan,
        "ic_peak_voltage": np.nan,
        "ic_area_partial": np.nan,
        "ic_mean": np.nan,
        "ic_std": np.nan,
    }
    if t_cc.size < 10:
        return nan_res

    # Ensure strictly increasing voltage envelope for monotonic Q(V) interpolation
    order = np.argsort(t_cc)
    t_s = t_cc[order]
    v_s = v_cc[order]
    i_s = i_cc[order]

    dt = np.diff(t_s)
    dq_ah = 0.5 * (i_s[:-1] + i_s[1:]) * np.maximum(dt, 0.0) / 3600.0
    q_ah = np.concatenate([[0.0], np.cumsum(dq_ah)])

    # Cumulative running max of voltage ensures monotonic interpolation against V
    v_mono = np.maximum.accumulate(v_s)
    if v_mono[0] > v_lo or v_mono[-1] < v_hi:
        return nan_res

    # Deduplicate voltage points by keeping last Q at identical V
    _, uniq_idx = np.unique(v_mono, return_index=True)
    v_u = v_mono[uniq_idx]
    q_u = q_ah[uniq_idx]
    if v_u.size < 8:
        return nan_res

    v_grid = np.arange(v_lo, v_hi + 1e-9, dv)
    q_grid = np.interp(v_grid, v_u, q_u)
    dq_dv = np.gradient(q_grid, v_grid)

    win = min(savgol_win, dq_dv.size if dq_dv.size % 2 == 1 else dq_dv.size - 1)
    if win > savgol_poly and win >= 3:
        dq_dv = savgol_filter(dq_dv, window_length=win, polyorder=savgol_poly)

    peak_idx = int(np.argmax(dq_dv))
    area = float(np.trapezoid(dq_dv, v_grid))
    return {
        "ic_peak_height": float(dq_dv[peak_idx]),
        "ic_peak_voltage": float(v_grid[peak_idx]),
        "ic_area_partial": area,
        "ic_mean": float(np.mean(dq_dv)),
        "ic_std": float(np.std(dq_dv)),
    }


def _extract_single_cycle(
    cyc_df: pd.DataFrame, feat_cfg: dict[str, Any]
) -> dict[str, Any]:
    """Extract causal charge-phase features for one (cell_id, cycle) pair."""
    min_samples = int(feat_cfg.get("min_charge_samples", 50))
    min_valid_frac = float(feat_cfg.get("min_valid_fraction", 0.90))
    cc_i_min = float(feat_cfg.get("cc_current_min_a", 1.2))
    cv_v_min = float(feat_cfg.get("cv_voltage_min_v", 4.18))
    cv_i_end = float(feat_cfg.get("cv_end_current_a", 0.05))
    early_win_s = float(feat_cfg.get("early_cc_window_s", 900.0))
    pv_lo, pv_hi = [float(x) for x in feat_cfg.get("partial_voltage_window_v", [3.88, 4.16])]
    ic_lo, ic_hi = [float(x) for x in feat_cfg.get("ic_voltage_range_v", [3.88, 4.18])]
    ic_dv = float(feat_cfg.get("ic_dv_v", 0.01))
    ic_win = int(feat_cfg.get("ic_savgol_window", 7))
    ic_poly = int(feat_cfg.get("ic_savgol_polyorder", 2))
    ir_min_di = float(feat_cfg.get("ir_min_delta_i_a", 0.5))

    base_row: dict[str, Any] = {col: np.nan for col in FEATURE_COLUMNS}
    base_row["soh_feature_status"] = "unavailable"
    base_row["unavailable_reason"] = ""

    chg_all = cyc_df[cyc_df["step_type"] == "charge"]
    if chg_all.empty:
        base_row["unavailable_reason"] = "no_charge_step"
        return base_row

    chg_seg = _select_best_charge_segment(chg_all, cc_i_min=cc_i_min, cv_v_min=cv_v_min)
    if "is_valid_sample" in chg_seg.columns:
        valid_mask = chg_seg["is_valid_sample"].to_numpy(dtype=bool)
    else:
        valid_mask = (
            np.isfinite(chg_seg["time_s"])
            & np.isfinite(chg_seg["voltage_v"])
            & np.isfinite(chg_seg["current_a"])
            & np.isfinite(chg_seg["surface_temp_c"])
        ).to_numpy(dtype=bool)

    valid_frac = float(np.mean(valid_mask)) if len(chg_seg) > 0 else 0.0
    chg = chg_seg.iloc[valid_mask]
    if len(chg) < min_samples or valid_frac < min_valid_frac:
        base_row["unavailable_reason"] = "insufficient_valid_charge_samples"
        return base_row

    t = chg["time_s"].to_numpy(dtype=float)
    v = chg["voltage_v"].to_numpy(dtype=float)
    i = chg["current_a"].to_numpy(dtype=float)
    temp = chg["surface_temp_c"].to_numpy(dtype=float)
    amb = chg["ambient_temp_c"].to_numpy(dtype=float)

    # CC and CV regime masks
    cc_mask = (i >= cc_i_min) & (v < cv_v_min)
    cv_mask = (v >= cv_v_min) & (i > cv_i_end)
    active_mask = i > cv_i_end

    cc_dur = _sum_masked_dt(t, cc_mask)
    cv_dur = _sum_masked_dt(t, cv_mask)
    total_active_dur = _sum_masked_dt(t, active_mask)

    if cc_mask.sum() < 5 or total_active_dur <= 0:
        base_row["unavailable_reason"] = "missing_cc_phase"
        return base_row

    # CV log-current decay slope (s^-1)
    cv_slope = np.nan
    if cv_mask.sum() >= 10:
        t_cv = t[cv_mask] - t[cv_mask][0]
        i_cv = np.clip(i[cv_mask], 1e-4, None)
        if t_cv[-1] > t_cv[0]:
            cv_slope = float(np.polyfit(t_cv, np.log(i_cv), 1)[0])

    # Partial-curve voltage stats on early CC window + fixed voltage window [pv_lo, pv_hi]
    t_cc = t[cc_mask]
    v_cc = v[cc_mask]
    i_cc = i[cc_mask]
    t_cc_rel = t_cc - t_cc[0]

    early_mask = t_cc_rel <= early_win_s
    v_early = v_cc[early_mask] if early_mask.sum() >= 3 else v_cc

    pv_mask = (v_cc >= pv_lo) & (v_cc <= pv_hi)
    if pv_mask.sum() >= 3:
        t_pv = t_cc[pv_mask]
        v_pv = v_cc[pv_mask]
        pv_dur = float(t_pv[-1] - t_pv[0])
        pv_dv_dt = float((v_pv[-1] - v_pv[0]) / pv_dur) if pv_dur > 0 else np.nan
    else:
        pv_dur = np.nan
        pv_dv_dt = np.nan

    # Incremental capacity dQ/dV over [ic_lo, ic_hi]
    ic_feats = _compute_ic_features(
        t_cc=t_cc,
        v_cc=v_cc,
        i_cc=i_cc,
        v_lo=ic_lo,
        v_hi=ic_hi,
        dv=ic_dv,
        savgol_win=ic_win,
        savgol_poly=ic_poly,
    )

    # Internal resistance proxies from current step transitions (no discharge capacity used)
    di = np.diff(i)
    dv_step = np.diff(v)
    onset_candidates = np.where((np.abs(di[: min(10, di.size)]) >= ir_min_di))[0]
    if onset_candidates.size > 0:
        best_idx = int(onset_candidates[np.argmax(np.abs(di[onset_candidates]))])
        ir_onset = float(abs(dv_step[best_idx] / di[best_idx]))
        # Pre-pulse step (typically rest -> pre-charge pulse at sample 0 -> 1)
        first_idx = int(onset_candidates[0])
        ir_prepulse = float(abs(dv_step[first_idx] / di[first_idx]))
    else:
        ir_onset = np.nan
        ir_prepulse = np.nan

    # Temperature rise during active charge
    temp_act = temp[active_mask] if active_mask.any() else temp
    amb_act = amb[active_mask] if active_mask.any() else amb
    temp_excess = (
        float(np.nanmean(temp_act - amb_act))
        if np.isfinite(amb_act).any()
        else np.nan
    )

    row: dict[str, Any] = {
        "cc_duration_s": cc_dur,
        "cv_duration_s": cv_dur,
        "total_active_charge_s": total_active_dur,
        "cc_cv_ratio": float(cc_dur / (cc_dur + cv_dur + 1e-6)),
        "cv_to_total_frac": float(cv_dur / (total_active_dur + 1e-6)),
        "cv_current_decay_slope": cv_slope,
        "partial_v_window_duration_s": pv_dur,
        "partial_v_mean": float(np.mean(v_early)),
        "partial_v_std": float(np.std(v_early)),
        "partial_v_q25": float(np.quantile(v_early, 0.25)),
        "partial_v_q50": float(np.quantile(v_early, 0.50)),
        "partial_v_q75": float(np.quantile(v_early, 0.75)),
        "partial_dv_dt": pv_dv_dt,
        **ic_feats,
        "ir_charge_onset_ohm": ir_onset,
        "ir_prepulse_ohm": ir_prepulse,
        "charge_temp_rise_c": float(np.max(temp_act) - np.min(temp_act)),
        "charge_temp_end_minus_start_c": float(temp_act[-1] - temp_act[0]),
        "charge_temp_excess_mean_c": temp_excess,
        "charge_temp_peak_c": float(np.max(temp_act)),
        "soh_feature_status": "available",
        "unavailable_reason": "",
    }
    return row


def extract_cycle_features(
    samples_df: pd.DataFrame, features_cfg: dict[str, Any]
) -> pd.DataFrame:
    """Extract one row of causal charge-phase features per (cell_id, cycle).

    Does NOT accept `cycle_metadata` or discharge capacity, enforcing the
    anti-leakage rule by construction.
    """
    feat_cfg = features_cfg.get("cycle_features", features_cfg)
    rows: list[dict[str, Any]] = []
    for (cell_id, cycle), grp in samples_df.groupby(["cell_id", "cycle"], sort=False):
        feats = _extract_single_cycle(grp, feat_cfg)
        rows.append({"cell_id": str(cell_id), "cycle": int(cycle), **feats})
    return pd.DataFrame(rows)
