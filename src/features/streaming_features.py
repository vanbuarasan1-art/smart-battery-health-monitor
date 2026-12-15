"""Strictly causal, dt-aware streaming features for real-time thermal monitoring.

Features at index t use only telemetry available at or before time t, and adapt
to irregular sampling intervals (never assuming 1 Hz).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


STREAMING_BASE_COLS: list[str] = [
    "i_sq",
    "i_abs",
    "i_signed",
]


def get_streaming_feature_names(taus_s: list[float]) -> list[str]:
    names = list(STREAMING_BASE_COLS)
    for tau in taus_s:
        t_lbl = int(round(tau))
        names.extend(
            [
                f"ema_i2_{t_lbl}s",
                f"ema_iabs_{t_lbl}s",
                f"ema_i_{t_lbl}s",
            ]
        )
    return names


def extract_streaming_features(
    samples_df: pd.DataFrame, features_cfg: dict[str, Any]
) -> pd.DataFrame:
    """Compute causal dt-aware EMAs of current and overpotential power per cell.

    Pauses larger than `gap_reset_threshold_s` decay the thermal EMAs assuming I=0
    rest during the gap, without peeking at future samples.
    """
    scfg = features_cfg.get("streaming_features", features_cfg)
    taus = [float(x) for x in scfg.get("ema_taus_s", [60.0, 300.0, 900.0, 1800.0])]
    gap_thr = float(scfg.get("gap_reset_threshold_s", 30.0))
    feat_names = get_streaming_feature_names(taus)

    if samples_df.empty:
        return pd.DataFrame(columns=feat_names)

    out_chunks: list[pd.DataFrame] = []
    for _, grp in samples_df.groupby("cell_id", sort=False):
        n = len(grp)
        t_list = pd.to_numeric(grp["time_s"], errors="coerce").to_numpy(dtype=float).tolist()
        i_list = pd.to_numeric(grp["current_a"], errors="coerce").to_numpy(dtype=float).tolist()
        if "is_valid_sample" in grp.columns:
            valid_list = grp["is_valid_sample"].fillna(False).to_numpy(dtype=bool).tolist()
        else:
            valid_list = [True] * n

        n_taus = len(taus)
        ema_i2 = [0.0] * n_taus
        ema_iabs = [0.0] * n_taus
        ema_i = [0.0] * n_taus

        mat = np.full((n, len(feat_names)), np.nan, dtype=float)
        prev_t = np.nan

        for k in range(n):
            tk = t_list[k]
            ik = i_list[k]
            if not valid_list[k] or not (np.isfinite(tk) and np.isfinite(ik)):
                continue

            i2 = ik * ik
            iabs = abs(ik)

            if np.isfinite(prev_t):
                dt = tk - prev_t
                if dt < 0.0:
                    dt = 0.0
                if dt > gap_thr:
                    for m, tau in enumerate(taus):
                        decay = float(np.exp(-dt / tau))
                        ema_i2[m] *= decay
                        ema_iabs[m] *= decay
                        ema_i[m] *= decay
                elif dt > 0.0:
                    for m, tau in enumerate(taus):
                        a = 1.0 - float(np.exp(-dt / tau))
                        one_m_a = 1.0 - a
                        ema_i2[m] = one_m_a * ema_i2[m] + a * i2
                        ema_iabs[m] = one_m_a * ema_iabs[m] + a * iabs
                        ema_i[m] = one_m_a * ema_i[m] + a * ik

            prev_t = tk
            row_vals = [i2, iabs, ik]
            for m in range(n_taus):
                row_vals.extend([ema_i2[m], ema_iabs[m], ema_i[m]])
            mat[k, :] = row_vals

        out_chunks.append(pd.DataFrame(mat, index=grp.index, columns=feat_names))

    return pd.concat(out_chunks).loc[samples_df.index]
