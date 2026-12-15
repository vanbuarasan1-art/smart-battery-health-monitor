"""Causal cell drift detection: self-baseline CUSUM/robust-z and batch-invariant peer comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


MAD_TO_SIGMA = 1.4826


@dataclass
class DriftConfig:
    baseline_n_cycles: int = 12
    ambient_bucket_c: float = 5.0
    min_relative_scale_floor: float = 0.02
    monitored_features: dict[str, str] | None = None
    cusum_k: float = 1.5
    cusum_h: float = 8.0
    min_instant_z: float = 1.5
    self_persistence: int = 3
    peer_cycle_window: int = 5
    peer_min_peers: int = 2
    peer_z_threshold: float = 2.5
    peer_min_delta_diff: float = 0.03
    peer_persistence: int = 3

    @classmethod
    def from_config(cls, models_cfg: dict[str, Any]) -> "DriftConfig":
        d = models_cfg.get("drift", {})
        sc = d.get("self_cusum", {})
        pr = d.get("peer", {})
        return cls(
            baseline_n_cycles=int(d.get("baseline_n_cycles", 12)),
            ambient_bucket_c=float(d.get("ambient_bucket_c", 5.0)),
            min_relative_scale_floor=float(d.get("min_relative_scale_floor", 0.02)),
            monitored_features=dict(
                d.get(
                    "monitored_features",
                    {
                        "ic_peak_height": "decrease",
                        "ic_area_partial": "decrease",
                        "partial_v_window_duration_s": "decrease",
                        "cc_duration_s": "decrease",
                        "cc_cv_ratio": "decrease",
                    },
                )
            ),
            cusum_k=float(sc.get("slack_k", 1.5)),
            cusum_h=float(sc.get("threshold_h", 8.0)),
            min_instant_z=float(sc.get("min_instant_z", 1.5)),
            self_persistence=int(sc.get("persistence_cycles", 3)),
            peer_cycle_window=int(pr.get("cycle_window", 5)),
            peer_min_peers=int(pr.get("min_peers", 2)),
            peer_z_threshold=float(pr.get("z_threshold", 2.5)),
            peer_min_delta_diff=float(pr.get("min_delta_diff", 0.03)),
            peer_persistence=int(pr.get("persistence_cycles", 3)),
        )


def _bucket_ambient(temp_c: float, step_c: float) -> float:
    if not np.isfinite(temp_c) or step_c <= 0:
        return np.nan
    return float(round(temp_c / step_c) * step_c)


def _robust_mad(x: np.ndarray) -> float:
    med = np.median(x)
    return float(MAD_TO_SIGMA * np.median(np.abs(x - med)))


class DriftDetector:
    """Detects gradual cell drift against self early-life baseline and same-condition peers.

    Training (`fit`) uses only training cells to estimate early-life dispersion floors and
    peer reference degradation trajectories, preventing test leakage.
    """

    def __init__(self, cfg: DriftConfig | None = None) -> None:
        self.cfg = cfg or DriftConfig()
        self.feature_cols = list((self.cfg.monitored_features or {}).keys())
        self._rel_scale_floors: dict[str, float] = {}
        self._peer_deltas_by_bucket: dict[float, pd.DataFrame] = {}
        self._peer_delta_floor: float = self.cfg.min_relative_scale_floor
        self.is_fitted: bool = False

    def _compute_cell_baseline(
        self, cell_df: pd.DataFrame
    ) -> tuple[dict[str, float], dict[str, float], int] | None:
        """Fit robust location and scale on a cell's first N complete usable cycles."""
        usable = cell_df[
            (cell_df["soh_feature_status"] == "available")
            & np.isfinite(cell_df[self.feature_cols]).all(axis=1)
        ].sort_values("cycle")
        if len(usable) < self.cfg.baseline_n_cycles:
            return None

        early = usable.iloc[: self.cfg.baseline_n_cycles]
        last_baseline_cycle = int(early["cycle"].iloc[-1])
        locs: dict[str, float] = {}
        scales: dict[str, float] = {}
        for col in self.feature_cols:
            vals = early[col].to_numpy(dtype=float)
            mu = float(np.median(vals))
            mad = _robust_mad(vals)
            rel_floor = self._rel_scale_floors.get(col, self.cfg.min_relative_scale_floor)
            floor = max(rel_floor * abs(mu), 1e-6)
            locs[col] = mu
            scales[col] = max(mad, floor)
        return locs, scales, last_baseline_cycle

    def fit(self, train_df: pd.DataFrame) -> "DriftDetector":
        """Learn early-life scale floors and peer trajectories strictly from training cells."""
        rel_mads: dict[str, list[float]] = {c: [] for c in self.feature_cols}
        peer_frames: list[pd.DataFrame] = []

        for cell_id, cell_grp in train_df.groupby("cell_id", sort=False):
            usable = cell_grp[
                (cell_grp["soh_feature_status"] == "available")
                & np.isfinite(cell_grp[self.feature_cols]).all(axis=1)
            ].sort_values("cycle")
            if len(usable) < self.cfg.baseline_n_cycles:
                continue

            early = usable.iloc[: self.cfg.baseline_n_cycles]
            cell_locs: dict[str, float] = {}
            for col in self.feature_cols:
                vals = early[col].to_numpy(dtype=float)
                mu = float(np.median(vals))
                cell_locs[col] = mu
                if abs(mu) > 1e-9:
                    rel_mads[col].append(_robust_mad(vals) / abs(mu))

            # Build self-normalized degradation delta per cycle for peer comparison
            # Positive delta_deg means the cell has degraded relative to its own early baseline
            deg_cols = []
            for col, direction in (self.cfg.monitored_features or {}).items():
                mu = cell_locs[col]
                denom = max(abs(mu), 1e-9)
                raw_vals = usable[col].to_numpy(dtype=float)
                deg = (mu - raw_vals) / denom if direction == "decrease" else (raw_vals - mu) / denom
                deg_cols.append(deg)

            agg_deg = np.median(np.vstack(deg_cols), axis=0)
            amb_col = (
                usable["ambient_temp_c"].to_numpy(dtype=float)
                if "ambient_temp_c" in usable.columns
                else np.full(len(usable), np.nan)
            )
            amb_med = float(np.nanmedian(amb_col)) if np.isfinite(amb_col).any() else np.nan
            bucket = _bucket_ambient(amb_med, self.cfg.ambient_bucket_c)

            peer_frames.append(
                pd.DataFrame(
                    {
                        "cell_id": str(cell_id),
                        "cycle": usable["cycle"].to_numpy(dtype=int),
                        "ambient_bucket": bucket,
                        "deg_delta": agg_deg,
                    }
                )
            )

        for col in self.feature_cols:
            mads = rel_mads[col]
            med_mad = float(np.median(mads)) if mads else self.cfg.min_relative_scale_floor
            self._rel_scale_floors[col] = max(med_mad, self.cfg.min_relative_scale_floor)

        self._peer_deltas_by_bucket = {}
        if peer_frames:
            all_peers = pd.concat(peer_frames, ignore_index=True)
            for bkt, bgrp in all_peers.groupby("ambient_bucket", dropna=False):
                key = np.nan if pd.isna(bkt) else float(bkt)
                self._peer_deltas_by_bucket[key] = bgrp.copy()
            # Estimate baseline dispersion across early peer deltas
            early_peers = all_peers[all_peers["cycle"] <= self.cfg.baseline_n_cycles + 1]
            if not early_peers.empty:
                self._peer_delta_floor = max(
                    _robust_mad(early_peers["deg_delta"].to_numpy(dtype=float)),
                    self.cfg.min_relative_scale_floor,
                )

        self.is_fitted = True
        return self

    def _lookup_peer_stats(
        self, cell_id: str, cycle: int, ambient_bucket: float
    ) -> tuple[float, float, int] | None:
        """Return (peer_median_deg, peer_mad_deg, n_peers) using strictly cycles <= `cycle`."""
        # Match ambient bucket (exact NaN key fallback if ambient unknown)
        peer_df = None
        if np.isfinite(ambient_bucket) and ambient_bucket in self._peer_deltas_by_bucket:
            peer_df = self._peer_deltas_by_bucket[ambient_bucket]
        if peer_df is None or peer_df.empty:
            return None

        lo_cyc = max(1, cycle - self.cfg.peer_cycle_window)
        sub = peer_df[
            (peer_df["cell_id"] != str(cell_id))
            & (peer_df["cycle"] >= lo_cyc)
            & (peer_df["cycle"] <= cycle)
        ]
        if sub.empty:
            return None

        # One latest observation per peer cell inside [cycle - W, cycle]
        per_peer = sub.sort_values("cycle").groupby("cell_id", sort=False)["deg_delta"].last()
        if len(per_peer) < self.cfg.peer_min_peers:
            return None

        vals = per_peer.to_numpy(dtype=float)
        return float(np.median(vals)), max(_robust_mad(vals), self._peer_delta_floor), int(len(vals))

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score each cell-cycle causally for self-baseline and peer drift."""
        if not self.is_fitted:
            raise RuntimeError("DriftDetector must be fitted before calling score().")

        results: list[pd.DataFrame] = []
        for cell_id, cell_grp in df.groupby("cell_id", sort=False):
            g = cell_grp.sort_values("cycle").copy()
            baseline = self._compute_cell_baseline(g)

            n = len(g)
            self_z_arr = np.full(n, np.nan, dtype=float)
            deg_delta_arr = np.full(n, np.nan, dtype=float)
            cusum_arr = np.full(n, np.nan, dtype=float)
            self_flag_arr = np.zeros(n, dtype=bool)
            peer_z_arr = np.full(n, np.nan, dtype=float)
            peer_flag_arr = np.zeros(n, dtype=bool)
            drift_status_arr = np.full(n, "unavailable", dtype=object)
            reason_arr = np.full(n, "", dtype=object)

            if baseline is None:
                out_cell = pd.DataFrame(
                    {
                        "cell_id": str(cell_id),
                        "cycle": g["cycle"].to_numpy(dtype=int),
                        "drift_status": drift_status_arr,
                        "self_z": self_z_arr,
                        "self_cusum": cusum_arr,
                        "self_drift_flag": self_flag_arr,
                        "deg_delta": deg_delta_arr,
                        "peer_z": peer_z_arr,
                        "peer_drift_flag": peer_flag_arr,
                        "combined_drift_flag": np.zeros(n, dtype=bool),
                        "drift_reason": "insufficient_baseline_cycles",
                    }
                )
                results.append(out_cell)
                continue

            locs, scales, last_base_cyc = baseline
            cusum_s = 0.0
            self_streak = 0
            peer_streak = 0

            amb_series = (
                g["ambient_temp_c"].to_numpy(dtype=float)
                if "ambient_temp_c" in g.columns
                else np.full(n, np.nan)
            )
            valid_amb = amb_series[np.isfinite(amb_series)]
            cell_amb_bkt = _bucket_ambient(
                float(np.median(valid_amb)) if valid_amb.size > 0 else np.nan,
                self.cfg.ambient_bucket_c,
            )

            for idx, (_, row) in enumerate(g.iterrows()):
                cyc = int(row["cycle"])
                is_avail = row.get("soh_feature_status", "available") == "available"
                feat_vals = [float(row[c]) for c in self.feature_cols]
                if not is_avail or not np.isfinite(feat_vals).all():
                    drift_status_arr[idx] = "unavailable"
                    reason_arr[idx] = "unavailable_features"
                    self_streak = 0
                    peer_streak = 0
                    continue

                z_list = []
                d_list = []
                for col, direction in (self.cfg.monitored_features or {}).items():
                    val = float(row[col])
                    mu = locs[col]
                    sc = scales[col]
                    if direction == "decrease":
                        z_j = (mu - val) / sc
                        d_j = (mu - val) / max(abs(mu), 1e-9)
                    else:
                        z_j = (val - mu) / sc
                        d_j = (val - mu) / max(abs(mu), 1e-9)
                    z_list.append(z_j)
                    d_list.append(d_j)

                z_med = float(np.median(z_list))
                d_med = float(np.median(d_list))
                self_z_arr[idx] = z_med
                deg_delta_arr[idx] = d_med

                if cyc <= last_base_cyc:
                    drift_status_arr[idx] = "baseline_warmup"
                    cusum_arr[idx] = 0.0
                    continue

                drift_status_arr[idx] = "available"
                cusum_s = max(0.0, cusum_s + (z_med - self.cfg.cusum_k))
                cusum_arr[idx] = cusum_s

                if cusum_s >= self.cfg.cusum_h and z_med >= self.cfg.min_instant_z:
                    self_streak += 1
                else:
                    self_streak = 0
                self_flag_arr[idx] = self_streak >= self.cfg.self_persistence

                peer_stats = self._lookup_peer_stats(str(cell_id), cyc, cell_amb_bkt)
                if peer_stats is not None:
                    p_med, p_mad, _ = peer_stats
                    diff = d_med - p_med
                    pz = diff / p_mad
                    peer_z_arr[idx] = pz
                    if pz >= self.cfg.peer_z_threshold and diff >= self.cfg.peer_min_delta_diff:
                        peer_streak += 1
                    else:
                        peer_streak = 0
                    peer_flag_arr[idx] = peer_streak >= self.cfg.peer_persistence
                else:
                    peer_streak = 0

                reasons = []
                if self_flag_arr[idx]:
                    reasons.append("self_baseline_cusum")
                if peer_flag_arr[idx]:
                    reasons.append("peer_divergence")
                reason_arr[idx] = "+".join(reasons) if reasons else "none"

            results.append(
                pd.DataFrame(
                    {
                        "cell_id": str(cell_id),
                        "cycle": g["cycle"].to_numpy(dtype=int),
                        "drift_status": drift_status_arr,
                        "self_z": self_z_arr,
                        "self_cusum": cusum_arr,
                        "self_drift_flag": self_flag_arr,
                        "deg_delta": deg_delta_arr,
                        "peer_z": peer_z_arr,
                        "peer_drift_flag": peer_flag_arr,
                        "combined_drift_flag": self_flag_arr | peer_flag_arr,
                        "drift_reason": reason_arr,
                    }
                )
            )

        return pd.concat(results, ignore_index=True)
