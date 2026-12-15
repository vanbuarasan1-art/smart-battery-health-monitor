"""Causal thermal residual model predicting expected temperature from current, ambient, and history."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.streaming_features import extract_streaming_features, get_streaming_feature_names


@dataclass
class ThermalConfig:
    healthy_max_cycle: int = 25
    healthy_min_soh_pct: float = 88.0
    ridge_alpha: float = 10.0
    fallback_ambient_c: float = 24.0
    confidence_with_ambient: float = 1.0
    confidence_missing_ambient: float = 0.5
    residual_ema_tau_s: float = 30.0
    ror_window_s: float = 60.0
    gap_reset_threshold_s: float = 30.0
    watch_residual_c: float = 3.5
    warning_residual_c: float = 5.5
    warning_joint_residual_c: float = 4.0
    warning_ror_c_per_min: float = 0.35
    critical_residual_c: float = 8.5
    critical_joint_residual_c: float = 6.5
    critical_ror_c_per_min: float = 0.60
    persistence_s: float = 45.0
    min_persistence_samples: int = 3

    @classmethod
    def from_config(
        cls, models_cfg: dict[str, Any], features_cfg: dict[str, Any] | None = None
    ) -> "ThermalConfig":
        t = models_cfg.get("thermal", {})
        s = (features_cfg or {}).get("streaming_features", {})
        return cls(
            healthy_max_cycle=int(t.get("healthy_max_cycle", 25)),
            healthy_min_soh_pct=float(t.get("healthy_min_soh_pct", 88.0)),
            ridge_alpha=float(t.get("ridge_alpha", 10.0)),
            fallback_ambient_c=float(t.get("fallback_ambient_c", 24.0)),
            confidence_with_ambient=float(t.get("confidence_with_ambient", 1.0)),
            confidence_missing_ambient=float(t.get("confidence_missing_ambient", 0.5)),
            residual_ema_tau_s=float(s.get("residual_ema_tau_s", 30.0)),
            ror_window_s=float(s.get("ror_window_s", 60.0)),
            gap_reset_threshold_s=float(s.get("gap_reset_threshold_s", 30.0)),
            watch_residual_c=float(t.get("watch_residual_c", 3.5)),
            warning_residual_c=float(t.get("warning_residual_c", 5.5)),
            warning_joint_residual_c=float(t.get("warning_joint_residual_c", 4.0)),
            warning_ror_c_per_min=float(t.get("warning_ror_c_per_min", 0.35)),
            critical_residual_c=float(t.get("critical_residual_c", 8.5)),
            critical_joint_residual_c=float(t.get("critical_joint_residual_c", 6.5)),
            critical_ror_c_per_min=float(t.get("critical_ror_c_per_min", 0.60)),
            persistence_s=float(t.get("persistence_s", 45.0)),
            min_persistence_samples=int(t.get("min_persistence_samples", 3)),
        )


class ThermalResidualModel:
    """Predicts expected cell surface temperature from current, ambient, and causal history."""

    def __init__(
        self,
        cfg: ThermalConfig | None = None,
        features_cfg: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = cfg or ThermalConfig()
        self.features_cfg = features_cfg or {
            "streaming_features": {
                "ema_taus_s": [60.0, 300.0, 900.0, 1800.0],
                "gap_reset_threshold_s": self.cfg.gap_reset_threshold_s,
            }
        }
        taus = [
            float(x)
            for x in self.features_cfg.get("streaming_features", {}).get(
                "ema_taus_s", [60.0, 300.0, 900.0, 1800.0]
            )
        ]
        self.feature_cols = get_streaming_feature_names(taus)
        self._pipeline: Pipeline | None = None
        self._train_ambient_fallback: float = self.cfg.fallback_ambient_c
        self.is_fitted: bool = False

    def fit(
        self,
        train_samples: pd.DataFrame,
        streaming_feats: pd.DataFrame | None = None,
    ) -> "ThermalResidualModel":
        """Fit thermal expectation model strictly on valid healthy training samples."""
        feats = (
            streaming_feats
            if streaming_feats is not None
            else extract_streaming_features(train_samples, self.features_cfg)
        )
        valid_mask = (
            np.isfinite(train_samples["surface_temp_c"].to_numpy(dtype=float))
            & np.isfinite(train_samples["ambient_temp_c"].to_numpy(dtype=float))
            & np.isfinite(feats[self.feature_cols].to_numpy(dtype=float)).all(axis=1)
        )
        if "is_valid_sample" in train_samples.columns:
            valid_mask &= train_samples["is_valid_sample"].fillna(False).to_numpy(dtype=bool)

        if not valid_mask.any():
            raise ValueError("No valid training samples with finite temperature and ambient.")

        X = feats.loc[valid_mask, self.feature_cols].to_numpy(dtype=float)
        y_dt = (
            train_samples.loc[valid_mask, "surface_temp_c"].to_numpy(dtype=float)
            - train_samples.loc[valid_mask, "ambient_temp_c"].to_numpy(dtype=float)
        )
        self._train_ambient_fallback = float(
            np.nanmedian(train_samples.loc[valid_mask, "ambient_temp_c"].to_numpy(dtype=float))
        )

        self._pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=self.cfg.ridge_alpha)),
            ]
        )
        self._pipeline.fit(X, y_dt)
        self.is_fitted = True
        return self

    def _raw_sample_level(self, res_smooth: float, ror_min: float) -> int:
        """Map smoothed residual (°C) and rate of rise (°C/min) to 0=normal, 1=watch, 2=warning, 3=critical."""
        c = self.cfg
        ror_val = ror_min if np.isfinite(ror_min) else 0.0
        if res_smooth >= c.critical_residual_c or (
            res_smooth >= c.critical_joint_residual_c and ror_val >= c.critical_ror_c_per_min
        ):
            return 3
        if res_smooth >= c.warning_residual_c or (
            res_smooth >= c.warning_joint_residual_c and ror_val >= c.warning_ror_c_per_min
        ):
            return 2
        if res_smooth >= c.watch_residual_c:
            return 1
        return 0

    def score(
        self,
        samples_df: pd.DataFrame,
        streaming_feats: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Score telemetry stream causally for thermal residuals, rate of rise, and persistent severity."""
        if not self.is_fitted or self._pipeline is None:
            raise RuntimeError("ThermalResidualModel must be fitted before calling score().")

        feats = (
            streaming_feats
            if streaming_feats is not None
            else extract_streaming_features(samples_df, self.features_cfg)
        )

        n = len(samples_df)
        t_arr = pd.to_numeric(samples_df["time_s"], errors="coerce").to_numpy(dtype=float)
        ts_arr = pd.to_numeric(samples_df["surface_temp_c"], errors="coerce").to_numpy(dtype=float)
        ta_arr = pd.to_numeric(samples_df["ambient_temp_c"], errors="coerce").to_numpy(dtype=float)
        X_all = feats[self.feature_cols].to_numpy(dtype=float)

        valid_core = np.isfinite(t_arr) & np.isfinite(ts_arr) & np.isfinite(X_all).all(axis=1)
        if "is_valid_sample" in samples_df.columns:
            valid_core &= samples_df["is_valid_sample"].fillna(False).to_numpy(dtype=bool)

        amb_missing = ~np.isfinite(ta_arr)
        ta_eff = np.where(amb_missing, self._train_ambient_fallback, ta_arr)

        t_hat = np.full(n, np.nan, dtype=float)
        if valid_core.any():
            pred_dt = self._pipeline.predict(X_all[valid_core])
            t_hat[valid_core] = ta_eff[valid_core] + pred_dt

        raw_res = ts_arr - t_hat
        res_smooth = np.full(n, np.nan, dtype=float)
        ror_c_per_min = np.full(n, np.nan, dtype=float)
        severity = np.full(n, "unavailable", dtype=object)
        confidence = np.zeros(n, dtype=float)
        status = np.full(n, "unavailable", dtype=object)

        lvl_names = ("normal", "watch", "warning", "critical")
        cell_ids = samples_df["cell_id"].astype(str).tolist()
        cycles = samples_df["cycle"].to_numpy(dtype=int)

        # Group indices by cell_id preserving chronological order
        start_idx = 0
        while start_idx < n:
            cid = cell_ids[start_idx]
            end_idx = start_idx + 1
            while end_idx < n and cell_ids[end_idx] == cid:
                end_idx += 1

            ema_r = np.nan
            prev_t = np.nan
            hist: deque[tuple[float, float]] = deque()
            streak_start_t = [None, None, None, None]  # for levels 1, 2, 3
            streak_cnt = [0, 0, 0, 0]

            for k in range(start_idx, end_idx):
                if not valid_core[k]:
                    streak_start_t = [None, None, None, None]
                    streak_cnt = [0, 0, 0, 0]
                    continue

                tk = float(t_arr[k])
                rk = float(raw_res[k])
                status[k] = "available"
                confidence[k] = (
                    self.cfg.confidence_missing_ambient
                    if amb_missing[k]
                    else self.cfg.confidence_with_ambient
                )

                if not np.isfinite(prev_t) or (tk - prev_t) > self.cfg.gap_reset_threshold_s or tk <= prev_t:
                    ema_r = rk
                    hist.clear()
                    streak_start_t = [None, None, None, None]
                    streak_cnt = [0, 0, 0, 0]
                else:
                    dt = tk - prev_t
                    alpha = 1.0 - float(np.exp(-dt / max(self.cfg.residual_ema_tau_s, 1e-6)))
                    ema_r = (1.0 - alpha) * ema_r + alpha * rk

                prev_t = tk
                res_smooth[k] = ema_r
                hist.append((tk, ema_r))

                # Causal rate of rise over ror_window_s
                while len(hist) > 2 and (tk - hist[1][0]) >= self.cfg.ror_window_s:
                    hist.popleft()
                if len(hist) >= 2 and (tk - hist[0][0]) > 0.0:
                    ror = 60.0 * (ema_r - hist[0][1]) / (tk - hist[0][0])
                else:
                    ror = 0.0
                ror_c_per_min[k] = ror

                raw_lvl = self._raw_sample_level(ema_r, ror)
                persisted_lvl = 0
                for lvl in (1, 2, 3):
                    if raw_lvl >= lvl:
                        if streak_start_t[lvl] is None:
                            streak_start_t[lvl] = tk
                        streak_cnt[lvl] += 1
                        elapsed = tk - float(streak_start_t[lvl])
                        if (
                            elapsed >= self.cfg.persistence_s
                            and streak_cnt[lvl] >= self.cfg.min_persistence_samples
                        ):
                            persisted_lvl = lvl
                    else:
                        streak_start_t[lvl] = None
                        streak_cnt[lvl] = 0

                severity[k] = lvl_names[persisted_lvl]

            start_idx = end_idx

        return pd.DataFrame(
            {
                "cell_id": samples_df["cell_id"].astype(str).to_numpy(),
                "cycle": cycles,
                "time_s": t_arr,
                "thermal_status": status,
                "ambient_missing": amb_missing,
                "thermal_confidence": confidence,
                "expected_temp_c": t_hat,
                "thermal_residual_c": raw_res,
                "thermal_residual_smooth_c": res_smooth,
                "thermal_ror_c_per_min": ror_c_per_min,
                "thermal_severity": severity,
            },
            index=samples_df.index,
        )
