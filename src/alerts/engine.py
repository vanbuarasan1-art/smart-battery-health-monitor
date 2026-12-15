"""Advisory alert engine combining SoH, drift, and thermal signals with persistence & hysteresis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


SEVERITY_ORDER = {"unavailable": -1, "normal": 0, "watch": 1, "warning": 2, "critical": 3}
LEVEL_NAMES = {0: "normal", 1: "watch", 2: "warning", 3: "critical"}


@dataclass
class AlertConfig:
    model_version: str = "v0.1.0"
    soh_watch_pct: float = 85.0
    soh_warning_pct: float = 80.0
    soh_critical_pct: float = 70.0
    soh_hysteresis_pct: float = 1.5
    soh_persistence_cycles: int = 2
    drift_single_severity: str = "watch"
    drift_dual_severity: str = "warning"
    thermal_hysteresis_c: float = 0.8
    dual_watch_escalates: bool = True
    escalate_min_samples: int = 2
    deescalate_cooldown_s: float = 120.0
    deescalate_min_samples: int = 5
    wide_soh_width_pct: float = 12.0
    wide_soh_penalty: float = 0.15
    missing_ambient_multiplier: float = 0.65
    unavailable_modality_penalty: float = 0.20

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "AlertConfig":
        a = cfg.get("alerts", cfg)
        soh = a.get("soh", {})
        dr = a.get("drift", {})
        th = a.get("thermal", {})
        fu = a.get("fusion", {})
        cf = a.get("confidence", {})
        return cls(
            model_version=str(a.get("model_version", "v0.1.0")),
            soh_watch_pct=float(soh.get("watch_below_pct", 85.0)),
            soh_warning_pct=float(soh.get("warning_below_pct", 80.0)),
            soh_critical_pct=float(soh.get("critical_below_pct", 70.0)),
            soh_hysteresis_pct=float(soh.get("hysteresis_pct", 1.5)),
            soh_persistence_cycles=int(soh.get("persistence_cycles", 2)),
            drift_single_severity=str(dr.get("single_source_severity", "watch")),
            drift_dual_severity=str(dr.get("dual_source_severity", "warning")),
            thermal_hysteresis_c=float(th.get("hysteresis_c", 0.8)),
            dual_watch_escalates=bool(fu.get("dual_watch_escalates_to_warning", True)),
            escalate_min_samples=int(fu.get("escalate_min_samples", 2)),
            deescalate_cooldown_s=float(fu.get("deescalate_cooldown_s", 120.0)),
            deescalate_min_samples=int(fu.get("deescalate_min_samples", 5)),
            wide_soh_width_pct=float(cf.get("wide_soh_width_pct", 12.0)),
            wide_soh_penalty=float(cf.get("wide_soh_penalty", 0.15)),
            missing_ambient_multiplier=float(cf.get("missing_ambient_multiplier", 0.65)),
            unavailable_modality_penalty=float(cf.get("unavailable_modality_penalty", 0.20)),
        )


class AlertEngine:
    """Fuses SoH, drift, and thermal outputs into persistent, traceable advisory alerts.

    Advisory only: never alters or suppresses static hardware/BMS cutoffs.
    Reports `"unavailable"` when telemetry/models cannot verify cell state.
    """

    def __init__(self, cfg: AlertConfig | None = None) -> None:
        self.cfg = cfg or AlertConfig()

    def _compute_cycle_states(
        self, soh_df: pd.DataFrame, drift_df: pd.DataFrame
    ) -> dict[tuple[str, int], dict[str, Any]]:
        """Evaluate causal per-cycle SoH and Drift alert states with cycle persistence & hysteresis."""
        soh_map = {}
        if soh_df is not None and not soh_df.empty:
            for _, r in soh_df.iterrows():
                soh_map[(str(r["cell_id"]), int(r["cycle"]))] = r

        drift_map = {}
        if drift_df is not None and not drift_df.empty:
            for _, r in drift_df.iterrows():
                drift_map[(str(r["cell_id"]), int(r["cycle"]))] = r

        all_keys = sorted(set(soh_map.keys()) | set(drift_map.keys()), key=lambda x: (x[0], x[1]))
        by_cell: dict[str, list[int]] = {}
        for cid, cyc in all_keys:
            by_cell.setdefault(cid, []).append(cyc)

        states: dict[tuple[str, int], dict[str, Any]] = {}
        for cid, cycles in by_cell.items():
            soh_lvl = 0
            streak_lvl = 0
            streak_cnt = 0

            for cyc in cycles:
                s_row = soh_map.get((cid, cyc))
                d_row = drift_map.get((cid, cyc))

                # SoH level with cycle persistence & hysteresis
                s_avail = s_row is not None and s_row.get("soh_status") == "available"
                soh_val = float(s_row["soh_pred_pct"]) if s_avail and np.isfinite(s_row["soh_pred_pct"]) else np.nan
                soh_width = (
                    float(s_row["soh_uncertainty_width_pct"])
                    if s_avail and np.isfinite(s_row.get("soh_uncertainty_width_pct", np.nan))
                    else np.nan
                )

                if np.isfinite(soh_val):
                    if soh_val <= self.cfg.soh_critical_pct:
                        raw_soh_lvl = 3
                    elif soh_val <= self.cfg.soh_warning_pct:
                        raw_soh_lvl = 2
                    elif soh_val <= self.cfg.soh_watch_pct:
                        raw_soh_lvl = 1
                    else:
                        raw_soh_lvl = 0

                    # Escalate only after persistence_cycles consecutive cycles
                    if raw_soh_lvl > soh_lvl:
                        if raw_soh_lvl == streak_lvl:
                            streak_cnt += 1
                        else:
                            streak_lvl = raw_soh_lvl
                            streak_cnt = 1
                        if streak_cnt >= self.cfg.soh_persistence_cycles:
                            soh_lvl = raw_soh_lvl
                            streak_cnt = 0
                    elif raw_soh_lvl < soh_lvl:
                        streak_lvl = 0
                        streak_cnt = 0
                        # De-escalate only if SoH clears threshold + hysteresis margin
                        h = self.cfg.soh_hysteresis_pct
                        if soh_lvl == 3 and soh_val > self.cfg.soh_critical_pct + h:
                            soh_lvl = 2 if soh_val <= self.cfg.soh_warning_pct + h else (
                                1 if soh_val <= self.cfg.soh_watch_pct + h else 0
                            )
                        elif soh_lvl == 2 and soh_val > self.cfg.soh_warning_pct + h:
                            soh_lvl = 1 if soh_val <= self.cfg.soh_watch_pct + h else 0
                        elif soh_lvl == 1 and soh_val > self.cfg.soh_watch_pct + h:
                            soh_lvl = 0
                    else:
                        streak_lvl = 0
                        streak_cnt = 0

                # Drift level
                d_status = d_row.get("drift_status", "unavailable") if d_row is not None else "unavailable"
                d_avail = d_status in ("available", "baseline_warmup")
                self_flag = bool(d_row.get("self_drift_flag", False)) if d_avail else False
                peer_flag = bool(d_row.get("peer_drift_flag", False)) if d_avail else False
                if self_flag and peer_flag:
                    drift_lvl = SEVERITY_ORDER.get(self.cfg.drift_dual_severity, 2)
                elif self_flag or peer_flag:
                    drift_lvl = SEVERITY_ORDER.get(self.cfg.drift_single_severity, 1)
                else:
                    drift_lvl = 0

                states[(cid, cyc)] = {
                    "soh_available": s_avail,
                    "soh_pred_pct": soh_val,
                    "soh_width_pct": soh_width,
                    "soh_lvl": soh_lvl,
                    "drift_available": d_avail,
                    "self_drift": self_flag,
                    "peer_drift": peer_flag,
                    "drift_lvl": drift_lvl,
                }
        return states

    def evaluate(
        self,
        thermal_df: pd.DataFrame,
        soh_df: pd.DataFrame | None = None,
        drift_df: pd.DataFrame | None = None,
        is_synthetic: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Combine thermal stream with causal prior-cycle SoH and drift states.

        Note on causality: when scoring sample (cell_id, cycle = c), only SoH/drift
        from completed prior cycles (< c) are active unless cycle c's charge step has
        already completed? Wait: since SoH/drift use ONLY charge-phase features, they
        are causally available once the charge step ends (during the subsequent discharge
        of cycle c), OR conservatively for cycle c+1. Here we attach completed-cycle
        SoH/drift strictly from `cycle - 1` during `charge` and from `cycle` during
        `discharge` when step_type is provided, or `cycle - 1` otherwise!

        Returns (sample_alerts_df, transition_events_df).
        """
        cycle_states = self._compute_cycle_states(
            soh_df if soh_df is not None else pd.DataFrame(),
            drift_df if drift_df is not None else pd.DataFrame(),
        )

        n = len(thermal_df)
        cell_ids = thermal_df["cell_id"].astype(str).to_numpy()
        cycles = thermal_df["cycle"].to_numpy(dtype=int)
        times = pd.to_numeric(thermal_df["time_s"], errors="coerce").to_numpy(dtype=float)
        th_statuses = thermal_df["thermal_status"].astype(str).to_numpy()
        th_sevs = thermal_df["thermal_severity"].astype(str).to_numpy()
        th_res = pd.to_numeric(thermal_df["thermal_residual_smooth_c"], errors="coerce").to_numpy(dtype=float)
        th_ror = pd.to_numeric(thermal_df["thermal_ror_c_per_min"], errors="coerce").to_numpy(dtype=float)
        th_conf = pd.to_numeric(thermal_df["thermal_confidence"], errors="coerce").to_numpy(dtype=float)
        amb_missing = thermal_df["ambient_missing"].fillna(False).to_numpy(dtype=bool)
        step_types = (
            thermal_df["step_type"].astype(str).to_numpy()
            if "step_type" in thermal_df.columns
            else np.full(n, "charge", dtype=object)
        )

        out_sev = np.full(n, "unavailable", dtype=object)
        out_reason = np.full(n, "unavailable_telemetry", dtype=object)
        out_conf = np.zeros(n, dtype=float)

        events: list[dict[str, Any]] = []

        idx = 0
        while idx < n:
            cid = cell_ids[idx]
            end_idx = idx + 1
            while end_idx < n and cell_ids[end_idx] == cid:
                end_idx += 1

            curr_lvl = 0
            esc_target = 0
            esc_cnt = 0
            deesc_start_t: float | None = None
            deesc_cnt = 0
            prev_emitted_sev = "normal"

            for k in range(idx, end_idx):
                cyc = int(cycles[k])
                tk = float(times[k])
                # Charge-only SoH/drift for cycle c are available only after charge finishes (during discharge)
                lookup_cyc = cyc if step_types[k] == "discharge" else (cyc - 1)
                c_state = cycle_states.get((cid, lookup_cyc))

                th_ok = th_statuses[k] == "available"
                soh_ok = c_state is not None and c_state["soh_available"]
                dr_ok = c_state is not None and c_state["drift_available"]

                if not th_ok and not soh_ok and not dr_ok:
                    out_sev[k] = "unavailable"
                    out_reason[k] = "all_modalities_unavailable"
                    out_conf[k] = 0.0
                    esc_cnt = 0
                    deesc_start_t = None
                    deesc_cnt = 0
                    if prev_emitted_sev != "unavailable":
                        events.append(
                            {
                                "cell_id": cid,
                                "cycle": cyc,
                                "time_s": tk,
                                "severity": "unavailable",
                                "reason": "all_modalities_unavailable",
                                "confidence": 0.0,
                                "model_version": self.cfg.model_version,
                                "is_synthetic": bool(is_synthetic),
                            }
                        )
                        prev_emitted_sev = "unavailable"
                    continue

                th_lvl = SEVERITY_ORDER.get(th_sevs[k], 0) if th_ok else 0
                soh_lvl = c_state["soh_lvl"] if soh_ok else 0
                dr_lvl = c_state["drift_lvl"] if dr_ok else 0

                # Combine modalities + dual-watch synergy
                raw_lvl = max(th_lvl, soh_lvl, dr_lvl)
                watch_sources = sum(1 for lv in (th_lvl, soh_lvl, dr_lvl) if lv >= 1)
                if self.cfg.dual_watch_escalates and raw_lvl == 1 and watch_sources >= 2:
                    raw_lvl = 2

                # Sample-level persistence for escalation, cooldown + hysteresis for de-escalation
                if raw_lvl > curr_lvl:
                    deesc_start_t = None
                    deesc_cnt = 0
                    if raw_lvl == esc_target:
                        esc_cnt += 1
                    else:
                        esc_target = raw_lvl
                        esc_cnt = 1
                    # Thermal warning/critical already persisted 120s in ThermalResidualModel,
                    # require escalate_min_samples for clean confirmation without extra delay
                    if esc_cnt >= self.cfg.escalate_min_samples:
                        curr_lvl = raw_lvl
                        esc_cnt = 0
                elif raw_lvl < curr_lvl:
                    esc_cnt = 0
                    # Check thermal hysteresis if thermal was holding the elevated level
                    res_k = th_res[k] if np.isfinite(th_res[k]) else 0.0
                    thermal_clears_hyst = (
                        not th_ok
                        or (curr_lvl == 3 and res_k < 7.5 - self.cfg.thermal_hysteresis_c)
                        or (curr_lvl == 2 and res_k < 5.4 - self.cfg.thermal_hysteresis_c)
                        or (curr_lvl == 1 and res_k < 4.0 - self.cfg.thermal_hysteresis_c)
                    )
                    if thermal_clears_hyst:
                        if deesc_start_t is None:
                            deesc_start_t = tk
                        deesc_cnt += 1
                        if (
                            np.isfinite(tk)
                            and (tk - deesc_start_t) >= self.cfg.deescalate_cooldown_s
                            and deesc_cnt >= self.cfg.deescalate_min_samples
                        ):
                            curr_lvl = raw_lvl
                            deesc_start_t = None
                            deesc_cnt = 0
                else:
                    esc_cnt = 0
                    deesc_start_t = None
                    deesc_cnt = 0

                sev_str = LEVEL_NAMES[curr_lvl]
                out_sev[k] = sev_str

                # Build transparent reason naming contributing signals
                reasons: list[str] = []
                if th_ok and th_lvl >= 1:
                    r_val = th_res[k] if np.isfinite(th_res[k]) else 0.0
                    ror_val = th_ror[k] if np.isfinite(th_ror[k]) else 0.0
                    reasons.append(f"thermal_{th_sevs[k]}(+{r_val:.1f}C,{ror_val:.2f}C/min)")
                if dr_ok and dr_lvl >= 1:
                    d_tags = []
                    if c_state["self_drift"]:
                        d_tags.append("self_drift")
                    if c_state["peer_drift"]:
                        d_tags.append("peer_drift")
                    reasons.append("+".join(d_tags))
                if soh_ok and soh_lvl >= 1:
                    reasons.append(f"soh_low({c_state['soh_pred_pct']:.1f}%)")
                if not reasons and curr_lvl > 0:
                    reasons.append("hysteresis_hold")
                if not th_ok:
                    reasons.append("thermal_unavailable")
                if amb_missing[k]:
                    reasons.append("ambient_missing")
                out_reason[k] = "; ".join(reasons) if reasons else "nominal"

                # Confidence scoring
                conf = 1.0
                for ok in (th_ok, soh_ok, dr_ok):
                    if not ok:
                        conf -= self.cfg.unavailable_modality_penalty
                if th_ok and amb_missing[k]:
                    conf *= self.cfg.missing_ambient_multiplier
                elif th_ok and np.isfinite(th_conf[k]):
                    conf = min(conf, max(0.0, float(th_conf[k]) if not soh_ok else conf))
                if soh_ok and np.isfinite(c_state["soh_width_pct"]):
                    if c_state["soh_width_pct"] > self.cfg.wide_soh_width_pct:
                        conf -= self.cfg.wide_soh_penalty
                conf = float(np.clip(conf, 0.05, 1.0))
                out_conf[k] = round(conf, 3)

                if sev_str != prev_emitted_sev and (sev_str != "normal" or prev_emitted_sev != "normal"):
                    events.append(
                        {
                            "cell_id": cid,
                            "cycle": cyc,
                            "time_s": tk,
                            "severity": sev_str,
                            "reason": out_reason[k],
                            "confidence": out_conf[k],
                            "model_version": self.cfg.model_version,
                            "is_synthetic": bool(is_synthetic),
                        }
                    )
                    prev_emitted_sev = sev_str

            idx = end_idx

        sample_alerts = pd.DataFrame(
            {
                "cell_id": cell_ids,
                "cycle": cycles,
                "time_s": times,
                "alert_severity": out_sev,
                "alert_reason": out_reason,
                "alert_confidence": out_conf,
                "model_version": self.cfg.model_version,
                "is_synthetic": bool(is_synthetic),
            },
            index=thermal_df.index,
        )
        events_df = pd.DataFrame(
            events,
            columns=[
                "cell_id",
                "cycle",
                "time_s",
                "severity",
                "reason",
                "confidence",
                "model_version",
                "is_synthetic",
            ],
        )
        return sample_alerts, events_df
