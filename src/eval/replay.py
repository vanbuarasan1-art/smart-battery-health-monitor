"""One-command LOCO cell replay comparing advisory alerts against static-threshold BMS."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.alerts.engine import AlertConfig, AlertEngine
from src.baseline.static_bms import StaticBMSBaseline, StaticBMSLimits
from src.config import load_config, resolve_path
from src.eval.fault_injector import SyntheticFaultSpec, inject_thermal_fault
from src.eval.splits import validate_no_cell_overlap
from src.features.cycle_features import FEATURE_COLUMNS, extract_cycle_features
from src.features.streaming_features import extract_streaming_features
from src.models.drift import DriftConfig, DriftDetector
from src.models.soh import RidgeSoHEstimator
from src.models.thermal import ThermalConfig, ThermalResidualModel


def replay_cell(
    cell_id: str,
    fault_type: str | None = None,
    fault_severity: str = "medium",
    fault_cycle: int = 11,
    window_cycles: tuple[int, int] | None = None,
    base_cfg_path: str | Path = "configs/base.yaml",
    features_cfg_path: str | Path = "configs/features.yaml",
    models_cfg_path: str | Path = "configs/models.yaml",
    alerts_cfg_path: str | Path = "configs/alerts.yaml",
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Replay one held-out cell end-to-end using models trained strictly on other cells."""
    base_cfg = load_config(base_cfg_path)
    feat_cfg = load_config(features_cfg_path)
    models_cfg = load_config(models_cfg_path)
    alerts_cfg = load_config(alerts_cfg_path)

    processed_dir = resolve_path(base_cfg["paths"]["processed_dir"])
    samples_all = pd.read_parquet(processed_dir / "nasa_pcoe_samples.parquet")
    cycles_all = pd.read_parquet(processed_dir / "nasa_pcoe_cycles.parquet")

    if cell_id not in set(samples_all["cell_id"].astype(str)):
        raise ValueError(f"Unknown cell_id '{cell_id}'. Available: {sorted(samples_all['cell_id'].unique())}")

    train_samples = samples_all[samples_all["cell_id"] != cell_id].copy()
    target_samples = samples_all[samples_all["cell_id"] == cell_id].copy().reset_index(drop=True)
    validate_no_cell_overlap(train_samples, target_samples)

    is_synthetic = fault_type is not None
    if is_synthetic:
        # Default 6-cycle replay window starting 1 cycle before fault_cycle for EMA warmup
        lo_c, hi_c = window_cycles or (max(2, fault_cycle - 1), fault_cycle + 4)
        target_samples = target_samples[target_samples["cycle"].between(lo_c, hi_c)].copy().reset_index(drop=True)
        cyc_rows = target_samples[target_samples["cycle"] == fault_cycle]
        if cyc_rows.empty:
            raise ValueError(f"Fault cycle {fault_cycle} not present for {cell_id} in window {lo_c}..{hi_c}")
        start_t = float(cyc_rows["time_s"].iloc[0])

        fi = models_cfg.get("fault_injection", {})
        mag_map = {
            "added_heating": fi.get("added_heating_w", {}),
            "raised_resistance": fi.get("raised_resistance_ohm", {}),
            "reduced_cooling": fi.get("reduced_cooling_frac", {}),
        }
        if fault_type not in mag_map or fault_severity not in mag_map[fault_type]:
            raise ValueError(f"Invalid fault_type={fault_type} or severity={fault_severity}")

        spec = SyntheticFaultSpec(
            fault_type=fault_type,
            severity=fault_severity,
            magnitude=float(mag_map[fault_type][fault_severity]),
            start_time_s=start_t,
            ramp_duration_s=float(fi.get("ramp_duration_s", 1800.0)),
            thermal_capacitance_j_per_k=float(fi.get("thermal_capacitance_j_per_k", 45.0)),
            cooling_time_constant_s=float(fi.get("cooling_time_constant_s", 900.0)),
        )
        target_samples = inject_thermal_fault(target_samples, spec)
    elif window_cycles is not None:
        target_samples = target_samples[
            target_samples["cycle"].between(window_cycles[0], window_cycles[1])
        ].copy().reset_index(drop=True)

    # 1. Cycle features (use precomputed Phase 2 features for training cells; extract fresh for target)
    pre_feats_path = processed_dir / "phase2_cycle_features.parquet"
    if pre_feats_path.exists():
        feats_pre = pd.read_parquet(pre_feats_path)
        train_feats = feats_pre[feats_pre["cell_id"] != cell_id].copy()
    else:
        train_feats = extract_cycle_features(train_samples, feat_cfg)
    target_feats = extract_cycle_features(target_samples, feat_cfg)

    dis_labels = cycles_all[
        (cycles_all["step_type"] == "discharge") & cycles_all["soh_pct"].notna()
    ][["cell_id", "cycle", "soh_pct", "ambient_temp_c"]]

    train_soh_df = train_feats.merge(dis_labels, on=["cell_id", "cycle"], how="inner")
    target_amb = (
        target_samples.groupby("cycle", as_index=False)["ambient_temp_c"].median()
    )
    target_drift_in = target_feats.merge(target_amb, on="cycle", how="left")

    # 2. Fit SoH & Drift models strictly on training cells
    soh_cfg = models_cfg.get("soh", {})
    soh_model = RidgeSoHEstimator(
        alphas=soh_cfg.get("ridge", {}).get("alphas"),
        feature_cols=FEATURE_COLUMNS,
        conformal_alpha=float(soh_cfg.get("conformal_alpha", 0.10)),
    ).fit(train_soh_df, target_col=soh_cfg.get("target_col", "soh_pct"))
    soh_preds = soh_model.predict(target_feats)
    soh_preds = soh_preds.merge(
        dis_labels[dis_labels["cell_id"] == cell_id][["cycle", "soh_pct"]],
        on="cycle",
        how="left",
    )

    drift_model = DriftDetector(DriftConfig.from_config(models_cfg)).fit(
        train_soh_df.drop(columns=["soh_pct"])
    )
    drift_scores = drift_model.score(target_drift_in)

    # 3. Fit Thermal model strictly on healthy training cell cycles
    tcfg = ThermalConfig.from_config(models_cfg, feat_cfg)
    healthy_pairs = set(
        zip(
            dis_labels.loc[
                (dis_labels["cell_id"] != cell_id)
                & (dis_labels["cycle"] >= 2)
                & (dis_labels["cycle"] <= tcfg.healthy_max_cycle)
                & (dis_labels["soh_pct"] >= tcfg.healthy_min_soh_pct),
                "cell_id",
            ].astype(str),
            dis_labels.loc[
                (dis_labels["cell_id"] != cell_id)
                & (dis_labels["cycle"] >= 2)
                & (dis_labels["cycle"] <= tcfg.healthy_max_cycle)
                & (dis_labels["soh_pct"] >= tcfg.healthy_min_soh_pct),
                "cycle",
            ].astype(int),
        )
    )
    tr_h_mask = [
        (str(cid), int(cyc)) in healthy_pairs
        for cid, cyc in zip(train_samples["cell_id"], train_samples["cycle"])
    ]
    train_healthy_samples = train_samples.loc[tr_h_mask].copy().reset_index(drop=True)
    thermal_model = ThermalResidualModel(tcfg, feat_cfg).fit(train_healthy_samples)

    target_stream_feats = extract_streaming_features(target_samples, feat_cfg)
    thermal_scores = thermal_model.score(target_samples, streaming_feats=target_stream_feats)
    thermal_scores["step_type"] = target_samples["step_type"].to_numpy()

    # 4. Evaluate Static BMS Baseline & Advisory Alert Engine side by side
    bms_limits = StaticBMSLimits.from_config(base_cfg)
    baseline_eval = StaticBMSBaseline(bms_limits).evaluate_samples(target_samples)

    alert_engine = AlertEngine(AlertConfig.from_config(alerts_cfg))
    sample_alerts, alert_events = alert_engine.evaluate(
        thermal_df=thermal_scores,
        soh_df=soh_preds,
        drift_df=drift_scores,
        is_synthetic=is_synthetic,
    )

    replay_df = pd.concat(
        [
            target_samples[
                [
                    "cell_id",
                    "cycle",
                    "time_s",
                    "voltage_v",
                    "current_a",
                    "surface_temp_c",
                    "ambient_temp_c",
                    "step_type",
                    "is_valid_sample",
                ]
            ],
            thermal_scores[
                [
                    "thermal_status",
                    "ambient_missing",
                    "thermal_confidence",
                    "expected_temp_c",
                    "thermal_residual_c",
                    "thermal_residual_smooth_c",
                    "thermal_ror_c_per_min",
                    "thermal_severity",
                ]
            ],
            baseline_eval[
                [
                    "trip_under_voltage",
                    "trip_over_voltage",
                    "trip_over_temp",
                    "any_trip",
                    "baseline_status",
                ]
            ],
            sample_alerts[
                ["alert_severity", "alert_reason", "alert_confidence", "model_version", "is_synthetic"]
            ],
        ],
        axis=1,
    )

    # 5. Summary comparison
    def _first_match(mask: pd.Series) -> dict[str, Any] | None:
        sub = replay_df[mask]
        if sub.empty:
            return None
        r = sub.iloc[0]
        return {"cycle": int(r["cycle"]), "time_s": float(r["time_s"]), "reason": str(r["alert_reason"])}

    adv_watch = _first_match(replay_df["alert_severity"].isin(["watch", "warning", "critical"]))
    adv_warn = _first_match(replay_df["alert_severity"].isin(["warning", "critical"]))
    adv_crit = _first_match(replay_df["alert_severity"] == "critical")
    bms_any = _first_match(replay_df["any_trip"])
    bms_ot = _first_match(replay_df["trip_over_temp"])
    bms_uv = _first_match(replay_df["trip_under_voltage"])

    soh_80_rows = soh_preds[soh_preds["soh_pct"].notna() & (soh_preds["soh_pct"] <= 80.0)]
    first_80_cyc = int(soh_80_rows["cycle"].iloc[0]) if not soh_80_rows.empty else None

    ot_lead_min = (
        round((bms_ot["time_s"] - adv_warn["time_s"]) / 60.0, 2)
        if (bms_ot is not None and adv_warn is not None)
        else None
    )
    soh_lead_cycles = (
        (first_80_cyc - adv_warn["cycle"])
        if (first_80_cyc is not None and adv_warn is not None)
        else None
    )

    summary = {
        "cell_id": cell_id,
        "is_synthetic": is_synthetic,
        "fault_type": fault_type,
        "fault_severity": fault_severity if is_synthetic else None,
        "n_samples": int(len(replay_df)),
        "n_cycles": int(replay_df["cycle"].nunique()),
        "first_80pct_soh_cycle": first_80_cyc,
        "advisory_first_watch": adv_watch,
        "advisory_first_warning": adv_warn,
        "advisory_first_critical": adv_crit,
        "baseline_first_any_trip": bms_any,
        "baseline_first_under_voltage": bms_uv,
        "baseline_first_over_temp": bms_ot,
        "lead_over_static_overtemp_min": ot_lead_min,
        "lead_before_80pct_soh_cycles": soh_lead_cycles,
        "n_alert_transitions": int(len(alert_events)),
        "n_unavailable_samples": int((replay_df["alert_severity"] == "unavailable").sum()),
    }

    if save_outputs:
        tag = f"{cell_id}_synthetic_{fault_type}_{fault_severity}" if is_synthetic else cell_id
        replay_df.to_parquet(processed_dir / f"replay_{tag}.parquet", index=False)
        alert_events.to_parquet(processed_dir / f"replay_{tag}_events.parquet", index=False)
        soh_preds.to_parquet(processed_dir / f"replay_{tag}_soh.parquet", index=False)
        drift_scores.to_parquet(processed_dir / f"replay_{tag}_drift.parquet", index=False)

    return {
        "summary": summary,
        "replay_df": replay_df,
        "alert_events": alert_events,
        "soh_preds": soh_preds,
        "drift_scores": drift_scores,
    }


def _print_summary(summary: dict[str, Any]) -> None:
    mode = (
        f"SYNTHETIC FAULT ({summary['fault_type']} / {summary['fault_severity']})"
        if summary["is_synthetic"]
        else "REAL OBSERVATION (UNMODIFIED)"
    )
    print(f"=== Replay Summary: {summary['cell_id']} [{mode}] ===")
    print(f"Samples: {summary['n_samples']:,} | Cycles: {summary['n_cycles']} | Unavailable samples: {summary['n_unavailable_samples']}")
    print(f"80% SoH crossing cycle: {summary['first_80pct_soh_cycle']}")
    print(f"Advisory first Watch:    {summary['advisory_first_watch']}")
    print(f"Advisory first Warning:  {summary['advisory_first_warning']}")
    print(f"Advisory first Critical: {summary['advisory_first_critical']}")
    print(f"Baseline first Any Trip: {summary['baseline_first_any_trip']}")
    print(f"Baseline first OverTemp: {summary['baseline_first_over_temp']}")
    print(f"Lead over Static 60C (min):  {summary['lead_over_static_overtemp_min']}")
    print(f"Lead before 80% SoH (cyc):   {summary['lead_before_80pct_soh_cycles']}")
    print(f"Alert state transitions:     {summary['n_alert_transitions']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a cell and compare advisory alerts with static BMS baseline.")
    parser.add_argument("--cell", default="B0005", help="Cell ID to replay (e.g., B0005, B0006, B0007, B0018)")
    parser.add_argument("--all-cells", action="store_true", help="Replay all cells sequentially")
    parser.add_argument("--fault", choices=["added_heating", "raised_resistance", "reduced_cooling"], default=None)
    parser.add_argument("--severity", choices=["small", "medium", "large"], default="medium")
    parser.add_argument("--fault-cycle", type=int, default=11)
    args = parser.parse_args()

    cells = ["B0005", "B0006", "B0007", "B0018"] if args.all_cells else [args.cell]
    for cid in cells:
        res = replay_cell(
            cell_id=cid,
            fault_type=args.fault,
            fault_severity=args.severity,
            fault_cycle=args.fault_cycle,
        )
        _print_summary(res["summary"])
        print()


if __name__ == "__main__":
    main()
