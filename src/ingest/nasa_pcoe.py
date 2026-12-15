"""NASA PCoE Li-ion battery aging dataset (.mat) loader."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import loadmat

from src.ingest.base import BaseBatteryLoader, LoadedDataset, enforce_common_schema


def _matlab_datevec_to_datetime(vec: np.ndarray) -> datetime:
    """Convert a 6-element MATLAB datevec [Y, M, D, H, Min, S] into a datetime."""
    arr = np.asarray(vec, dtype=float).ravel()
    sec_whole = int(arr[5])
    micros = int(round((arr[5] - sec_whole) * 1_000_000))
    base = datetime(int(arr[0]), int(arr[1]), int(arr[2]), int(arr[3]), int(arr[4]), sec_whole)
    return base + timedelta(microseconds=micros)


class NasaPcoeLoader(BaseBatteryLoader):
    """Loader for NASA Ames PCoE 18650 `.mat` aging files (e.g., B0005, B0006, B0007, B0018)."""

    dataset_name = "nasa_pcoe"

    def __init__(
        self,
        rated_capacity_ah: float = 2.0,
        include_step_types: tuple[str, ...] = ("charge", "discharge"),
    ) -> None:
        self.rated_capacity_ah = float(rated_capacity_ah)
        self.include_step_types = tuple(include_step_types)

    def load_cell(self, source: Path) -> LoadedDataset:
        """Load one `.mat` cell file into common sample schema + cycle metadata."""
        source = Path(source)
        cell_id = source.stem
        mat = loadmat(str(source))
        if cell_id not in mat:
            keys = [k for k in mat.keys() if not k.startswith("__")]
            if not keys:
                raise ValueError(f"No battery struct found in {source}")
            cell_id = keys[0]

        cycles_arr = mat[cell_id][0, 0]["cycle"][0]

        sample_frames: list[pd.DataFrame] = []
        meta_rows: list[dict[str, Any]] = []

        cell_t0: datetime | None = None
        op_cycle = 1

        for raw_idx, entry in enumerate(cycles_arr):
            step_type = str(entry["type"][0]).strip().lower()
            if step_type not in self.include_step_types:
                continue

            start_dt = _matlab_datevec_to_datetime(entry["time"])
            if cell_t0 is None:
                cell_t0 = start_dt
            offset_s = (start_dt - cell_t0).total_seconds()

            amb_arr = np.asarray(entry["ambient_temperature"], dtype=float).ravel()
            ambient_c = float(amb_arr[0]) if amb_arr.size > 0 else np.nan

            data_struct = entry["data"][0, 0]
            rel_time_s = np.asarray(data_struct["Time"], dtype=float).ravel()
            n_samples = int(rel_time_s.size)
            if n_samples == 0:
                continue

            time_s = offset_s + rel_time_s
            voltage_v = np.asarray(data_struct["Voltage_measured"], dtype=float).ravel()
            current_a = np.asarray(data_struct["Current_measured"], dtype=float).ravel()
            surface_temp_c = np.asarray(data_struct["Temperature_measured"], dtype=float).ravel()

            capacity_ah = np.nan
            if "Capacity" in data_struct.dtype.names:
                cap_arr = np.asarray(data_struct["Capacity"], dtype=float).ravel()
                if cap_arr.size > 0:
                    capacity_ah = float(cap_arr[0])

            dt = np.diff(rel_time_s)
            dt_pos = dt[np.isfinite(dt) & (dt > 0)]
            dt_med = float(np.median(dt_pos)) if dt_pos.size > 0 else np.nan

            sample_frames.append(
                pd.DataFrame(
                    {
                        "cell_id": cell_id,
                        "cycle": op_cycle,
                        "time_s": time_s,
                        "voltage_v": voltage_v,
                        "current_a": current_a,
                        "surface_temp_c": surface_temp_c,
                        "ambient_temp_c": np.full(n_samples, ambient_c, dtype=float),
                        "step_type": step_type,
                    }
                )
            )

            meta_rows.append(
                {
                    "cell_id": cell_id,
                    "cycle": op_cycle,
                    "raw_cycle_idx": raw_idx,
                    "step_type": step_type,
                    "start_time_iso": start_dt.isoformat(),
                    "ambient_temp_c": ambient_c,
                    "capacity_ah": capacity_ah,
                    "rated_capacity_ah": self.rated_capacity_ah,
                    "soh_pct": (100.0 * capacity_ah / self.rated_capacity_ah)
                    if np.isfinite(capacity_ah)
                    else np.nan,
                    "n_samples": n_samples,
                    "duration_s": float(rel_time_s[-1] - rel_time_s[0]) if n_samples > 1 else 0.0,
                    "dt_median_s": dt_med,
                    "dt_min_s": float(np.min(dt_pos)) if dt_pos.size > 0 else np.nan,
                    "dt_max_s": float(np.max(dt_pos)) if dt_pos.size > 0 else np.nan,
                    "dt_p95_s": float(np.percentile(dt_pos, 95)) if dt_pos.size > 0 else np.nan,
                    "nominal_hz": (1.0 / dt_med) if (np.isfinite(dt_med) and dt_med > 0) else np.nan,
                }
            )

            if step_type == "discharge":
                op_cycle += 1

        samples_df = (
            enforce_common_schema(pd.concat(sample_frames, ignore_index=True))
            if sample_frames
            else enforce_common_schema(pd.DataFrame(columns=[
                "cell_id", "cycle", "time_s", "voltage_v", "current_a",
                "surface_temp_c", "ambient_temp_c", "step_type",
            ]))
        )
        meta_df = pd.DataFrame(meta_rows)
        return LoadedDataset(
            dataset_name=self.dataset_name,
            samples=samples_df,
            cycle_metadata=meta_df,
        )

    def load_all(self, raw_dir: Path) -> LoadedDataset:
        """Load and concatenate all `.mat` cell files in `raw_dir` sorted by filename."""
        raw_dir = Path(raw_dir)
        mat_files = sorted(raw_dir.glob("*.mat"))
        if not mat_files:
            raise FileNotFoundError(f"No .mat files found in {raw_dir}")

        all_samples: list[pd.DataFrame] = []
        all_meta: list[pd.DataFrame] = []
        for mat_path in mat_files:
            ds = self.load_cell(mat_path)
            all_samples.append(ds.samples)
            all_meta.append(ds.cycle_metadata)

        return LoadedDataset(
            dataset_name=self.dataset_name,
            samples=enforce_common_schema(pd.concat(all_samples, ignore_index=True)),
            cycle_metadata=pd.concat(all_meta, ignore_index=True),
        )
