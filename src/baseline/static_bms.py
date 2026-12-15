
"""Static-threshold BMS baseline for comparison against the advisory pipeline.

This module detects threshold crossings in telemetry.
A threshold crossing does not prove that a physical BMS protection action
actually occurred.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class StaticBMSLimits:
    """Configurable static voltage and temperature thresholds."""

    voltage_min_v: float = 2.5
    voltage_max_v: float = 4.25
    surface_temp_max_c: float = 60.0

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "StaticBMSLimits":
        bms_cfg = cfg.get("baseline_bms", {})

        return cls(
            voltage_min_v=float(bms_cfg.get("voltage_min_v", 2.5)),
            voltage_max_v=float(bms_cfg.get("voltage_max_v", 4.25)),
            surface_temp_max_c=float(
                bms_cfg.get("surface_temp_max_c", 60.0)
            ),
        )


class StaticBMSBaseline:
    """Evaluate cell telemetry against fixed static thresholds."""

    REQUIRED_COLUMNS = {
        "voltage_v",
        "surface_temp_c",
    }

    def __init__(
        self,
        limits: StaticBMSLimits | None = None,
    ) -> None:
        self.limits = limits or StaticBMSLimits()

    def evaluate_samples(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return sample-level threshold-crossing flags.

        Missing or non-finite measurements are marked unavailable.
        Compatibility trip columns are retained for existing consumers.
        """

        missing_columns = self.REQUIRED_COLUMNS - set(df.columns)

        if missing_columns:
            raise ValueError(
                "Missing required columns: "
                + ", ".join(sorted(missing_columns))
            )

        out = pd.DataFrame(index=df.index)

        voltage = pd.to_numeric(
            df["voltage_v"],
            errors="coerce",
        )

        temperature = pd.to_numeric(
            df["surface_temp_c"],
            errors="coerce",
        )

        voltage_valid = np.isfinite(voltage)
        temperature_valid = np.isfinite(temperature)

        # Detect static threshold crossings.
        out["threshold_under_voltage"] = (
            voltage_valid
            & (voltage < self.limits.voltage_min_v)
        )

        out["threshold_over_voltage"] = (
            voltage_valid
            & (voltage > self.limits.voltage_max_v)
        )

        out["threshold_over_temp"] = (
            temperature_valid
            & (temperature > self.limits.surface_temp_max_c)
        )

        out["any_threshold_crossing"] = (
            out["threshold_under_voltage"]
            | out["threshold_over_voltage"]
            | out["threshold_over_temp"]
        )

        # Backward compatibility with replay.py and Phase 6.
        # These are threshold crossings, not confirmed hardware trips.
        out["trip_under_voltage"] = out["threshold_under_voltage"]
        out["trip_over_voltage"] = out["threshold_over_voltage"]
        out["trip_over_temp"] = out["threshold_over_temp"]

        out["any_trip"] = out["any_threshold_crossing"]

        # A missing required measurement prevents confirmation of normal.
        unavailable_mask = ~(
            voltage_valid & temperature_valid
        )

        # Preserve the original status values expected by existing tests.
        out["baseline_status"] = np.select(
            [
                out["any_threshold_crossing"],
                unavailable_mask,
            ],
            [
                "trip",
                "unavailable",
            ],
            default="normal",
        )

        return out

    def summarize_cells(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Summarize static threshold crossings for each cell."""

        required_columns = {
            "cell_id",
            "cycle",
            "time_s",
            "step_type",
        }

        missing_columns = required_columns - set(df.columns)

        if missing_columns:
            raise ValueError(
                "Missing required columns: "
                + ", ".join(sorted(missing_columns))
            )

        evaluated = self.evaluate_samples(df)

        combined = pd.concat(
            [
                df[
                    [
                        "cell_id",
                        "cycle",
                        "time_s",
                        "step_type",
                    ]
                ],
                evaluated,
            ],
            axis=1,
        )

        rows: list[dict[str, Any]] = []

        for cell_id, group in combined.groupby(
            "cell_id",
            sort=False,
        ):
            crossings = group[
                group["any_threshold_crossing"]
            ]

            under_voltage = group[
                group["threshold_under_voltage"]
            ]

            over_voltage = group[
                group["threshold_over_voltage"]
            ]

            over_temperature = group[
                group["threshold_over_temp"]
            ]

            first_crossing = (
                crossings.iloc[0]
                if not crossings.empty
                else None
            )

            first_uv = (
                under_voltage.iloc[0]
                if not under_voltage.empty
                else None
            )

            first_ov = (
                over_voltage.iloc[0]
                if not over_voltage.empty
                else None
            )

            first_ot = (
                over_temperature.iloc[0]
                if not over_temperature.empty
                else None
            )

            rows.append(
                {
                    "cell_id": cell_id,
                    "total_samples": int(len(group)),

                    "total_threshold_crossing_samples": int(
                        len(crossings)
                    ),

                    "under_voltage_samples": int(
                        len(under_voltage)
                    ),

                    "over_voltage_samples": int(
                        len(over_voltage)
                    ),

                    "over_temp_samples": int(
                        len(over_temperature)
                    ),

                    "unavailable_samples": int(
                        (
                            group["baseline_status"]
                            == "unavailable"
                        ).sum()
                    ),

                    "first_threshold_crossing_cycle": (
                        int(first_crossing["cycle"])
                        if first_crossing is not None
                        else None
                    ),

                    "first_threshold_crossing_time_s": (
                        float(first_crossing["time_s"])
                        if first_crossing is not None
                        else None
                    ),

                    "first_under_voltage_cycle": (
                        int(first_uv["cycle"])
                        if first_uv is not None
                        else None
                    ),

                    "first_under_voltage_time_s": (
                        float(first_uv["time_s"])
                        if first_uv is not None
                        else None
                    ),

                    "first_over_voltage_cycle": (
                        int(first_ov["cycle"])
                        if first_ov is not None
                        else None
                    ),

                    "first_over_voltage_time_s": (
                        float(first_ov["time_s"])
                        if first_ov is not None
                        else None
                    ),

                    "first_over_temp_cycle": (
                        int(first_ot["cycle"])
                        if first_ot is not None
                        else None
                    ),

                    "first_over_temp_time_s": (
                        float(first_ot["time_s"])
                        if first_ot is not None
                        else None
                    ),
                }
            )

        return pd.DataFrame(rows)
