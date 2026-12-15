"""Generic dataset loader interfaces and common battery time-series schema."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

COMMON_SCHEMA_COLUMNS: list[str] = [
    "cell_id",
    "cycle",
    "time_s",
    "voltage_v",
    "current_a",
    "surface_temp_c",
    "ambient_temp_c",
    "step_type",
]


@dataclass
class LoadedDataset:
    """Container returned by all battery dataset loaders."""

    dataset_name: str
    samples: pd.DataFrame
    cycle_metadata: pd.DataFrame


def enforce_common_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Verify required columns exist and return DataFrame ordered to the common schema."""
    missing_cols = [c for c in COMMON_SCHEMA_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"DataFrame missing required common schema columns: {missing_cols}")

    extra_cols = [c for c in df.columns if c not in COMMON_SCHEMA_COLUMNS]
    ordered = df[COMMON_SCHEMA_COLUMNS + extra_cols].copy()

    ordered["cell_id"] = ordered["cell_id"].astype(str)
    ordered["cycle"] = ordered["cycle"].astype("int64")
    for col in ("time_s", "voltage_v", "current_a", "surface_temp_c", "ambient_temp_c"):
        ordered[col] = pd.to_numeric(ordered[col], errors="coerce").astype("float64")
    ordered["step_type"] = ordered["step_type"].astype(str)
    return ordered


class BaseBatteryLoader(ABC):
    """Abstract interface for battery cycling dataset loaders (NASA PCoE, Severson, bench)."""

    dataset_name: str = "base"

    @abstractmethod
    def load_cell(self, source: Path) -> LoadedDataset:
        """Load a single cell file into the common schema."""

    @abstractmethod
    def load_all(self, raw_dir: Path) -> LoadedDataset:
        """Load all supported cell files in `raw_dir` into a unified `LoadedDataset`."""
