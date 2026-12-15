"""Cell-grouped cross-validation and Leave-One-Cell-Out (LOCO) splitters."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd


def leave_one_cell_out_splits(
    df: pd.DataFrame, cell_col: str = "cell_id"
) -> Iterator[tuple[np.ndarray, np.ndarray, str]]:
    """Yield (train_indices, test_indices, held_out_cell) strictly grouped by cell."""
    cells = list(dict.fromkeys(df[cell_col].astype(str).tolist()))
    if len(cells) < 2:
        raise ValueError("LOCO evaluation requires at least 2 distinct cells.")

    cell_series = df[cell_col].astype(str).to_numpy()
    all_idx = np.arange(len(df))
    for held_out in cells:
        test_mask = cell_series == held_out
        train_idx = all_idx[~test_mask]
        test_idx = all_idx[test_mask]
        yield train_idx, test_idx, held_out


def validate_no_cell_overlap(
    train_df: pd.DataFrame, test_df: pd.DataFrame, cell_col: str = "cell_id"
) -> None:
    """Raise AssertionError if any cell appears in both train and test sets."""
    train_cells = set(train_df[cell_col].astype(str))
    test_cells = set(test_df[cell_col].astype(str))
    overlap = train_cells & test_cells
    if overlap:
        raise AssertionError(f"Cell leakage detected between train and test: {sorted(overlap)}")
