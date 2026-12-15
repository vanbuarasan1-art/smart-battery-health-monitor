"""Configuration loading utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path = "configs/base.yaml") -> dict[str, Any]:
    """Load a YAML configuration file and resolve relative paths against the repo root."""
    path = Path(config_path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return cfg


def resolve_path(path_value: str | Path, base_dir: Path = REPO_ROOT) -> Path:
    """Resolve a path relative to `base_dir` if it is not already absolute."""
    p = Path(path_value)
    return p if p.is_absolute() else (base_dir / p)
