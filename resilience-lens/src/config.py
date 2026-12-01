"""Configuration loader for Resilience Lens YAML configs."""

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file into a Python dictionary."""
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def load_config(name: str, configs_dir: Path | None = None) -> dict[str, Any]:
    """Load a named YAML config from ``configs/`` (with or without ``.yaml``)."""
    base_dir = configs_dir or CONFIGS_DIR
    filename = name if name.endswith((".yaml", ".yml")) else f"{name}.yaml"
    cfg_path = base_dir / filename
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    return load_yaml(cfg_path)


def resolve_project_path(rel_or_abs: str | Path) -> Path:
    """Resolve a relative path against the project root."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (PROJECT_ROOT / p)
