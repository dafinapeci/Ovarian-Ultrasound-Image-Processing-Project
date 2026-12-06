"""Load configs/config.yaml and resolve all paths to absolute ``pathlib.Path`` objects."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"


def _abs(p: str) -> Path:
    p = Path(p).expanduser()
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: str | Path = DEFAULT_CONFIG, class_set: str = "classes") -> dict[str, Any]:
    """Read the YAML config.

    ``class_set`` selects which class list becomes the active one: ``"classes"`` (the
    project data) or ``"kaggle_audit_classes"`` (the full Kaggle set, for the audit only).
    Relative paths are interpreted relative to the project root, so scripts work no matter
    which folder they are launched from.
    """
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["paths"] = {k: _abs(v) for k, v in cfg["paths"].items()}
    cfg["sources"] = {k: _abs(v) for k, v in cfg["sources"].items()}
    cfg["active_classes"] = cfg[class_set]
    cfg["class_names"] = [c["name"] for c in cfg["active_classes"]]
    return cfg


def image_path(cfg: dict[str, Any], rel_path: str) -> Path:
    """Map an inventory path 'source/folder/file.jpg' to the absolute file on disk."""
    source, rest = rel_path.split("/", 1)
    return cfg["sources"][source] / rest
