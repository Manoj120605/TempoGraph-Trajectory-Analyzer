"""Shared runtime helpers for config, paths, and artifact persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent
DEFAULT_CONFIG_PATH = PACKAGE_ROOT / "config.yaml"


def _looks_like_path(key: str, value: str) -> bool:
    path_keys = ("_dir", "_path", "_file")
    path_starts = ("data/", "checkpoints/", "feedback/", "artifacts/", "simulation/", "rag_store/")
    return key.endswith(path_keys) or value.startswith(path_starts)


def _resolve_paths(obj: Any, base_dir: Path) -> Any:
    if isinstance(obj, dict):
        return {key: _resolve_paths_for_key(key, value, base_dir) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_resolve_paths(item, base_dir) for item in obj]
    return obj


def _resolve_paths_for_key(key: str, value: Any, base_dir: Path) -> Any:
    if isinstance(value, dict):
        return {child_key: _resolve_paths_for_key(child_key, child_value, base_dir) for child_key, child_value in value.items()}
    if isinstance(value, list):
        return [_resolve_paths(item, base_dir) for item in value]
    if isinstance(value, str) and _looks_like_path(key, value):
        path = Path(value)
        return str(path if path.is_absolute() else (base_dir / path).resolve())
    return value


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML config and resolve all project-relative paths."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    path = path.resolve()
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    resolved = _resolve_paths(config, path.parent)
    resolved["_meta"] = {
        "config_path": str(path),
        "package_root": str(PACKAGE_ROOT),
        "project_root": str(PROJECT_ROOT),
    }
    return resolved


def ensure_runtime_layout(config: dict[str, Any]) -> None:
    """Create configured runtime directories and parent folders for file targets."""
    _ensure_from_obj(config)


def _ensure_from_obj(obj: Any, key: str | None = None) -> None:
    if isinstance(obj, dict):
        for child_key, child_value in obj.items():
            _ensure_from_obj(child_value, child_key)
        return
    if isinstance(obj, list):
        for item in obj:
            _ensure_from_obj(item, key)
        return
    if not isinstance(obj, str):
        return

    path = Path(obj)
    if key and key.endswith("_dir"):
        path.mkdir(parents=True, exist_ok=True)
    elif key and (key.endswith("_path") or key.endswith("_file")):
        path.parent.mkdir(parents=True, exist_ok=True)


def write_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def write_text(path: str | Path, content: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
