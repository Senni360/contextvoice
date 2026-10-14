"""Eval-set and method registries shipped under data/bench/."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _read_registry(path: Path, key: str) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    items = data.get(key)
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path}: missing nonempty {key}")
    names = [item.get("name") or item.get("id") for item in items]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: duplicate registry names")
    return items


def default_eval_sets_path() -> Path:
    return ROOT / "data" / "bench" / "eval_sets.json"


def default_methods_path() -> Path:
    return ROOT / "data" / "bench" / "methods.json"


def load_eval_sets(path: str | Path | None = None) -> dict[str, dict]:
    path = Path(path or default_eval_sets_path()).resolve()
    return {item["name"]: item for item in _read_registry(path, "sets")}


def load_methods(path: str | Path | None = None) -> dict[str, dict]:
    path = Path(path or default_methods_path()).resolve()
    return {item["id"]: item for item in _read_registry(path, "methods")}


def resolve_eval_set(name: str, *, registry_path: str | Path | None = None) -> dict:
    sets = load_eval_sets(registry_path)
    if name not in sets:
        raise KeyError(f"unknown eval set {name!r}; known: {sorted(sets)}")
    return sets[name]


def resolve_method(method_id: str, *, registry_path: str | Path | None = None) -> dict:
    methods = load_methods(registry_path)
    if method_id not in methods:
        raise KeyError(f"unknown method {method_id!r}; known: {sorted(methods)}")
    return methods[method_id]
