"""Paths and secrets. Big artefacts live under DATA_ROOT, code lives in the repo.

DATA_ROOT is ``CONTEXTVOICE_DATA`` when set (also from ``.env``), otherwise a
per-user data directory; see ``config_paths.default_data_root``.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

from dotenv import load_dotenv

from contextvoice.config_paths import default_data_root, default_repo_main

REPO_MAIN = default_repo_main(Path(__file__))
load_dotenv(os.environ.get("CONTEXTVOICE_ENV", REPO_MAIN / ".env"))

DATA_ROOT = default_data_root()
MODELS_DIR = DATA_ROOT / "models"
DATASETS_DIR = DATA_ROOT / "datasets"
RUNS_DIR = DATA_ROOT / "runs"
LOCKS_DIR = DATA_ROOT / "locks"

# Keep every model download under DATA_ROOT (existing HF_HOME etc. are respected)
os.environ.setdefault("HF_HOME", str(DATA_ROOT / "hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TORCH_HOME", str(DATA_ROOT / "torch_cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(DATA_ROOT / "cache"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(DATA_ROOT / "numba_cache"))

for _d in (MODELS_DIR, DATASETS_DIR, RUNS_DIR, LOCKS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def secret(name: str) -> str | None:
    v = os.environ.get(name, "").strip()
    return v or None


OPENROUTER_BUDGET_USD = float(os.environ.get("OPENROUTER_BUDGET_USD", "20"))
if not math.isfinite(OPENROUTER_BUDGET_USD) or OPENROUTER_BUDGET_USD < 0:
    raise ValueError("OPENROUTER_BUDGET_USD must be finite and nonnegative")
