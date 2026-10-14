"""JSONL run registry on D: (aggregate numbers only in git)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_REGISTRY = Path(r"D:/contextvoice-data/analytics/bench/results.jsonl")
RUN_SCHEMA = "contextvoice.bench.run.v1"


def config_hash(config: dict) -> str:
    return hashlib.sha256(
        json.dumps(config, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def git_sha(repo: Path | None = None) -> str | None:
    root = repo or Path(__file__).resolve().parents[3]
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def append_run(
    record: dict,
    *,
    registry: Path = DEFAULT_REGISTRY,
) -> dict:
    registry = Path(registry).resolve()
    if registry.drive.lower() != "d:":
        raise ValueError("bench run registry must live on D:")
    registry.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "schema": RUN_SCHEMA,
        "run_id": record.get("run_id") or uuid.uuid4().hex,
        "timestamp": record.get("timestamp") or datetime.now(UTC).isoformat(),
        "git_sha": record.get("git_sha") or git_sha(),
        "config_hash": record.get("config_hash") or config_hash(record.get("config", {})),
        **{k: v for k, v in record.items() if k not in {"run_id", "timestamp", "git_sha", "config_hash"}},
    }
    with registry.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return row


def read_runs(*, registry: Path = DEFAULT_REGISTRY) -> list[dict]:
    registry = Path(registry)
    if not registry.exists():
        return []
    rows = []
    for line in registry.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def find_run(run_id: str, *, registry: Path = DEFAULT_REGISTRY) -> dict | None:
    for row in read_runs(registry=registry):
        if row.get("run_id") == run_id:
            return row
    return None
