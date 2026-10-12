"""Immutable bindings between corpus configuration, references, contexts, and WAVs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .synth_assets import json_write, sha256


def verify_frozen(dataset: Path) -> None:
    path = dataset / "fingerprints.json"
    if not path.exists():
        return
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    for relative, expected in snapshot["files"].items():
        target = dataset / relative
        if not target.is_file() or sha256(target) != expected:
            raise ValueError(f"Frozen corpus fingerprint changed: {relative}")


def freeze_dataset(dataset: Path) -> dict:
    """Call after validation; a subsequent freeze verifies rather than changing bindings."""
    if (dataset / "fingerprints.json").exists():
        verify_frozen(dataset)
        return json.loads((dataset / "fingerprints.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (dataset / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    files = {}
    for name in ("manifest.jsonl", "build.json", "provenance.json", "runtime.json"):
        files[name] = sha256(dataset / name)
    bindings = []
    for row in rows:
        context_path = f"contexts/{row['context_id']}.json"
        recipe_path = f"recipes/{row['id']}.json"
        for relative in (context_path, recipe_path, row["audio"]):
            if relative not in files:
                files[relative] = sha256(dataset / relative)
        settings = json.loads((dataset / recipe_path).read_text(encoding="utf-8"))
        if settings["sha256"] != files[row["audio"]]:
            raise ValueError(f"Recipe/audio mismatch while freezing: {row['id']}")
        bindings.append({"id": row["id"], "context_id": row["context_id"],
                         "context_sha256": files[context_path], "audio_sha256": files[row["audio"]],
                         "text_sha256": hashlib.sha256(row["text"].encode()).hexdigest(),
                         "spoken_sha256": hashlib.sha256(row["spoken"].encode()).hexdigest(),
                         "record_sha256": hashlib.sha256(json.dumps(row, sort_keys=True,
                                                                    ensure_ascii=False).encode()).hexdigest()})
    binding_path = dataset / "bindings.jsonl"
    binding_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in bindings),
                            encoding="utf-8")
    files["bindings.jsonl"] = sha256(binding_path)
    snapshot = {"algorithm": "sha256", "utterances": len(rows), "files": files}
    json_write(dataset / "fingerprints.json", snapshot)
    return snapshot
