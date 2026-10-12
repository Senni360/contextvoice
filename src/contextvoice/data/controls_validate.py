"""Cross-check generated assets, metadata and every paired manifest against corpus definitions."""

import json
from collections import Counter
from pathlib import Path

from contextvoice.eval.manifest import load_context, load_manifest, strict_json

from .controls import manifest_row, validate_audio
from .controls_corpus import ABLATIONS, MANIFEST_FIELDS, context_definitions, corpus_specs


def validate_controls(root: Path) -> dict:
    root = Path(root)
    specs = corpus_specs()
    expected = {r["id"]: r for s in specs for c in ("clean", "noise") for r in [manifest_row(s, c)]}
    manifests = {}
    for ablation in ABLATIONS:
        path = root / f"manifest.{ablation}.jsonl"
        load_manifest(path)
        rows = [strict_json(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for row in rows:
            if row.keys() != MANIFEST_FIELDS:
                raise ValueError("controls manifest must have exactly nine fields")
            if row["id"] not in expected or row != {**expected[row["id"]], "context_id": ablation}:
                raise ValueError(f"paired manifest differs from corpus: {ablation}/{row['id']}")
        manifests[ablation] = rows
    if any({r["id"] for r in rows} != set(expected) for rows in manifests.values()):
        raise ValueError("incomplete generated controls corpus")
    if (root / "manifest.jsonl").read_bytes() != (root / "manifest.project.jsonl").read_bytes():
        raise ValueError("default and project manifests differ")
    contexts = context_definitions()
    for ablation, expected_context in contexts.items():
        path = root / "contexts" / f"{ablation}.json"
        load_context(path)
        if strict_json(path.read_text(encoding="utf-8")) != expected_context:
            raise ValueError("context differs from corpus definitions")
    metadata = [
        strict_json(line)
        for line in (root / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if len(metadata) != len(expected) or {r["id"] for r in metadata} != set(expected):
        raise ValueError("metadata ID coverage mismatch")
    specs_by_group = {s.group_id: s for s in specs}
    for meta in metadata:
        if meta["group_id"] not in specs_by_group:
            raise ValueError("unknown group")
        spec = specs_by_group[meta["group_id"]]
        if any(meta[k] != getattr(spec, k) for k in ("family", "category", "domain", "split")):
            raise ValueError("metadata changed template family or split")
        if expected[meta["id"]] != manifest_row(spec, meta["condition"]):
            raise ValueError("metadata condition/group differs from manifest")
        info = validate_audio(root / expected[meta["id"]]["audio"])
        if any(info[k] != meta[k] for k in info):
            raise ValueError("metadata duration/hash/audio format differs from WAV")
    result = {
        "validated_clips": len(expected),
        "validated_paired_rows": sum(map(len, manifests.values())),
        "unique_utterances": len(specs),
        "template_families": len({s.family for s in specs}),
        "duration_s": sum(m["duration_s"] for m in metadata),
        "by_category": dict(Counter(m["category"] for m in metadata)),
        "by_condition": dict(Counter(m["condition"] for m in metadata)),
        "by_split": dict(Counter(m["split"] for m in metadata)),
        "by_voice": dict(Counter(m["speaker"] for m in metadata)),
        "clean_negatives": sum(
            m["category"] != "positive" and m["condition"] == "clean" for m in metadata
        ),
        "bytes_audio": sum((root / r["audio"]).stat().st_size for r in expected.values()),
    }
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    for key in (
        "unique_utterances",
        "duration_s",
        "by_category",
        "by_condition",
        "by_split",
        "by_voice",
        "clean_negatives",
    ):
        if summary[key] != result[key]:
            raise ValueError("summary does not match actual assets")
    return result
