"""Immutable cohorts and DEV-only selection for the Torch turbo trie experiment."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from trie_turbo_download import CHECKPOINT, ROOT, caches, manifest, sha256

RUN = ROOT / "runs/trie-turbo"
PROTOCOL = RUN / "protocol.json"
STRENGTHS = [0.0, 0.5, 1.0, 2.0]
SEED = 20261012


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_rows(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def canonical(text):
    return re.sub(r"[^\w]", "", text.casefold())


def balanced(rows, count):
    """Round-robin repo/voice strata, with seeded hash ordering, independent of outcomes."""
    groups = defaultdict(list)
    key = lambda row: hashlib.sha256(f"{SEED}:{row['id']}".encode()).hexdigest()
    for row in sorted(rows, key=key):
        groups[(row["context_id"], row.get("speaker", ""))].append(row)
    result = []
    while len(result) < min(count, len(rows)):
        for group in sorted(groups):
            if groups[group] and len(result) < count:
                result.append(groups[group].pop(0))
    return result


def no_pilot(rows, base, pilot, pilot_base):
    ids = {row["id"] for row in pilot}
    texts = {
        canonical(row[field]) for row in pilot for field in ("text", "spoken") if row.get(field)
    }
    hashes = {sha256(pilot_base / row["audio"]) for row in pilot}
    retained, excluded = [], []
    for row in rows:
        reasons = []
        if row["id"] in ids:
            reasons.append("id")
        if any(canonical(row.get(field, "")) in texts for field in ("text", "spoken")):
            reasons.append("written_or_spoken")
        if sha256(base / row["audio"]) in hashes:
            reasons.append("audio_sha256")
        (excluded if reasons else retained).append(
            {"id": row["id"], "reasons": reasons} if reasons else row
        )
    return retained, excluded


def freeze_row(row, base, cohort, tokenizer):
    from contextvoice.types import ContextBundle, Term

    context_path = (base / "contexts" / f"{row['context_id']}.json").resolve()
    if not context_path.is_relative_to((base / "contexts").resolve()):
        raise ValueError("context traversal")
    raw = read_json(context_path)
    ctx = ContextBundle(terms=[Term(**term) for term in raw["terms"]])
    terms = ctx.top_terms(64)
    encodings = []
    for term in terms:
        variants = [tokenizer.encode(term.text.strip()), tokenizer.encode(" " + term.text.strip())]
        if any(not ids or any(token >= tokenizer.eot for token in ids) for ids in variants):
            raise ValueError("context term cannot be completely encoded as text BPE")
        encodings.append({"text": term.text, "variants": variants})
    return {
        **row,
        "cohort": cohort,
        "audio_path": str((base / row["audio"]).resolve()),
        "audio_sha256": sha256(base / row["audio"]),
        "context": raw,
        "context_path": str(context_path),
        "context_sha256": sha256(context_path),
        "top64_complete_bpe": encodings,
    }


def prepare():
    if PROTOCOL.exists():
        raise ValueError("protocol already frozen; refusing to overwrite")
    caches()
    from whisper import decoding
    from whisper.tokenizer import get_tokenizer

    tokenizer = get_tokenizer(True, num_languages=100, language="en", task="transcribe")
    pilot_path = ROOT / "datasets/synth-coding-pilot/manifest.jsonl"
    pilot = read_rows(pilot_path)
    if len(pilot) != 30:
        raise ValueError("expected all 30 pilot records")
    markers = {}
    for name, filename in {
        "dev": "coding-dev64-acoustic-ready.json",
        "test": "coding-heldout171-acoustic-ready.json",
        "controls": "controls-dev-acoustic-ready.json",
    }.items():
        marker_path = ROOT / "runs/baselines-real" / filename
        marker = read_json(marker_path)
        path = Path(marker["manifest"])
        if marker.get("manifest_sha256") and sha256(path) != marker["manifest_sha256"]:
            raise ValueError("readiness manifest changed")
        markers[name] = (path, read_rows(path), sha256(marker_path))
    dev_path, dev_rows, _ = markers["dev"]
    if len(dev_rows) != 64 or any(row["split"] != "dev" for row in dev_rows):
        raise ValueError("expected coding DEV64 readiness cohort")
    dev, excluded = no_pilot(dev_rows, dev_path.parent, pilot, pilot_path.parent)
    test_path, test_rows, _ = markers["test"]
    if len(test_rows) != 171 or any(row["split"] != "test" for row in test_rows):
        raise ValueError("expected TEST171 readiness cohort")
    test, excluded_test = no_pilot(test_rows, test_path.parent, pilot, pilot_path.parent)
    control_path, controls, _ = markers["controls"]
    negatives = [row for row in controls if row["split"] == "dev" and not row["target_terms"]]
    if len(negatives) != 46:
        raise ValueError(f"expected 46 negative DEV controls, found {len(negatives)}")
    # Readiness identifies CT2, not actual TorchWhisper ASR. Never reuse those transcripts.
    bounded_controls = balanced(negatives, 12)
    url, checkpoint_sha = manifest()
    output = {
        "created_at": datetime.now(UTC).isoformat(),
        "seed": SEED,
        "backend": "openai-whisper PyTorch large-v3-turbo",
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": checkpoint_sha,
        "official_url": url,
        "dependencies": {
            name: importlib.metadata.version(name)
            for name in ("openai-whisper", "torch", "numpy", "tiktoken", "soundfile")
        },
        "decoding_source_sha256": sha256(inspect.getfile(decoding)),
        "trie_source_sha256": sha256(
            Path(__file__).parents[1] / "src/contextvoice/decoder/bias.py"
        ),
        "tokenizer": {
            "name": tokenizer.encoding.name,
            "eot": tokenizer.eot,
            "num_languages": 100,
            "language": "en",
            "task": "transcribe",
        },
        "options": {
            "beam_size": 5,
            "language": "en",
            "task": "transcribe",
            "without_timestamps": True,
            "fp16": True,
            "temperature": 0,
            "prompt": None,
            "prefix": None,
            "max_terms": 64,
        },
        "strengths": STRENGTHS,
        "selection": "maximize coding DEV target hits - 2 added false terms over coding + "
        "negative DEV vs zero; then aggregate WER; tie prefer 0, then lower strength",
        "negative_policy": "12 predeclared negatives from 46; no actual Torch ASR cache "
        "available (CT2 cache is incompatible); fresh same-backend inference",
        "test_policy": "predeclared balanced 48 repo/voice subset; prior team pipelines saw "
        "all171; diagnostic new method, not wholly blind; no TEST retuning",
        "pilot_manifest_sha256": sha256(pilot_path),
        "pilot_count": 30,
        "excluded_dev": excluded,
        "excluded_test": excluded_test,
        "readiness_sha256": {name: value[2] for name, value in markers.items()},
        "dev": [freeze_row(row, dev_path.parent, "coding_dev", tokenizer) for row in dev],
        "controls": [
            freeze_row(row, control_path.parent, "negative_dev", tokenizer)
            for row in bounded_controls
        ],
        "test": [
            freeze_row(row, test_path.parent, "diagnostic_test", tokenizer)
            for row in balanced(test, 48)
        ],
        "paid_spend_usd": 0,
    }
    RUN.mkdir(parents=True, exist_ok=True)
    PROTOCOL.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "protocol_sha256": sha256(PROTOCOL),
                "dev": len(dev),
                "controls": 12,
                "test": 48,
                "excluded_dev": excluded,
            }
        ),
        flush=True,
    )


def choose_strength(rows):
    """Require all prespecified rows/arms, use paired added-FA counts, never TEST."""
    from contextvoice.eval.metrics import score_text

    if any(row["cohort"] not in ("coding_dev", "negative_dev") for row in rows):
        raise ValueError("selection is DEV-only")
    totals = {}
    for strength in STRENGTHS:
        hits = false_added = errors = words = 0
        for row in rows:
            args = (row["text"], row["target_terms"], [t["text"] for t in row["context"]["terms"]])
            base = score_text(args[0], row["arms"]["0.0"]["text"], args[1], args[2])
            score = score_text(args[0], row["arms"][str(strength)]["text"], args[1], args[2])
            hits += score.target_hits if row["cohort"] == "coding_dev" else 0
            false_added += len(set(score.false_terms) - set(base.false_terms))
            errors += score.word_errors
            words += score.reference_words
        totals[str(strength)] = {
            "target_hits": hits,
            "added_false_terms": false_added,
            "objective": hits - 2 * false_added,
            "wer": errors / words,
        }
    winner = max(
        STRENGTHS, key=lambda s: (totals[str(s)]["objective"], -totals[str(s)]["wer"], s == 0, -s)
    )
    return winner, totals


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    prepare()
