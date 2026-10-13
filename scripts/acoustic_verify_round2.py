"""Untuned fresh-holdout replay of the original DEV-frozen acoustic policy.

Reuses public raw audio/transcripts and optional saved Luna/cloud comparators.
No network is used by this command. Each GPU session releases after 60 s active.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from contextvoice.acoustic_verify.policy import BROAD, POLICY_ID, proposals, verify
from contextvoice.asr.whisper import WhisperEngine
from contextvoice.eval.metrics import score_text
from contextvoice.eval.runner import load_audio
from contextvoice.types import ContextBundle, Term, Transcript, WordHyp

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("D:/contextvoice-data/datasets/s2-hard-human-fresh-performance-v1")
RUN = Path("D:/contextvoice-data/runs/s2-x-acoustic")


def rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8-sig").splitlines() if s]


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def stats(values):
    return {
        "n": len(values),
        "mean_ms": float(np.mean(values)) if values else None,
        "p50_ms": float(np.percentile(values, 50)) if values else None,
        "p95_ms": float(np.percentile(values, 95)) if values else None,
    }


def aggregate(records, text_key):
    out = {
        "clips": len(records),
        "hits": 0,
        "targets": 0,
        "fa": 0,
        "word_errors": 0,
        "reference_words": 0,
        "failures": 0,
    }
    for r in records:
        text = r[text_key]
        if text is None:
            out["failures"] += 1
        m = score_text(r["reference"], text or "", r["target_terms"], r["inventory"])
        for key, value in (
            ("hits", m.target_hits),
            ("targets", m.target_count),
            ("fa", m.term_fa),
            ("word_errors", m.word_errors),
            ("reference_words", m.reference_words),
        ):
            out[key] += value
    out["term_acc"] = out["hits"] / max(1, out["targets"])
    out["wer"] = out["word_errors"] / max(1, out["reference_words"])
    out["fa_unknown_rows"] = out["failures"]
    return out


def load_inputs():
    selected = {r["id"]: r for r in rows(DATA / "manifest.jsonl")}
    lexical = {r["id"] for r in rows(DATA / "technical-lexical-manifest.jsonl")}
    inventory = {r["id"]: r["context_terms"] for r in rows(DATA / "fa-inventory.jsonl")}
    local = {
        r["id"]: r
        for r in rows(
            "D:/contextvoice-data/runs/s2-eval/fresh-performance-code-v3-luna-v1/paired.jsonl"
        )
        if r["context"] == "production" and r["decision"] == "luna"
    }
    cloud = {
        r["id"]: r
        for r in rows(
            "D:/contextvoice-data/runs/s2-cloud/fresh-performance-v1-test-cloud-complete-v1/hypotheses.jsonl"
        )
    }
    result = []
    for raw in rows(DATA / "hypotheses.jsonl"):
        if raw["id"] not in lexical and raw["cohort"] != "negative_control":
            continue
        item = selected[raw["id"]]
        assert raw["split"] == "test" and raw["status"] == "ok"
        c = raw["context"]
        ctx = ContextBundle(
            [Term(**t) for t in c["terms"]], c.get("snippets", []), c.get("summary", "")
        )
        assert set(inventory[raw["id"]]) == {t.text for t in ctx.terms}
        base = raw["transcript"]
        transcript = Transcript(base["text"], [WordHyp(**w) for w in base.get("words", [])])
        l, g = local.get(raw["id"]), cloud.get(raw["id"])
        if l:
            assert l["heard_text"] == transcript.text and l["audio_sha256"] == raw["audio_sha256"]
        if g:
            assert g["audio_sha256"] == raw["audio_sha256"]
        result.append(
            {
                "id": raw["id"],
                "source": raw["source"],
                "cohort": raw["cohort"],
                "reference": item["text"],
                "target_terms": item["target_terms"],
                "inventory": inventory[raw["id"]],
                "context": c,
                "transcript": base,
                "heard": transcript.text,
                "audio": str(DATA / item["audio"]),
                "audio_sha256": raw["audio_sha256"],
                "saved_asr_ms": base["latency_ms"],
                "saved_luna": l["text"] if l and l["status"] == "ok" else None,
                "saved_cloud": g["heard_text"] if g and g["status"] == "ok" else None,
                "saved_cloud_ms": g.get("timings_ms", {}).get("asr") if g else None,
            }
        )
    assert len(lexical) == 219 and sum(r["cohort"] == "lexical" for r in result) == 219
    return result


def prepare(output):
    if output.exists():
        raise ValueError("preserve measurements; use a new output directory")
    frozen = json.loads((ROOT / "docs/ideas/acoustic-verify-freeze.json").read_text())
    assert asdict(BROAD) == frozen["identity"]["configs"]["broad"]
    assert (
        sha(ROOT / "src/contextvoice/acoustic_verify/scorer.py")
        == frozen["identity"]["source"]["src/contextvoice/acoustic_verify/scorer.py"]
    )
    assert frozen["selected"]["rescue"]["policy"] == {
        "mode": "rescue",
        "generator": "broad",
        "field": "audio_mean_delta",
        "forms": "written",
        "similarity_weight": 4,
        "context_weight": 0,
        "phone_weight": 4,
        "max_phone_distance": 0.42,
        "threshold": -2,
    }
    output.mkdir(parents=True)
    records = load_inputs()
    for r in records:
        c, t = r["context"], r["transcript"]
        ctx = ContextBundle(
            [Term(**term) for term in c["terms"]], c.get("snippets", []), c.get("summary", "")
        )
        transcript = Transcript(t["text"], [WordHyp(**w) for w in t.get("words", [])])
        tick = time.perf_counter()
        r["proposals"] = proposals(transcript, ctx)
        r["proposal_ms"] = (time.perf_counter() - tick) * 1000
    write(
        output / "protocol.json",
        {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "policy_id": POLICY_ID,
            "frozen_settings_sha256": sha(ROOT / "docs/ideas/acoustic-verify-freeze.json"),
            "no_tuning": True,
            "cloud_calls": 0,
            "selected_ids": [r["id"] for r in records],
            "source_sha256": {
                p: sha(ROOT / p)
                for p in (
                    "src/contextvoice/acoustic_verify/policy.py",
                    "src/contextvoice/acoustic_verify/scorer.py",
                    "scripts/acoustic_verify_round2.py",
                )
            },
            "dataset_sha256": {
                p: sha(DATA / p)
                for p in (
                    "manifest.jsonl",
                    "technical-lexical-manifest.jsonl",
                    "hypotheses.jsonl",
                    "fa-inventory.jsonl",
                )
            },
        },
    )
    engine = WhisperEngine(local_files_only=True, lock_timeout=-1)
    import torch  # noqa: F401

    cursor = 0
    with (output / "records.jsonl").open("w", encoding="utf-8") as file:
        while cursor < len(records):
            with engine.session():
                start = time.perf_counter()
                while cursor < len(records) and time.perf_counter() - start < 60:
                    r = records[cursor]
                    c, t = r["context"], r["transcript"]
                    ctx = ContextBundle(
                        [Term(**term) for term in c["terms"]],
                        c.get("snippets", []),
                        c.get("summary", ""),
                    )
                    transcript = Transcript(t["text"], [WordHyp(**w) for w in t.get("words", [])])
                    audio, _ = load_audio(Path(r["audio"]))
                    assert (
                        hashlib.sha256(Path(r["audio"]).read_bytes()).hexdigest()
                        == r["audio_sha256"]
                    )
                    verified = verify(
                        audio, transcript, ctx, engine._ensure_backend(), proposed=r["proposals"]
                    )
                    r["acoustic"] = verified.apply()
                    try:
                        r["augmented_luna"] = verified.apply(r["saved_luna"] or r["heard"])
                        r["augmentation_status"] = (
                            "ok" if r["saved_luna"] is not None else "raw_fallback"
                        )
                    except ValueError:
                        r["augmented_luna"] = r["saved_luna"] or r["acoustic"]
                        r["augmentation_status"] = "unrepresented_local_edit"
                    r["verified_spans"] = [asdict(s) for s in verified.verified_spans]
                    r["scoring_ms"] = verified.timings_ms["scoring"]
                    file.write(json.dumps(r, allow_nan=False) + "\n")
                    file.flush()
                    cursor += 1
            print(f"Fresh frozen acoustic {cursor}/{len(records)}", flush=True)
    hard = [r for r in records if r["cohort"] == "lexical"]
    controls = [r for r in records if r["cohort"] == "negative_control"]
    summary = {
        "scope": "fresh four-lecture/three-lecturer error-conditioned holdout; frozen policy, no tuning",
        "hard": {
            key: aggregate(hard, key)
            for key in ("heard", "saved_luna", "acoustic", "augmented_luna", "saved_cloud")
        },
        "controls": {
            key: aggregate(controls, key) for key in ("heard", "acoustic", "augmented_luna")
        },
        "local_added_latency": stats([r["proposal_ms"] + r["scoring_ms"] for r in hard]),
        "score_latency": stats([r["scoring_ms"] for r in hard]),
        "cost_usd": 0,
    }
    write(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve().drive.upper() != "D:":
        parser.error("outputs must be on D:")
    prepare(args.output)
