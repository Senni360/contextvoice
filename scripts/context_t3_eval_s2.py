"""Local real-T3-message / synthetic-voice evaluation; never print private text.

freeze reads only indexed exact-thread message projections in ORIGINAL mode=ro
SQLite. No target/current/future messages enter either context. synth is CPU-only.
Acoustic workers consume manifest.jsonl and write private hypotheses on D:.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from contextvoice.context.collector import CollectOptions, collect, spoken_forms
from contextvoice.context.t3 import T3ContextProvider, T3Message, _sanitize, collect_t3_messages
from contextvoice.eval.metrics import contains_term, score_text
from contextvoice.types import ContextBundle, Term, Transcript, WordHyp

ROOT = Path("D:/contextvoice-data/runs/s2-t3/real-messages-synthetic-voices-v1")
DEFAULT_THREAD = "05841f0c-a5ef-452c-b1d2-035c7dd85f24"
CONTROLS = {"mode", "ro", "GB", "env", "Users", "docs", "Background", "UTC", "users", "background"}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(root):
    return [
        json.loads(line)
        for line in (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]


def bundle(value):
    return ContextBundle(
        terms=[Term(**term) for term in value["terms"]],
        summary=value["summary"],
        snippets=value["snippets"],
    )


def bounded(messages):
    clean, remaining = [], 24000
    for message in reversed(messages[-20:]):
        text = _sanitize(message.text)[: min(4000, remaining)]
        if text.strip():
            clean.append(T3Message(message.role, text, message.created_at, message.message_id))
            remaining -= len(text)
        if remaining <= 0:
            break
    return list(reversed(clean))


def excerpt(text, labels=()):
    # Remove absolute account/project paths from the spoken private excerpt.
    text = re.sub(r"(?:[A-Za-z]:[\\/]|/home/|/Users/|~/)[^\s`]+", " ", _sanitize(text))
    text = re.sub(r"https?://\S+", " ", text)
    text = text.replace("`", " ")
    words = text.split()
    # Fixed, pre-ASR contiguous excerpt selection. Maximize distinct annotated
    # identifiers/entities, including labels absent from either prior context.
    windows = [" ".join(words[start : start + 50]) for start in range(max(1, len(words) - 49))]
    return max(
        windows, key=lambda window: sum(contains_term(window, term) for term in labels)
    ).strip()


def freeze(args):
    root = args.root
    if (root / "selection.json").exists():
        raise RuntimeError("Selection already frozen; choose a new D: output directory")
    now = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    candidates, plans = [], []
    started = time.perf_counter()
    with T3ContextProvider(root=args.db, source_mode="readonly") as provider:
        db = provider._connect(Path(args.db).resolve())
        try:
            db.execute("BEGIN")
            for thread_id in args.thread:
                query = (
                    "SELECT message_id,role,created_at,substr(json_extract(payload_json,'$.text'),1,64000) AS text "
                    "FROM orchestration_v2_projection_messages WHERE thread_id=? "
                    "AND role IN ('user','assistant') AND created_at < ? "
                    "ORDER BY created_at DESC,message_id DESC LIMIT 500"
                )
                plans += [
                    str(row[3])
                    for row in db.execute("EXPLAIN QUERY PLAN " + query, (thread_id, now))
                ]
                deadline = time.perf_counter() + 2
                db.set_progress_handler(
                    lambda deadline=deadline: int(time.perf_counter() >= deadline), 1000
                )
                messages = [
                    T3Message(
                        row["role"], _sanitize(row["text"]), row["created_at"], row["message_id"]
                    )
                    for row in reversed(db.execute(query, (thread_id, now)).fetchall())
                ]
                for index, message in enumerate(messages):
                    if message.role != "user":
                        continue
                    annotated = [term.text for term in collect_t3_messages([message]).terms]
                    text = excerpt(message.text, annotated)
                    if not 1 <= len(text.split()) <= 50:
                        continue
                    prior = bounded(messages[:index])
                    if not prior:
                        continue
                    # Independent label eligibility from actual target text,
                    # never an intersection with either prior inventory. Missing
                    # context labels remain in the TermAcc denominator.
                    labels = [term for term in annotated if contains_term(text, term)]
                    candidates.append((thread_id, message, text, prior, labels))
        finally:
            db.close()
    # Chronological fixed selection, not chosen after any ASR. Include available
    # real negative excerpts; no fabricated control sentences or target injection.
    candidates.sort(key=lambda row: (row[1].created_at, row[1].message_id))
    selected = candidates[-args.count :]
    manifest, latencies = [], []
    for index, (thread_id, message, text, prior, labels) in enumerate(selected):
        identifier = f"t3-real-{index:03d}"
        contexts = {}
        for variant in ("old", "new"):
            begin = time.perf_counter()
            ctx = (
                collect(
                    chat=[{"role": m.role, "text": m.text} for m in prior],
                    options=CollectOptions(
                        max_terms=256,
                        max_chat_messages=20,
                        max_snippets=8,
                        snippet_chars=500,
                        max_total_bytes=256000,
                    ),
                )
                if variant == "old"
                else collect_t3_messages(prior)
            )
            latencies.append({"variant": variant, "ms": (time.perf_counter() - begin) * 1000})
            path = f"contexts/{identifier}-{variant}.json"
            write(root / path, asdict(ctx))
            contexts[variant] = path
        old, new = (read(root / contexts[v]) for v in ("old", "new"))
        union = sorted({term["text"] for ctx in (old, new) for term in ctx["terms"]} | CONTROLS)
        spoken = text
        for term in sorted(labels, key=len, reverse=True):
            spoken = re.sub(r"(?<!\w)" + re.escape(term) + r"(?!\w)", spoken_forms(term)[0], spoken)
        manifest.append(
            {
                "id": identifier,
                "thread_id": thread_id,
                "message_id": message.message_id,
                "created_at": message.created_at,
                "text": text,
                "spoken": spoken,
                "target_terms": labels,
                "context_id": identifier,
                "old_context": contexts["old"],
                "new_context": contexts["new"],
                "fa_inventory": union,
                "prior_message_ids": [m.message_id for m in prior],
                "prior_message_count": len(prior),
                "audio": f"audio/{identifier}.wav",
                "speaker": ("af_bella", "am_michael", "bf_emma")[index % 3],
                "source": "real-T3-messages-synthetic-voices",
                "split": "test",
                "negative_control": not labels,
                "commonword_controls": sorted(
                    word for word in CONTROLS if contains_term(text, word)
                ),
            }
        )
        write(root / f"private/{identifier}-prior.json", [asdict(m) for m in prior])
    (root / "manifest.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in manifest), encoding="utf-8"
    )
    hashes = {str(path.relative_to(root)): digest(path) for path in sorted(root.rglob("*.json"))}
    hashes["manifest.jsonl"] = digest(root / "manifest.jsonl")
    write(
        root / "selection.json",
        {
            "label": "real T3 messages + synthetic voices",
            "frozen_at": now,
            "count": len(manifest),
            "exact_thread_ids": args.thread,
            "source_mode": "mode=ro; query_only; busy_timeout=25ms",
            "query_plans": plans,
            "context_rule": "Strictly own-thread earlier (created_at,message_id), latest 20, 4000/message and 24000 total; no titles or touched files",
            "target_rule": "observed target-message code identifiers/files and exact known technologies; not intersected with context",
            "excerpt_rule": "earliest contiguous <=50-word excerpt maximizing distinct fixed annotations, chosen before ASR",
            "fixed_union_fa": True,
            "private_local_only": True,
            "hashes": hashes,
            "freeze_ms": (time.perf_counter() - started) * 1000,
            "context_latencies": latencies,
        },
    )
    inventory_report(root)
    print(
        json.dumps(
            {
                "frozen_count": len(manifest),
                "targets": sum(len(row["target_terms"]) for row in manifest),
                "negative_controls": sum(row["negative_control"] for row in manifest),
            }
        )
    )


def verify(root):
    selection = read(root / "selection.json")
    if any(digest(root / name) != expected for name, expected in selection["hashes"].items()):
        raise RuntimeError("Frozen selection or context changed")


def inventory_report(root):
    report = {"label": "real T3 messages + synthetic voices", "variants": {}}
    manifest = rows(root)
    for variant in ("old", "new"):
        inventories = [read(root / row[f"{variant}_context"])["terms"] for row in manifest]
        report["variants"][variant] = {
            "terms_total": sum(len(terms) for terms in inventories),
            "mean_terms": sum(len(terms) for terms in inventories) / max(1, len(manifest)),
            "covered_targets": sum(
                target in {term["text"] for term in terms}
                for row, terms in zip(manifest, inventories)
                for target in row["target_terms"]
            ),
            "target_count": sum(len(row["target_terms"]) for row in manifest),
            "junk_control_entries": sum(
                term["text"] in CONTROLS for terms in inventories for term in terms
            ),
            "central_entity_ranks": {
                entity: [
                    {
                        "rank": next(
                            (i + 1 for i, t in enumerate(terms) if t["text"] == entity), None
                        ),
                        "weight": next((t["weight"] for t in terms if t["text"] == entity), None),
                    }
                    for terms in inventories
                ]
                for entity in ("T3", "Whisper", "EmbeddingGemma")
            },
        }
    write(root / "inventory-summary.json", report)


def synth(args):
    verify(args.root)
    import soundfile as sf

    from contextvoice.data.synth_audio import KokoroCPU, augment

    tts = KokoroCPU(Path("D:/contextvoice-data/models/kokoro"), threads=2)
    audio_hashes = {}
    for row in rows(args.root):
        path = args.root / row["audio"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            audio, sr = tts.create(row["spoken"], row["speaker"], 1.0)
            settings = {"mode": "clean", "seed": 20261013}
            audio = augment(audio, sr, settings)
            sf.write(str(path), audio, 16000, subtype="PCM_16")
        audio_hashes[row["audio"]] = digest(path)
    write(
        args.root / "audio-freeze.json",
        {
            "providers": tts.providers,
            "audio_hashes": audio_hashes,
            "label": "real T3 messages + synthetic voices",
            "limits": "TTS audio is not real human/live coding acoustic accuracy",
        },
    )
    (args.root / "READY").write_text(datetime.now(UTC).isoformat(), encoding="utf-8")
    print(json.dumps({"ready_count": len(audio_hashes), "providers": tts.providers}))


def replay(args):
    verify(args.root)
    from contextvoice.fusion import fuse_no_phones

    hypotheses = {
        row["id"]: row
        for row in [
            json.loads(line) for line in args.hypotheses.read_text(encoding="utf-8").splitlines()
        ]
    }
    totals, details = {}, []
    for row in rows(args.root):
        raw = hypotheses[row["id"]]
        transcript = Transcript(
            raw["text"],
            words=[WordHyp(**word) for word in raw.get("words", [])],
            engine="identical-unhinted-Whisper",
        )
        for variant in ("raw", "old", "new"):
            begin = time.perf_counter()
            output = (
                transcript.text
                if variant == "raw"
                else fuse_no_phones(
                    transcript, bundle(read(args.root / row[f"{variant}_context"]))
                ).plain()
            )
            score = score_text(row["text"], output, row["target_terms"], row["fa_inventory"])
            details.append(
                {
                    "id": row["id"],
                    "variant": variant,
                    "output": output,
                    "score": score.to_dict(),
                    "fusion_ms": (time.perf_counter() - begin) * 1000,
                }
            )
    for variant in ("raw", "old", "new"):
        records = [record for record in details if record["variant"] == variant]
        scores = [record["score"] for record in records]
        hits, count = sum(s["target_hits"] for s in scores), sum(s["target_count"] for s in scores)
        totals[variant] = {
            "target_hits": hits,
            "target_count": count,
            "TermAcc": hits / count if count else None,
            "TermFA": sum(s["term_fa"] for s in scores),
            "TermFA_per_utterance": sum(s["term_fa"] for s in scores) / len(scores),
            "WER": sum(s["word_errors"] for s in scores)
            / sum(s["reference_words"] for s in scores),
            "mean_fusion_ms": sum(r["fusion_ms"] for r in records) / len(records),
        }
    write(args.root / "replay-private.json", details)
    write(
        args.root / "replay-summary.json",
        {
            "label": "real T3 messages + synthetic voices",
            "fixed_union_FA": True,
            "no_phone_ablation": True,
            "variants": totals,
        },
    )
    print(json.dumps(totals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "synth", "inventory", "replay"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--db", type=Path, default=Path.home() / ".t3/userdata/statev2.sqlite")
    parser.add_argument("--thread", action="append")
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--hypotheses", type=Path)
    args = parser.parse_args()
    if args.root.resolve().drive.upper() != "D:":
        parser.error("Private evaluation artifacts must stay on D:")
    args.thread = args.thread or [DEFAULT_THREAD]
    try:
        {
            "freeze": freeze,
            "synth": synth,
            "inventory": lambda a: inventory_report(a.root),
            "replay": replay,
        }[args.stage](args)
    except (sqlite3.Error, OSError, ValueError, RuntimeError):
        # Do not leak exception payloads, SQL/message contents, or user paths.
        print("Evaluation unavailable: local read or I/O failed")
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
