"""Local real-T3-message / synthetic-voice evaluation; never print private text.

freeze reads only indexed exact-thread message projections in ORIGINAL mode=ro
SQLite. No target/current/future messages enter either context. synth is CPU-only.
Acoustic workers consume manifest.jsonl and write private hypotheses on D:.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import re
import random
import shutil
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
# Reference annotation is independent of both hint inventories. These known
# products/model families/acronyms are source-grounded literal observations;
# observed spelling survives, including products the candidate extractor misses.
REFERENCE_ENTITIES = re.compile(
    r"(?<![\w])(?:embedding\s*gemma(?:\s*2)?|t3(?:\s+code)?|contextvoice|"
    r"claude(?:\s+code)?|chatgpt|codex|copilot|cursor|openai|openrouter|"
    r"gemini|deepseek|qwen|kimi|kokoro|parakeet|whisper|sonnet|haiku|opus|"
    r"gpt(?:-[0-9][\w.-]*)?|gemma|llama|ollama|hugging\s*face|github|gitlab|"
    r"python|pytorch|numpy|scipy|sqlite|postgresql|typescript|javascript|react|"
    r"docker|kubernetes|redis|zod|tailwind|fastapi|playwright|helium|electron|vite|"
    r"linux|windows|macos|cuda|onnx|webgpu|webgl|codex-cli|"
    r"ASR|TTS|LLM|GPU|CPU|API|SDK|HTTP|HTTPS|JSON|SQL|WER|IPA|MCP|RAG|CLI|UI|UX)"
    r"(?![\w])", re.IGNORECASE)


def reference_labels(message):
    terms = {t.text for t in collect_t3_messages([message], max_message_chars=64000, max_total_message_chars=64000).terms}
    safe = _sanitize(message.text)
    terms.update(m.group() for m in REFERENCE_ENTITIES.finditer(safe))
    return sorted(terms, key=lambda x:(-len(x),x))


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


def original_excerpt(text, labels, *, minimum=8, maximum=40):
    """Return an unchanged contiguous source span; unsafe windows are ineligible."""
    words = list(re.finditer(r"\S+", text))
    if len(words) < minimum:
        return ""
    windows = []
    width = min(maximum, len(words))
    for start in range(len(words) - width + 1):
        value = text[words[start].start():words[start + width - 1].end()]
        if _sanitize(value) != value or re.search(r"https?://|[A-Za-z]:[\\/]|/home/|/Users/|sk-[\w-]{12,}", value):
            continue
        windows.append(value)
    return max(windows, key=lambda value: sum(contains_term(value, t) for t in labels), default="")


def balanced_sample(candidates, count, seed):
    """Seeded round-robin across conversations, without context/ASR selection."""
    groups = {}
    for row in candidates:
        groups.setdefault(row[0], []).append(row)
    rng = random.Random(seed)
    keys = sorted(groups)
    rng.shuffle(keys)
    for group in groups.values():
        rng.shuffle(group)
    result = []
    while len(result) < count and any(groups.values()):
        for key in keys:
            if groups[key] and len(result) < count:
                result.append(groups[key].pop())
    return result


def native_candidates(args, now):
    """Bounded project metadata, then indexed exact-thread complete messages."""
    metadata = read(args.metadata)
    projects = sorted({row['projectId'] for row in metadata})
    candidates, plans, counts = [], [], {}
    with T3ContextProvider(root=args.db, source_mode="readonly") as provider:
        db = provider._connect(args.db.resolve())
        try:
            for project in projects:
                sql = "SELECT thread_id, project_id FROM orchestration_v2_projection_threads WHERE project_id=? AND deleted_at IS NULL AND json_extract(payload_json,'$.createdBy')='user' AND json_extract(payload_json,'$.lineage.parentThreadId') IS NULL AND json_extract(payload_json,'$.parentThreadId') IS NULL ORDER BY updated_at DESC LIMIT 256"
                plan = [str(r[3]) for r in db.execute('EXPLAIN QUERY PLAN '+sql, (project,))]
                if not any('SEARCH ' in p and ' USING ' in p for p in plan):
                    raise RuntimeError('required_metadata_index_missing')
                plans.extend(plan)
                deadline = time.perf_counter() + 2
                db.set_progress_handler(lambda: int(time.perf_counter() >= deadline), 1000)
                threads = db.execute(sql, (project,)).fetchall()
                for thread in threads:
                    tid = thread['thread_id']
                    sql = "SELECT message_id,role,created_at,length(json_extract(payload_json,'$.text')) AS text_length,substr(json_extract(payload_json,'$.text'),1,64001) AS text,json_extract(payload_json,'$.createdBy') AS created_by,json_extract(payload_json,'$.notification') AS notification FROM orchestration_v2_projection_messages WHERE thread_id=? AND role IN ('user','assistant') AND streaming=0 AND created_at < ? ORDER BY created_at DESC,message_id DESC LIMIT 1000"
                    plan = [str(r[3]) for r in db.execute('EXPLAIN QUERY PLAN '+sql, (tid, now))]
                    if not any('SEARCH ' in p and ' USING ' in p for p in plan):
                        raise RuntimeError('required_message_index_missing')
                    plans.extend(plan)
                    deadline = time.perf_counter() + 2
                    records = list(reversed(db.execute(sql, (tid, now)).fetchall()))
                    # Notifications are not conversation messages or references.
                    records = [r for r in records if not r['notification'] and r['text'] and (r['role']=='assistant' or r['created_by']=='user')]
                    counts[tid] = {'project_id':project, 'native_user_messages':sum(r['role']=='user' and r['created_by']=='user' for r in records)}
                    for index, record in enumerate(records):
                        if record['role']!='user' or record['created_by']!='user' or record['text_length']>64000:
                            continue
                        previous = records[max(0,index-20):index]
                        if any(r['text_length']>64000 for r in previous):
                            continue  # never substitute a partial predecessor
                        message = T3Message('user', record['text'], record['created_at'], record['message_id'])
                        annotated = reference_labels(message)
                        text = original_excerpt(message.text, annotated)
                        if not text:
                            continue
                        labels = [term for term in annotated if contains_term(text,term)]
                        # Controls must be naturally target-free in the whole message.
                        if not labels and annotated:
                            continue
                        prior = [T3Message(r['role'], _sanitize(r['text']), r['created_at'], r['message_id']) for r in previous]
                        candidates.append((tid,message,text,prior,labels))
        finally:
            db.close()
    return candidates, plans, counts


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
    if args.metadata:
        candidates, plans, source_counts = native_candidates(args, now)
    else:
        source_counts = {}
    with T3ContextProvider(root=args.db, source_mode="readonly") as provider:
        db = provider._connect(Path(args.db).resolve())
        try:
            db.execute("BEGIN")
            for thread_id in ([] if args.metadata else args.thread):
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
    if args.metadata:
        positive = [c for c in candidates if c[-1]]
        negative = [c for c in candidates if not c[-1]]
        selected = balanced_sample(positive, args.count, args.seed) + balanced_sample(negative, args.controls, args.seed+1)
    else:
        selected = candidates[-args.count :]
    selected.sort(key=lambda row:(row[1].created_at,row[1].message_id))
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
                        max_total_bytes=8_000_000,
                        max_file_bytes=8_000_000,
                    ),
                )
                if variant == "old"
                else collect_t3_messages(prior, max_message_chars=64000, max_total_message_chars=1_280_000)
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
                "speaker": ("af_bella", "af_heart", "af_sarah", "am_adam", "am_michael", "bf_emma", "bm_george", "bf_isabella")[index % 8],
                "audio_settings": audio_settings(index,args.seed),
                "project_id": source_counts.get(thread_id,{}).get('project_id'),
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
            "exact_thread_ids": sorted({r['thread_id'] for r in manifest}),
            "source_counts": source_counts,
            "pool_target_messages": sum(bool(c[-1]) for c in candidates),
            "pool_negative_messages": sum(not c[-1] for c in candidates),
            "target_bearing_messages": sum(bool(r['target_terms']) for r in manifest),
            "negative_controls": sum(r['negative_control'] for r in manifest),
            "project_count": len({r['project_id'] for r in manifest if r['project_id']}),
            "seed": args.seed,
            "source_mode": "mode=ro; query_only; busy_timeout=25ms",
            "query_plans": plans,
            "context_rule": "Strictly own-thread earlier (created_at,message_id), latest 20 complete messages, sanitized; oversized predecessor makes target ineligible; no titles/files/repo/target/future",
            "target_rule": "observed target-message code identifiers/files and exact known technologies; not intersected with context",
            "excerpt_rule": "unchanged contiguous 8–40-word source span maximizing observed code/entity annotations; fixed before ASR; unsafe windows excluded",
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
                "target_bearing_messages": sum(bool(row['target_terms']) for row in manifest),
                "pool_target_messages": sum(bool(c[-1]) for c in candidates),
                "threads":len({r['thread_id'] for r in manifest}),
                "projects":len({r['project_id'] for r in manifest if r['project_id']}),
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


def audio_settings(index,seed):
    rng = random.Random(seed+index)
    condition = (index + index//8)%3
    return {'mode':'noise' if condition==2 else 'clean', 'condition':('clean','rate','noise')[condition], 'speed':(.85 if rng.randrange(2) else 1.15) if condition==1 else 1.0, 'snr_db':round(rng.uniform(15,25),3), 'seed':seed+index}


def synth(args):
    verify(args.root)
    import soundfile as sf

    from contextvoice.data.synth_audio import KokoroCPU, augment

    tts = KokoroCPU(Path("D:/contextvoice-data/models/kokoro"), threads=2)
    audio_hashes = {}
    reuse = {r['id']:r for r in rows(args.reuse_root)} if args.reuse_root else {}
    selected = rows(args.root)[args.offset:args.offset+args.limit if args.limit else None]
    for row in selected:
        path = args.root / row["audio"]
        path.parent.mkdir(parents=True, exist_ok=True)
        earlier = reuse.get(row['id'])
        if not path.exists() and earlier and (args.reuse_root / earlier['audio']).exists():
            fields = ('message_id','text','spoken','speaker','audio_settings')
            if all(earlier.get(k)==row.get(k) for k in fields):
                shutil.copy2(args.reuse_root / earlier['audio'],path)
        if not path.exists():
            settings = row.get('audio_settings', {"mode":"clean","speed":1.0,"seed":20261013})
            # G2P warnings may contain source words: keep library diagnostics local.
            with (args.root / 'private/tts-diagnostics.log').open('a',encoding='utf-8') as log:
                try:
                    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                        audio, sr = tts.create(row["spoken"], row["speaker"], settings['speed'])
                except Exception:
                    raise RuntimeError('local_tts_failed') from None
            audio = augment(audio, sr, settings)
            if len(audio)>45*16000:
                raise RuntimeError('clip_exceeds_45_seconds')
            sf.write(str(path), audio, 16000, subtype="PCM_16")
        audio_hashes[row["audio"]] = digest(path)
        if sf.info(str(path)).duration > 45 or sf.info(str(path)).samplerate != 16000:
            raise RuntimeError('audio_bounds_invalid')
    suffix = f'-{args.offset}-{len(selected)}' if args.offset or args.limit else ''
    write(
        args.root / f"audio-freeze{suffix}.json",
        {
            "providers": tts.providers,
            "audio_hashes": audio_hashes,
            "label": "real T3 messages + synthetic voices",
            "limits": "TTS audio is not real human/live coding acoustic accuracy",
        },
    )
    (args.root / ('READY'+suffix)).write_text(datetime.now(UTC).isoformat(), encoding="utf-8")
    print(json.dumps({"ready_count": len(audio_hashes), "providers": tts.providers}))


def checkpoint(args):
    """Publish an immutable increment of the same messages, never extra examples."""
    verify(args.root)
    destination = args.checkpoint_root
    if not destination or destination.resolve().drive.upper()!='D:' or destination.exists():
        raise RuntimeError('checkpoint_requires_new_D_directory')
    manifest = rows(args.root)[args.offset:args.offset+args.limit]
    if not manifest or any(not (args.root/r['audio']).exists() for r in manifest):
        raise RuntimeError('checkpoint_audio_not_ready')
    destination.mkdir(parents=True)
    for row in manifest:
        for name in (row['old_context'],row['new_context'],row['audio'],f"private/{row['id']}-prior.json"):
            target = destination/name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(args.root/name,target)
    (destination/'manifest.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in manifest),encoding='utf-8')
    selection = read(args.root/'selection.json')
    selection.update(count=len(manifest),parent_selection=str(args.root),target_bearing_messages=sum(bool(r['target_terms']) for r in manifest),negative_controls=sum(r['negative_control'] for r in manifest),exact_thread_ids=sorted({r['thread_id'] for r in manifest}),project_count=len({r['project_id'] for r in manifest}))
    selection['hashes']={str(p.relative_to(destination)):digest(p) for p in destination.rglob('*.json')}
    selection['hashes']['manifest.jsonl']=digest(destination/'manifest.jsonl')
    write(destination/'selection.json',selection)
    inventory_report(destination)
    write(destination/'audio-freeze.json',{'providers':['CPUExecutionProvider'],'audio_hashes':{r['audio']:digest(destination/r['audio']) for r in manifest}})
    (destination/'READY').write_text(datetime.now(UTC).isoformat(),encoding='utf-8')
    print(json.dumps({'ready_count':len(manifest),'target_bearing_messages':selection['target_bearing_messages'],'negative_controls':selection['negative_controls']}))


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
    parser.add_argument("stage", choices=("freeze", "synth", "inventory", "replay", "checkpoint"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--db", type=Path, default=Path.home() / ".t3/userdata/statev2.sqlite")
    parser.add_argument("--thread", action="append")
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--hypotheses", type=Path)
    parser.add_argument("--metadata",type=Path)
    parser.add_argument("--controls",type=int,default=25)
    parser.add_argument("--seed",type=int,default=20261013)
    parser.add_argument("--offset",type=int,default=0)
    parser.add_argument("--limit",type=int,default=0)
    parser.add_argument("--reuse-root",type=Path)
    parser.add_argument("--checkpoint-root",type=Path)
    args = parser.parse_args()
    if args.root.resolve().drive.upper() != "D:":
        parser.error("Private evaluation artifacts must stay on D:")
    for path in (args.metadata,args.hypotheses,args.reuse_root,args.checkpoint_root):
        if path is not None and path.resolve().drive.upper()!='D:':
            parser.error('Private evaluation inputs and increments must stay on D:')
    args.thread = args.thread or [DEFAULT_THREAD]
    try:
        {
            "freeze": freeze,
            "synth": synth,
            "inventory": lambda a: inventory_report(a.root),
            "replay": replay,
            "checkpoint":checkpoint,
        }[args.stage](args)
    except (sqlite3.Error, OSError, ValueError, RuntimeError):
        # Do not leak exception payloads, SQL/message contents, or user paths.
        print("Evaluation unavailable: local read or I/O failed")
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
