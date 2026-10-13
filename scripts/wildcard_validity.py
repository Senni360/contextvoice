"""Answer validity questions without retuning the frozen correction policy."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np
from wildcard_round2 import ROOT, sources
from wildcard_s2 import RUN, read, summarize, write

from contextvoice import llm
from contextvoice.data.lecture_pool import TEST_EXPANSION_SOURCES, frozen_context
from contextvoice.data.tech_human import parse_vtt
from contextvoice.eval.metrics import normalize_words, score_text
from contextvoice.resolve.generative import SCHEMA, SYSTEM

OUT = RUN / "validity"
POOL = Path("D:/contextvoice-data/datasets/s2-lecture-test-expansion-v1")
TAG = "s2-x-wildcard"
MODEL = "openai/gpt-6.1-sol"


def append(path, row):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def longest_ngram(left, right):
    """Longest CONTIGUOUS word run; no synthesized cross-field n-grams."""
    previous = [0] * (len(right) + 1)
    best, at = 0, (0, 0)
    for i, word in enumerate(left, 1):
        current = [0] * (len(right) + 1)
        for j, other in enumerate(right, 1):
            if word == other:
                current[j] = previous[j - 1] + 1
                if current[j] > best:
                    best, at = current[j], (i - current[j], j - current[j])
        previous = current
    return {"length": best, "left_start": at[0], "reference_start": at[1]}


def context_match(ctx, reference, bounded=False):
    if bounded:
        fields = [ctx.get("summary", "")[:1500], "\n".join(ctx.get("snippets", []))[-4500:]]
        terms = sorted(ctx.get("terms", []), key=lambda t: -t.get("weight", 1))[:64]
    else:
        fields, terms = [ctx.get("summary", ""), *ctx.get("snippets", [])], ctx.get("terms", [])
    fields.extend(t["text"] for t in terms)
    ref = normalize_words(reference)
    matches = [
        {**longest_ngram(normalize_words(field), ref), "field": i} for i, field in enumerate(fields)
    ]
    return max(matches, key=lambda x: x["length"]) if matches else {"length": 0}


def audit(_):
    _, selected = sources("fresh", "test")
    source_by_id = {source.id: source for source in TEST_EXPANSION_SOURCES}
    cues = {
        source: parse_vtt((POOL / "sources" / (source + ".vtt")).read_text(encoding="utf-8-sig"))
        for source in source_by_id
    }
    pool_records = read(POOL / "records.jsonl")
    generated = {r["id"]: r for r in read(ROOT / "fresh-frozen-sol/rows.jsonl")}
    rows = []
    for item, raw, _ in selected:
        record = raw["record"]
        start, end, sid = record["start_s"], record["end_s"], record["source_id"]
        rebuilt, previous = frozen_context(source_by_id[sid], cues[sid], start)
        latest = max((c.end for c in previous), default=None)
        overlapping = [c for c in previous if c.start < end and c.end > start]
        neighbors = [
            r["id"]
            for r in pool_records
            if r["source_id"] == sid
            and r["id"] != record["id"]
            and r["start_s"] < end
            and r["end_s"] > start
        ]
        rows.append(
            {
                "id": item["id"],
                "cohort": raw["cohort"],
                "start_s": start,
                "context_latest_end_s": latest,
                "strictly_before": latest is None or latest < start,
                "boundary_touch": latest == start,
                "prior_caption_overlap_count": len(overlapping),
                "neighbor_crop_overlap_ids": neighbors,
                "context_reconstruction_matches": rebuilt == raw["context"],
                "stored_prior_end_matches": latest == record["context_prior_end_s"],
                "full_context_match": context_match(raw["context"], item["text"]),
                "sent_context_match": context_match(raw["context"], item["text"], bounded=True),
            }
        )
    (OUT / "leakage.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    summary = {}
    for label, cohort in (("hard", "lexical"), ("controls", "negative_control")):
        group = [r for r in rows if r["cohort"] == cohort]
        summary[label] = {
            "clips": len(group),
            "strictly_before": sum(r["strictly_before"] for r in group),
            "boundary_touch": sum(r["boundary_touch"] for r in group),
            "temporal_context_overlaps": sum(bool(r["prior_caption_overlap_count"]) for r in group),
            "neighbor_crop_overlaps": sum(bool(r["neighbor_crop_overlap_ids"]) for r in group),
            "context_reconstruction_matches": sum(
                r["context_reconstruction_matches"] for r in group
            ),
            "stored_prior_end_matches": sum(r["stored_prior_end_matches"] for r in group),
            "full_context_ge6": sum(r["full_context_match"]["length"] >= 6 for r in group),
            "sent_context_ge6": sum(r["sent_context_match"]["length"] >= 6 for r in group),
            "maximum_full_ngram": max(r["full_context_match"]["length"] for r in group),
            "maximum_sent_ngram": max(r["sent_context_match"]["length"] for r in group),
        }
        for match in ("full_context_match", "sent_context_match"):
            ids = {r["id"] for r in group if r[match]["length"] < 6}
            chosen = [generated[uid] for uid in ids]
            summary[label]["exclude_ge6_" + match] = summarize(chosen)[
                "lexical" if label == "hard" else "negative_control"
            ]
    write(OUT / "leakage-summary.json", summary)
    print(json.dumps(summary, indent=2))


def collect(args):
    import soundfile as sf
    import torch  # noqa: F401 - CUDA DLLs before admission
    from eval_sprint2 import make_engine

    from contextvoice.asr.whisper import WhisperEngine
    from contextvoice.decoder.ct2_adapter import CTranslate2NBestAdapter
    from contextvoice.types import as_mono16k

    _, selected = sources("fresh", "test")
    output = OUT / "alternatives.jsonl"
    done = {r["id"] for r in read(output)} if output.exists() else set()
    selected = [r for r in selected if r[0]["id"] not in done]
    parakeet = make_engine("parakeet", "cpu", 20, cpu_threads=2)
    device = args.device
    for first in range(0, len(selected), 8):
        batch = selected[first : first + 8]
        partial = {}
        with parakeet.session():
            for item, raw, _ in batch:
                root = Path("D:/contextvoice-data/datasets/s2-hard-human-fresh-performance-v1")
                path = root / item["audio"]
                if hashlib.sha256(path.read_bytes()).hexdigest() != raw["audio_sha256"]:
                    raise ValueError("audio mismatch")
                audio, rate = sf.read(path, dtype="float32")
                partial[item["id"]] = asdict(parakeet.transcribe(as_mono16k(audio, rate)))
        whisper = WhisperEngine(device=device, local_files_only=True, lock_timeout=20)
        try:
            session = whisper.session()
            session.__enter__()
        except Exception as exc:
            if type(exc).__name__ != "Timeout" or device == "cpu":
                raise
            device = "cpu"
            whisper = WhisperEngine(device="cpu", local_files_only=True)
            session = whisper.session()
            session.__enter__()
            print("GPU admission timed out; CPU alternatives from here", flush=True)
        adapter = CTranslate2NBestAdapter(
            model_name="large-v3-turbo",
            device=device,
            beam_size=5,
            num_hypotheses=5,
            word_timestamps=False,
            model=whisper._backend,
        )
        try:
            for item, raw, _ in batch:
                path = (
                    Path("D:/contextvoice-data/datasets/s2-hard-human-fresh-performance-v1")
                    / item["audio"]
                )
                audio, rate = sf.read(path, dtype="float32")
                result = adapter.transcribe(as_mono16k(audio, rate))
                row = {
                    "id": item["id"],
                    "audio_sha256": raw["audio_sha256"],
                    "parakeet": partial[item["id"]],
                    "nbest": asdict(result),
                    "device": device,
                }
                append(output, row)
                print(
                    json.dumps({"id": row["id"], "device": device, "beams": len(result.nbest)}),
                    flush=True,
                )
        finally:
            adapter._model = adapter._tokenizer = None
            adapter = result = None
            session.__exit__(None, None, None)


def correct(args):
    _, selected = sources("fresh", "test")
    alternative = (
        {r["id"]: r for r in read(OUT / "alternatives.jsonl")} if args.action == "ensemble" else {}
    )
    output = OUT / f"no-context-{args.action}.jsonl"
    done = {r["id"] for r in read(output)} if output.exists() else set()
    if alternative and {item["id"] for item, _, _ in selected} - set(alternative):
        raise ValueError("alternative collection incomplete")
    budget = json.loads((OUT / "protocol.json").read_text())["tag_cap"]

    def infer(job):
        item, raw, inventory = job
        payload = {
            "whisper": raw["heard_text"],
            "context": {"summary": "", "terms": [], "prior_text": ""},
        }
        if args.action == "ensemble":
            other = alternative[item["id"]]
            if other["audio_sha256"] != raw["audio_sha256"]:
                raise ValueError("alternative mismatch")
            payload["parakeet"] = other["parakeet"]["text"]
            payload["whisper_beams"] = other["nbest"]["nbest"]
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        try:
            result = llm.chat(
                messages,
                MODEL,
                tag=TAG,
                budget_usd=budget,
                temperature=0,
                max_tokens=2048,
                response_schema=SCHEMA,
                reasoning={"effort": "low"},
                timeout=60,
            )
            obj = json.loads(result.text)
            if (
                set(obj) != {"transcript"}
                or not isinstance(obj["transcript"], str)
                or not obj["transcript"].strip()
            ):
                raise ValueError("invalid result")
            text, status, cost = obj["transcript"], "ok", result.cost_usd
        except Exception as exc:  # noqa: BLE001 - full denominator and no retry
            text, status, cost = raw["heard_text"], type(exc).__name__, None
        return {
            "id": item["id"],
            "cohort": raw["cohort"],
            "status": status,
            "text": text,
            "metrics": score_text(item["text"], text, item["target_terms"], inventory).to_dict(),
            "latency_ms": 0,
            "cost_usd": cost,
            "prompt": messages,
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(infer, job) for job in selected if job[0]["id"] not in done]
        for future in as_completed(futures):
            row = future.result()
            append(output, row)
            print(
                json.dumps(
                    {
                        "id": row["id"],
                        "status": row["status"],
                        "hits": row["metrics"]["target_hits"],
                    }
                ),
                flush=True,
            )
    summary = summarize(read(output))
    summary["latency_scope"] = "not measured in this validity-only audit; zero fields are sentinels"
    write(output.with_suffix(".summary.json"), summary)


def memorize(_):
    _, selected = sources("fresh", "test")
    candidates = {}
    for item, raw, _ in selected:
        if raw["cohort"] != "lexical":
            continue
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", item["text"]) if len(s.split()) >= 12]
        if sentences:
            candidates.setdefault(raw["record"]["source_id"], []).append((item["id"], sentences[0]))
    chosen = []
    # Source-balanced fixed selection, then fill deterministically to exactly20.
    for sid, rows in sorted(candidates.items()):
        chosen.extend(rows[i] for i in np.linspace(0, len(rows) - 1, min(5, len(rows)), dtype=int))
    seen = {uid for uid, _ in chosen}
    for rows in candidates.values():
        for pair in rows:
            if len(chosen) >= 20:
                break
            if pair[0] not in seen:
                chosen.append(pair)
                seen.add(pair[0])
    chosen = chosen[:20]
    output = OUT / "memorization.jsonl"
    done = {r["id"] for r in read(output)} if output.exists() else set()
    write(
        OUT / "memorization-selection.json",
        {
            "ids": [uid for uid, _ in chosen],
            "source_balanced": True,
            "min_sentence_words": 12,
            "prompt_contains_no_lecture_identity": True,
        },
    )
    budget = json.loads((OUT / "protocol.json").read_text())["tag_cap"]
    schema = {
        "type": "object",
        "properties": {"completion": {"type": "string"}},
        "required": ["completion"],
        "additionalProperties": False,
    }
    for uid, sentence in chosen:
        if uid in done:
            continue
        tokens = list(re.finditer(r"\S+", sentence))
        split = len(tokens) // 2
        prefix, expected = (
            sentence[: tokens[split].start()].rstrip(),
            sentence[tokens[split].start() :],
        )
        messages = [
            {
                "role": "system",
                "content": "Complete this human speech sentence fragment. Return only the missing continuation, without repeating the supplied prefix, in the completion field. Do not explain.",
            },
            {"role": "user", "content": prefix},
        ]
        try:
            result = llm.chat(
                messages,
                MODEL,
                tag=TAG,
                budget_usd=budget,
                max_tokens=512,
                temperature=0,
                response_schema=schema,
                reasoning={"effort": "low"},
                timeout=60,
            )
            completion = json.loads(result.text)["completion"].strip()
            status = "ok"
        except Exception as exc:  # noqa: BLE001 - probe failure, no retry
            completion, status = "", type(exc).__name__
        append(
            output,
            {
                "id": uid,
                "prefix": prefix,
                "expected": expected,
                "completion": completion,
                "status": status,
                "verbatim": completion == expected,
                "word_exact": normalize_words(completion) == normalize_words(expected),
                "longest_tail_ngram": longest_ngram(
                    normalize_words(completion), normalize_words(expected)
                )["length"],
                "prompt": messages,
            },
        )
    rows = read(output)
    write(
        OUT / "memorization-summary.json",
        {
            "attempted": len(rows),
            "successful": sum(r["status"] == "ok" for r in rows),
            "verbatim": sum(r["verbatim"] for r in rows),
            "normalized_word_exact": sum(r["word_exact"] for r in rows),
            "tail_ge6": sum(r["longest_tail_ngram"] >= 6 for r in rows),
            "maximum_tail_ngram": max(r["longest_tail_ngram"] for r in rows),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["audit", "collect", "raw", "ensemble", "memorize"])
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = OUT / "protocol.json"
    if not protocol.exists():
        spent = sum(r.get("cost_usd", 0) for r in read(llm.LEDGER) if r.get("tag") == TAG)
        write(
            protocol,
            {
                "start_spend": spent,
                "tag_cap": min(4.5, spent + 1),
                "additional_spend_cap": 1,
                "matched_raw_only": True,
                "requested_no_context_ensemble": "actual Whisper five-best + independent Parakeet, no hints",
            },
        )
    if args.action in {"raw", "ensemble"}:
        correct(args)
    else:
        globals()[args.action](args)


if __name__ == "__main__":
    main()
