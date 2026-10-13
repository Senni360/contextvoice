"""One untuned fresh219 replay of the DEV-frozen audio/phone candidate union."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from context_theory_s2 import RUN, digest, read, write
from context_union_s2 import evaluate, identity

from contextvoice.acoustic_verify.policy import verify
from contextvoice.asr.whisper import WhisperEngine
from contextvoice.context.audio_candidates import (
    AudioProposalConfig,
    AudioTermRetriever,
    acoustic_proposals,
    phone_proposals,
    uncertain_spans,
    union_proposals,
)
from contextvoice.eval.runner import load_audio
from contextvoice.types import ContextBundle, Term, Transcript, WordHyp

DATA = Path("D:/contextvoice-data/datasets/s2-hard-human-fresh-performance-v1")


def load_rows():
    manifest = {r["id"]: r for r in read(DATA / "manifest.jsonl")}
    lexical = {r["id"] for r in read(DATA / "technical-lexical-manifest.jsonl")}
    inventory = {r["id"]: r["context_terms"] for r in read(DATA / "fa-inventory.jsonl")}
    local = {
        r["id"]: r
        for r in read(
            "D:/contextvoice-data/runs/s2-eval/fresh-performance-code-v3-luna-v1/paired.jsonl"
        )
        if r["decision"] == "luna" and r["context"] == "production"
    }
    result = []
    for r in read(DATA / "hypotheses.jsonl"):
        if r["id"] not in lexical and r["cohort"] != "negative_control":
            continue
        item = manifest[r["id"]]
        c = r["context"]
        t = r["transcript"]
        ctx = ContextBundle(
            [Term(**x) for x in c["terms"]], c.get("snippets", []), c.get("summary", "")
        )
        tr = Transcript(t["text"], [WordHyp(**w) for w in t.get("words", [])])
        if r["status"] != "ok" or set(inventory[r["id"]]) != {x.text for x in ctx.terms}:
            raise ValueError("invalid frozen raw/context inventory")
        prior = local.get(r["id"])
        if prior and (prior["heard_text"] != tr.text or prior["audio_sha256"] != r["audio_sha256"]):
            raise ValueError("local comparator differs from raw")
        text = prior["text"] if prior and prior["status"] == "ok" else tr.text
        result.append(
            (item, tr, ctx, inventory[r["id"]], r["id"] in lexical, r["audio_sha256"], text)
        )
    if sum(bool(r[4]) for r in result) != 219:
        raise ValueError("fresh lexical denominator changed")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--freeze", type=Path, default=RUN / "round2/frozen.json")
    args = p.parse_args()
    if args.output.resolve().drive.upper() != "D:" or args.output.exists():
        p.error("choose new D: output")
    frozen = json.loads(args.freeze.read_text())
    if frozen["identity"] != identity():
        raise ValueError("frozen sources changed")
    with args.freeze.with_suffix(".fresh-started.json").open("x") as h:
        json.dump(
            {
                "started_utc": datetime.now(UTC).isoformat(),
                "freeze_sha256": digest(args.freeze),
                "output": str(args.output),
            },
            h,
        )
    args.output.mkdir(parents=True)
    cfg = AudioProposalConfig(**frozen["config"])
    inputs = load_rows()
    records, crops = [], []
    for item, tr, ctx, inventory, lexical, audio_sha, local_text in inputs:
        tick = perf_counter()
        audio, _ = load_audio(DATA / item["audio"])
        if hashlib.sha256((DATA / item["audio"]).read_bytes()).hexdigest() != audio_sha:
            raise ValueError("audio changed")
        spans = uncertain_spans(tr, ctx, cfg)
        spans = [
            s
            for s in spans
            if len(audio[int(s["audio_start"] * 16000) : int(s["audio_end"] * 16000)]) >= 320
        ]
        for s in spans:
            s["job_index"] = len(crops)
            crops.append(audio[int(s["audio_start"] * 16000) : int(s["audio_end"] * 16000)])
        records.append(
            {
                "id": item["id"],
                "split": "test",
                "lexical": lexical,
                "heard": tr.text,
                "reference": item["text"],
                "targets": item.get("target_terms", []),
                "inventory": inventory,
                "audio": str(DATA / item["audio"]),
                "audio_sha256": audio_sha,
                "local_text": local_text,
                "spans": spans,
                "base_proposals": acoustic_proposals(tr, ctx),
                "phone_proposals": phone_proposals(tr, ctx, spans, cfg),
                "cpu_proposal_ms": (perf_counter() - tick) * 1000,
            }
        )
    write(
        args.output / "protocol.json",
        {
            "scope": "fresh219 +20 controls; same DEV freeze, no tuning",
            "created_utc": datetime.now(UTC).isoformat(),
            "freeze_sha256": digest(args.freeze),
            "script_sha256": digest(__file__, True),
            "clips": len(records),
            "spans": len(crops),
            "oracle_locations": False,
            "cloud_calls": 0,
            "dataset_sha256": {
                n: digest(DATA / n)
                for n in (
                    "manifest.jsonl",
                    "technical-lexical-manifest.jsonl",
                    "hypotheses.jsonl",
                    "fa-inventory.jsonl",
                )
            },
        },
    )
    print(f"fresh: {len(crops)} windows over {len(records)} clips", flush=True)
    retriever = AudioTermRetriever(cfg)
    retriever.prepare_terms([t.text for _, _, ctx, _, _, _, _ in inputs for t in ctx.terms])
    vectors = retriever.encode_crops(crops)
    for r, (_, tr, ctx, _, _, _, _) in zip(records, inputs):
        r["audio_proposals"] = retriever.rank(
            tr, ctx, r["spans"], [vectors[s["job_index"]] for s in r["spans"]]
        )
        r["all_proposals"] = union_proposals(
            r["base_proposals"], r["phone_proposals"], r["audio_proposals"]
        )
    write(
        args.output / "embedding-latency.json",
        {
            "parameters": retriever.parameter_count,
            "batches": retriever.latencies,
            "leases_seconds": retriever.lease_times,
            "peak_torch_allocated_bytes": retriever.peak_vram_bytes,
        },
    )
    retriever.close()
    engine = WhisperEngine(local_files_only=True, lock_timeout=-1)
    cursor = 0
    with (args.output / "records.jsonl").open("x", encoding="utf-8") as h:
        while cursor < len(inputs):
            with engine.session():
                began = perf_counter()
                while cursor < len(inputs) and perf_counter() - began < 45:
                    r = records[cursor]
                    _, tr, ctx, _, _, _, _ = inputs[cursor]
                    proposed = [x for x in r["all_proposals"] if x["phone_distance"] <= 0.42]
                    audio, _ = load_audio(Path(r["audio"]))
                    scored = verify(audio, tr, ctx, engine._ensure_backend(), proposed=proposed)
                    r["scoring_ms"] = scored.timings_ms["scoring"]
                    idx = {(x["start"], x["end"], x["candidate"]): x for x in scored.proposals}
                    for group in (
                        "base_proposals",
                        "phone_proposals",
                        "audio_proposals",
                        "all_proposals",
                    ):
                        r[group] = [
                            {**x, **idx.get((x["start"], x["end"], x["candidate"]), {})}
                            for x in r[group]
                        ]
                    h.write(json.dumps(r, allow_nan=False) + "\n")
                    h.flush()
                    cursor += 1
            print(f"fresh scored {cursor}/{len(inputs)}, GPU released", flush=True)
    summary = {}
    for name, policy in frozen["policies"].items():
        summary[name], out = evaluate(records, policy)
        write(args.output / (name + "-outputs.json"), out)
        # Raw-only rescue is the user's supplied 139/237 FA14 comparator. The
        # saved-local augmentation baseline is different and reported separately.
        raw_records = [{**r, "local_text": r["heard"]} for r in records]
        summary[name + "_rescue"], out = evaluate(raw_records, policy)
        write(args.output / (name + "-rescue-outputs.json"), out)
    write(args.output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
