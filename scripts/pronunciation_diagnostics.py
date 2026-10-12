"""DEV-only replay of saved recognized phones/ASR; no audio/model inference.

G2P is used only by PhoneLexicon on context candidates. Reference text and target
terms are read only for reporting after candidate search. Test rows are excluded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from contextvoice.context import load_context
from contextvoice.context.pronunciation import enrich_context
from contextvoice.fusion import fuse_no_phones
from contextvoice.phonetics import PhoneLexicon
from contextvoice.types import Phone, PhoneSeq, Transcript, WordHyp

DATA = Path("D:/contextvoice-data")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def phone_sequence(row: dict) -> PhoneSeq:
    """Consume recognized phones only, ignoring any reference/diagnostic fields."""
    payload = row["phones"]
    phones = [Phone(**p) for p in payload["phones"]]
    if not phones:
        raise ValueError(f"empty recognized phone sequence: {row['id']}")
    previous = -math.inf
    for phone in phones:
        if (
            not phone.symbol
            or not all(math.isfinite(v) for v in (phone.start, phone.end, phone.prob))
            or phone.start < 0
            or phone.start < previous
            or phone.end <= phone.start
            or not 0 <= phone.prob <= 1
        ):
            raise ValueError(f"invalid recognized phone event: {row['id']}")
        previous = phone.start
    return PhoneSeq(phones, payload.get("engine", "saved"), payload.get("latency_ms", 0))


def verified_cache(path: Path, manifest: list[dict], dataset: Path) -> dict[str, dict]:
    rows = jsonl(path)
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("duplicate phone cache id")
    for utterance in manifest:
        row = by_id.get(utterance["id"])
        if row is None:
            raise ValueError(f"missing recognized phone cache: {utterance['id']}")
        if row.get("audio_sha256_format") != "encoded WAV file bytes":
            raise ValueError("phone cache must identify the encoded-WAV hash format")
        if sha256(dataset / utterance["audio"]) != row["audio_sha256"]:
            raise ValueError(f"audio hash mismatch: {utterance['id']}")
        if not all(row.get(key) for key in ("model_id", "model_revision", "model_sha256")):
            raise ValueError("missing recognized-phone model provenance")
        phone_sequence(row)
    return by_id


def dev_rows(manifest: list[dict]) -> list[dict]:
    return [row for row in manifest if row.get("split") == "dev"]


def match_record(match) -> dict:
    return {
        "text": match.text,
        "distance": match.distance,
        "candidate_ipa": match.ipa,
        "phone_start": match.phone_start,
        "phone_end": match.phone_end,
        "start": match.start,
        "end": match.end,
    }


def run(args: argparse.Namespace) -> dict:
    manifest_path = args.dataset / "manifest.jsonl"
    manifest = jsonl(manifest_path)
    recognized = verified_cache(args.phone_cache, manifest, args.dataset)
    selected = dev_rows(manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    contexts_dir = args.contexts or args.dataset / "contexts"
    bundles = {}
    coverage = []
    # Candidate generation is driven solely by saved contexts, before labels.
    for context_id in sorted({row["context_id"] for row in manifest}):
        path = contexts_dir / f"{context_id}.json"
        baseline = load_context(path)
        enriched = enrich_context(baseline)
        changes = [
            {"text": before.text, "before": before.spoken_forms, "after": after.spoken_forms}
            for before, after in zip(baseline.terms, enriched.terms, strict=True)
            if before.spoken_forms != after.spoken_forms
        ]
        coverage.append(
            {
                "context_id": context_id,
                "context_path": str(path),
                "context_sha256": sha256(path),
                "terms": len(baseline.terms),
                "changed_terms": len(changes),
                "added_forms": sum(len(c["after"]) - len(c["before"]) for c in changes),
                "changes": changes,
            }
        )
        bundles[context_id] = (baseline, enriched)
    (args.output / "candidate-coverage.json").write_text(
        json.dumps(coverage, indent=2), encoding="utf-8"
    )
    lexicons = {}
    records = []
    with (args.output / "ranking-examples.jsonl").open("w", encoding="utf-8") as stream:
        for row in selected:
            context_id = row["context_id"]
            if context_id not in lexicons:
                lexicons[context_id] = [PhoneLexicon(ctx) for ctx in bundles[context_id]]
            phones = phone_sequence(recognized[row["id"]])
            searches = []
            timings = []
            for lexicon in lexicons[context_id]:
                start = perf_counter()
                searches.append(
                    lexicon.search(
                        phones, top_k=lexicon.term_count, max_distance=1.0, substring=True
                    )
                )
                timings.append((perf_counter() - start) * 1000)
            # Labels are used here only to report ranks/retention, never for G2P.
            targets = []
            for text in row.get("target_terms", []):
                target = {"text": text}
                for name, ctx, matches in zip(
                    ("baseline", "enriched"), bundles[context_id], searches, strict=True
                ):
                    found = next(((i, m) for i, m in enumerate(matches, 1) if m.text == text), None)
                    target[name] = {
                        "retained": any(t.text == text for t in ctx.terms),
                        "rank": found[0] if found else None,
                        "distance": found[1].distance if found else None,
                    }
                targets.append(target)
            record = {
                "id": row["id"],
                "split": "dev",
                "context_id": context_id,
                "audio_sha256": recognized[row["id"]]["audio_sha256"],
                "recognized_phone_count": len(phones.phones),
                "targets": targets,
                "baseline_top10": [match_record(m) for m in searches[0][:10]],
                "enriched_top10": [match_record(m) for m in searches[1][:10]],
                "search_wall_ms": dict(zip(("baseline", "enriched"), timings, strict=True)),
            }
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            records.append(record)
            print(f"ranked {row['id']}", flush=True)
    replay = []
    selected_ids = {row["id"] for row in selected}
    for path in args.asr_rows:
        for row in jsonl(path):
            if row.get("split") != "dev" or row["id"] not in selected_ids:
                continue
            if row.get("status") != "ok" or not row.get("base_transcript"):
                continue
            if row.get("audio_sha256") != recognized[row["id"]]["audio_sha256"]:
                raise ValueError(f"saved ASR/phone audio hash mismatch: {row['id']}")
            base = row["base_transcript"]
            transcript = Transcript(
                text=base["text"],
                words=[WordHyp(**w) for w in base.get("words", [])],
                engine=base.get("engine", "saved"),
            )
            contexts = bundles[row["context_id"]]
            outputs = [fuse_no_phones(transcript, ctx).plain() for ctx in contexts]
            missing = [t for t in row["target_terms"] if t not in transcript.text]
            replay.append(
                {
                    "id": row["id"],
                    "split": "dev",
                    "asr_source": str(path),
                    "base": asdict(transcript),
                    "missing_targets_in_asr": missing,
                    "baseline_alias_output": outputs[0],
                    "enriched_alias_output": outputs[1],
                    "target_hits": [sum(t in out for t in row["target_terms"]) for out in outputs],
                    "target_count": len(row["target_terms"]),
                }
            )
    (args.output / "saved-asr-replay.json").write_text(
        json.dumps(replay, indent=2), encoding="utf-8"
    )
    targets = [target for record in records for target in record["targets"]]
    summary = {
        "purpose": "DEV/exploratory candidate coverage and ranking; not a held-out quality claim",
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "contexts": str(contexts_dir),
        "phone_cache": str(args.phone_cache),
        "phone_cache_sha256": sha256(args.phone_cache),
        "phone_cache_rows": len(recognized),
        "manifest_splits": dict(Counter(r.get("split") for r in manifest)),
        "ranked_dev_rows": len(records),
        "excluded_non_dev_rows": len(manifest) - len(selected),
        "recognized_models": sorted({r["model_id"] for r in recognized.values()}),
        "recognized_revisions": sorted({r["model_revision"] for r in recognized.values()}),
        "recognized_devices": sorted({r["device"] for r in recognized.values()}),
        "context_terms": sum(c["terms"] for c in coverage),
        "changed_context_terms": sum(c["changed_terms"] for c in coverage),
        "added_forms": sum(c["added_forms"] for c in coverage),
        "dev_target_occurrences": len(targets),
        "retained_target_occurrences": sum(t["enriched"]["retained"] for t in targets),
        "target_ranks_improved": sum(
            t["baseline"]["rank"] is not None
            and t["enriched"]["rank"] is not None
            and t["enriched"]["rank"] < t["baseline"]["rank"]
            for t in targets
        ),
        "target_distance_improved": sum(
            t["baseline"]["distance"] is not None
            and t["enriched"]["distance"] is not None
            and t["enriched"]["distance"] < t["baseline"]["distance"] - 1e-9
            for t in targets
        ),
        "saved_asr_dev_rows": len(replay),
        "saved_asr_outputs_changed": sum(
            r["baseline_alias_output"] != r["enriched_alias_output"] for r in replay
        ),
        "saved_asr_target_hits": [sum(r["target_hits"][i] for r in replay) for i in (0, 1)],
        "saved_asr_target_count": sum(r["target_count"] for r in replay),
        "phoneme_quality": "unmeasured; no independent phone reference labels",
        "asr_quality": "not remeasured; saved DEV rows replayed with exact alias fusion only",
        "caveats": [
            "CPU ONNX recognized phones over synthetic Kokoro WAVs, not human speech",
            "whole-utterance substring ranks favor short candidates and are not span accuracy",
            "G2P applied only to context candidates, never reference/audio labels",
            "no ASR/recognizer/model/GPU/LLM/network calls; no held-out rows ranked",
            "context retention is unchanged by pronunciation enrichment",
        ],
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=DATA / "runs/baselines-real/freeze-wave1/synth-coding-pilot"
    )
    parser.add_argument("--contexts", type=Path, default=None)
    parser.add_argument(
        "--phone-cache", type=Path, default=DATA / "runs/phonetics-real/pilot-phones.jsonl"
    )
    parser.add_argument(
        "--asr-rows",
        type=Path,
        nargs="*",
        default=[
            DATA
            / "runs/baselines-real/pilot-whisper-phones-replay-v2-dev/synth-coding-pilot--fusion.jsonl",
            DATA
            / "runs/baselines-real/pilot-parakeet-phones-replay-v2-dev/synth-coding-pilot--fusion.jsonl",
        ],
    )
    parser.add_argument("--output", type=Path, default=Path("D:/runs/pronunciations/pilot-dev"))
    print(json.dumps(run(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()
