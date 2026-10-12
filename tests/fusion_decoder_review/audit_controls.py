"""Replay recorded ASR against fixed contexts, without audio/model/LLM inference.

References and targets enter scoring only after fusion. No phones are fabricated.
Artifacts must stay on D:. Snapshot source bytes so growing recordings are safe.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from contextvoice.decoder import ConstrainedSpanDecoder
from contextvoice.eval.metrics import score_text
from contextvoice.fusion import FusionConfig, fuse_no_phones
from contextvoice.types import ContextBundle, Term, Transcript, WordHyp


def jsonl_bytes(data):
    return [json.loads(line) for line in data.decode("utf-8-sig").splitlines() if line.strip()]


def summarize(rows):
    result = {}
    for method in ("asr", "mapping", "mapping_decode", "asr_only"):
        scores = [r[method]["metrics"] for r in rows]
        hits = sum(s["target_hits"] for s in scores)
        targets = sum(s["target_count"] for s in scores)
        false = sum(s["term_fa"] for s in scores)
        errors = sum(s["word_errors"] for s in scores)
        words = sum(s["reference_words"] for s in scores)
        result[method] = {
            "utterances": len(rows),
            "term_hits": hits,
            "term_targets": targets,
            "term_accuracy": hits / targets if targets else None,
            "false_terms": false,
            "term_fa_per_utterance": false / len(rows) if rows else None,
            "word_errors": errors,
            "reference_words": words,
            "wer": errors / words if words else None,
            "changed_utterances": sum(r[method]["text"] != r["asr"]["text"] for r in rows),
        }
    return result


def no_chat(*args, **kwargs):
    raise AssertionError("no-phone replay must never call an LLM")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path("D:/contextvoice-data/datasets/coding-controls")
    )
    parser.add_argument(
        "--recordings",
        type=Path,
        default=Path("D:/contextvoice-data/runs/decoder-real/controls-nbest.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("D:/contextvoice-data/runs/review-fusion-decoder/controls-replay.json"),
    )
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(Path("D:/contextvoice-data").resolve()):
        parser.error("outputs must be under D:/contextvoice-data")
    raw = args.recordings.read_bytes()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    snapshot = args.output.with_suffix(".source.jsonl")
    if snapshot.resolve() != args.recordings.resolve():
        snapshot.write_bytes(raw)
    records = jsonl_bytes(raw)
    manifests, manifest_hashes, contexts = {}, {}, {}
    for variant in ("project", "homophones", "unrelated", "none"):
        path = args.dataset / f"manifest.{variant}.jsonl"
        data = path.read_bytes()
        manifest_hashes[variant] = hashlib.sha256(data).hexdigest()
        manifests[variant] = {r["id"]: r for r in jsonl_bytes(data)}
        for row in manifests[variant].values():
            context_id = row["context_id"]
            if context_id not in contexts:
                path = (args.dataset / "contexts" / f"{context_id}.json").resolve()
                if not path.is_relative_to((args.dataset / "contexts").resolve()):
                    raise ValueError("unsafe context path")
                context_raw = json.loads(path.read_text(encoding="utf-8-sig"))
                contexts[context_id] = ContextBundle(
                    terms=[Term(**t) for t in context_raw.get("terms", [])],
                    snippets=context_raw.get("snippets", []),
                    summary=context_raw.get("summary", ""),
                )
    grouped, rows, skipped = defaultdict(list), [], []
    engine = ConstrainedSpanDecoder(chat_fn=no_chat, g2p=lambda _: "")
    for record in records:
        if record.get("status") != "ok":
            skipped.append({"id": record["id"], "status": record.get("status")})
            continue
        baseline = record["transcript"]
        source = Transcript(
            baseline["text"],
            [WordHyp(**w) for w in baseline.get("words", [])],
            engine=baseline.get("engine", ""),
            nbest=[tuple(v) for v in baseline.get("nbest", [])],
        )
        audio_path = args.dataset / manifests["project"][record["id"]]["audio"]
        actual_hash = hashlib.sha256(audio_path.read_bytes()).hexdigest()
        if actual_hash != record["audio_sha256"]:
            raise ValueError("recorded audio hash mismatch")
        for variant, manifest in manifests.items():
            row = manifest[record["id"]]
            ctx = contexts[row["context_id"]]
            rich = fuse_no_phones(source, ctx)
            decoded = engine.decode(rich, ctx)
            if decoded.status != "abstained:no_admissible_choices":
                raise AssertionError("no-phone replay unexpectedly attempted decoder choices")
            predictions = {
                "asr": source.text,
                "mapping": rich.plain(),
                "mapping_decode": decoded.rich.plain(),
                "asr_only": fuse_no_phones(
                    source, ctx, config=FusionConfig(exact_mappings=False)
                ).plain(),
            }
            # Reference/targets are read for scoring only; never enter inference.
            output = {
                "id": row["id"],
                "variant": variant,
                "split": row["split"],
                "reference": row["text"],
                "target_terms": row["target_terms"],
                "audio_sha256_verified": actual_hash,
                "decoder_status": decoded.status,
            }
            for method, text in predictions.items():
                output[method] = {
                    "text": text,
                    "metrics": score_text(
                        row["text"], text, row["target_terms"], [t.text for t in ctx.terms]
                    ).to_dict(),
                }
            rows.append(output)
            grouped[f"{variant}/all"].append(output)
            grouped[f"{variant}/{row['split']}"].append(output)
            if not row["target_terms"]:
                grouped[f"{variant}/no_targets"].append(output)
    report = {
        "label": "recorded real synthetic-audio ASR; no-phone lexical fusion replay",
        "recordings": str(args.recordings),
        "recordings_sha256": hashlib.sha256(raw).hexdigest(),
        "recordings_snapshot": str(snapshot),
        "code_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                Path(__file__),
                Path(__file__).parents[2] / "src/contextvoice/fusion/matcher.py",
                Path(__file__).parents[2] / "src/contextvoice/fusion/config.py",
                Path(__file__).parents[2] / "src/contextvoice/fusion/policy.py",
                Path(__file__).parents[2] / "src/contextvoice/decoder/spans.py",
                Path(__file__).parents[2] / "src/contextvoice/eval/metrics.py",
            )
        },
        "records_snapshot": len(records),
        "manifest_sha256": manifest_hashes,
        "selection": "all successful rows in recorded source snapshot; source subset is not random",
        "phones": "none; no acoustic-fusion evaluation",
        "llm_calls": 0,
        "spend_usd": 0,
        "summaries": {key: summarize(value) for key, value in grouped.items()},
        "rows": rows,
        "skipped": skipped,
    }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "records_snapshot": len(records),
                "summaries": {
                    key: value for key, value in report["summaries"].items() if key.endswith("/all")
                },
                "skipped": skipped,
                "output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
