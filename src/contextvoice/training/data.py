"""Turn saved DEV ASR hypotheses into reference-free features and safe labels."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from contextvoice.eval.metrics import contains_term, score_text
from contextvoice.fusion import fuse_no_phones
from contextvoice.types import ContextBundle, Term, Transcript, WordHyp

from .features import extract_features
from .model import DecisionModel


@dataclass
class Utterance:
    key: str
    row: dict
    transcript: Transcript
    context: ContextBundle
    source_group: str
    speaker: str


def load_utterances(
    predictions: str | Path,
    dataset: str | Path,
    *,
    context_view: str = "production",
    backend: str | None = None,
    dev_only: bool = True,
) -> tuple[list[Utterance], dict]:
    dataset = Path(dataset)
    manifest_path = dataset if dataset.is_file() else dataset / "manifest.jsonl"
    root = manifest_path.parent
    manifest = {
        r["id"]: r
        for r in (
            json.loads(line)
            for line in manifest_path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        )
    }
    contexts = {}
    result, skipped = [], Counter()
    seen = set()
    for line in Path(predictions).read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        item = manifest.get(row["id"])
        if item is None:
            skipped["unmatched_id"] += 1
            continue
        if dev_only and item.get("split") not in {"dev", "train", "validation", "calibration"}:
            skipped["heldout_split"] += 1
            continue
        if backend is not None and row.get("backend", backend) != backend:
            skipped["other_backend"] += 1
            continue
        if row.get("status", "ok") != "ok":
            skipped["failed_asr"] += 1
            continue
        # paired exports repeat ASR under multiple decision/context views.
        if "decision" in row and row["decision"] != "off":
            skipped["decision_on"] += 1
            continue
        if row["id"] in seen:
            raise ValueError("duplicate successful utterance in hypotheses input")
        seen.add(row["id"])
        ctx_id = item["context_id"]
        if ctx_id not in contexts:
            value = json.loads(
                (root / "contexts" / f"{ctx_id}.json").read_text(encoding="utf-8-sig")
            )
            contexts[ctx_id] = ContextBundle(
                terms=[Term(**t) for t in value.get("terms", [])],
                summary=value.get("summary", ""),
                snippets=value.get("snippets", []),
            )
        base = row.get("transcript") or row.get("base_transcript")
        heard = row.get("heard_text") if "heard_text" in row else row.get("hypothesis")
        if base:
            transcript = Transcript(
                text=base["text"],
                words=[WordHyp(**w) for w in base.get("words", [])],
                engine=base.get("engine", "saved"),
                latency_ms=base.get("latency_ms", 0),
            )
        elif isinstance(heard, str):
            transcript = Transcript(heard, engine=row.get("backend", "saved"))
        else:
            raise ValueError("successful ASR row requires heard text")
        source_group = (
            item.get("source_group")
            or item.get("source_id")
            or item.get("session")
            or item.get("talk_id")
            or (ctx_id if "synth" in item.get("source", "").casefold() else item.get("source"))
        )
        if not source_group or not item.get("speaker"):
            raise ValueError("source group and speaker required for independent partitions")
        item = {**item, "audio_sha256": row.get("audio_sha256", item.get("audio_sha256"))}
        key = f"{root.name}:{item['id']}:{row.get('backend', backend or 'saved')}:{context_view}"
        result.append(
            Utterance(
                key, item, transcript, contexts[ctx_id], str(source_group), str(item["speaker"])
            )
        )
    return result, {
        "loaded": len(result),
        "skipped": dict(skipped),
        "predictions": str(predictions),
        "manifest": str(manifest_path),
        "predictions_sha256": hashlib.sha256(Path(predictions).read_bytes()).hexdigest(),
    }


def partition_dev(utterances: list[Utterance]) -> tuple[dict[str, list[Utterance]], dict]:
    """Assign source AND speaker independently; drop crossed cells, never leak.

    Sorted identities make this deterministic and independent of labels/features.
    At least three distinct sources and speakers are needed. Shared corpus/TTS
    engine is not a source group; repository, talk/session or document is.
    """
    sources = sorted({u.source_group for u in utterances})
    speakers = sorted({u.speaker for u in utterances})
    if len(sources) < 3 or len(speakers) < 3:
        raise ValueError("need >=3 source groups and >=3 speakers for strict three-way split")

    def assign(values: list[str]) -> dict[str, str]:
        n_hold = max(1, len(values) // 3)
        return {
            value: (
                "train"
                if i < len(values) - 2 * n_hold
                else "calibration"
                if i < len(values) - n_hold
                else "validation"
            )
            for i, value in enumerate(values)
        }

    source_roles, speaker_roles = assign(sources), assign(speakers)
    partitions = {"train": [], "calibration": [], "validation": []}
    discarded = 0
    for utterance in utterances:
        source_role, speaker_role = (
            source_roles[utterance.source_group],
            speaker_roles[utterance.speaker],
        )
        if source_role == speaker_role:
            partitions[source_role].append(utterance)
        else:
            discarded += 1
    return partitions, {
        "source_roles": source_roles,
        "speaker_roles": speaker_roles,
        "crossed_source_speaker_rows_discarded": discarded,
        "utterances_by_role": {role: len(rows) for role, rows in partitions.items()},
    }


def make_examples(utterances: list[Utterance]) -> list[dict]:
    examples = []
    for utterance in utterances:
        row, ctx, transcript = utterance.row, utterance.context, utterance.transcript
        rich = fuse_no_phones(transcript, ctx)
        offset = 0
        inventory = [t.text for t in ctx.terms]
        base_metrics = score_text(
            row["text"], transcript.text, row.get("target_terms", []), inventory
        )
        for i, span in enumerate(rich.spans):
            candidates = {c.text: c for c in span.candidates if c.text != span.heard}
            for candidate in candidates.values():
                replaced = (
                    transcript.text[:offset]
                    + candidate.text
                    + transcript.text[offset + len(span.heard) :]
                )
                after = score_text(row["text"], replaced, row.get("target_terms", []), inventory)
                safe = (
                    contains_term(row["text"], candidate.text)
                    and after.word_errors <= base_metrics.word_errors
                    and after.target_hits >= base_metrics.target_hits
                    and not (set(after.false_terms) - set(base_metrics.false_terms))
                )
                examples.append(
                    {
                        "span_id": f"{utterance.key}:{i}",
                        "candidate": candidate.text,
                        "features": extract_features(
                            span, candidate, ctx, transcript=transcript.text
                        ),
                        "label": int(safe),
                        "split": row["split"],
                        "utterance_id": f"{row.get('source', '')}:{row['id']}",
                        "source_group": utterance.source_group,
                        "speaker": utterance.speaker,
                        "audio_sha256": row.get("audio_sha256"),
                    }
                )
            offset += len(span.heard)
    return examples


def evaluate_text(utterances: list[Utterance], model: DecisionModel) -> dict:
    totals = {name: Counter() for name in ("raw", "conservative", "eager", "trained")}
    for utterance in utterances:
        transcript, ctx, row = utterance.transcript, utterance.context, utterance.row
        rich = fuse_no_phones(transcript, ctx)
        eager, trained = [], []
        for span in rich.spans:
            alternatives = [c for c in span.candidates if c.text != span.heard]
            eager.append(alternatives[0].text if alternatives else span.heard)
            trained.append(
                model.decide(span, span.candidates, ctx, transcript=transcript.text)["text"]
            )
        hypotheses = {
            "raw": transcript.text,
            "conservative": rich.plain(),
            "eager": "".join(eager),
            "trained": "".join(trained),
        }
        for name, text in hypotheses.items():
            metrics = score_text(
                row["text"], text, row.get("target_terms", []), [t.text for t in ctx.terms]
            )
            totals[name].update(
                {
                    "utterances": 1,
                    "target_hits": metrics.target_hits,
                    "target_count": metrics.target_count,
                    "term_fa": metrics.term_fa,
                    "word_errors": metrics.word_errors,
                    "reference_words": metrics.reference_words,
                }
            )
    return {
        name: {
            **counts,
            "term_acc": counts["target_hits"] / counts["target_count"]
            if counts["target_count"]
            else None,
            "wer": counts["word_errors"] / max(1, counts["reference_words"]),
        }
        for name, counts in totals.items()
    }
