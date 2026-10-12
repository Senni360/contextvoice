"""CPU replay checks for acoustic-only DEV selection; no recognizer imports."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, replace
from itertools import pairwise, product
from pathlib import Path

from contextvoice.types import Phone, PhoneSeq, Transcript, WordHyp

from .config import FusionConfig
from .matcher import _phone_evidence, _timing, _tokens

ACOUSTIC_FIELDS = frozenset(
    {
        "max_asr_confidence",
        "max_phone_distance",
        "min_replace_score",
        "min_phone_coverage",
        "min_acoustic_gain",
    }
)


def byte_digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def object_digest(value) -> str:
    # Match the independently owned baseline StageCache wire format.
    return byte_digest(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    )


def strict_json(raw: bytes):
    def pairs(entries):
        result = {}
        for key, value in entries:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject(value):
        raise ValueError(f"nonfinite JSON number: {value}")

    return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=pairs, parse_constant=reject)


def acoustic_grid() -> list[FusionConfig]:
    """Original grid plus three sparse-CTC coverage levels declared on DEV.

    First setting is the original strict default, which wins exact objective ties.
    """
    return [
        replace(
            FusionConfig(),
            max_asr_confidence=c,
            max_phone_distance=d,
            min_replace_score=s,
            min_phone_coverage=p,
            min_acoustic_gain=g,
        )
        for c, d, s, p, g in product(
            (0.65, 0.45), (0.20, 0.10), (0.82, 0.88), (0.50, 0.75, 0.05, 0.15, 0.30), (0.04, 0.08)
        )
    ]


def locked_config(value: dict) -> FusionConfig:
    value = dict(value)
    if "ambiguous_spoken_forms" in value:
        value["ambiguous_spoken_forms"] = tuple(value["ambiguous_spoken_forms"])
    config = FusionConfig(**value)
    defaults = asdict(FusionConfig())
    if any(
        asdict(config)[key] != val for key, val in defaults.items() if key not in ACOUSTIC_FIELDS
    ):
        raise ValueError("acoustic calibration cannot change semantic or search policy")
    return config


def load_stage(root: Path, stage: str, key: str, audio_sha: str) -> tuple[object, dict, bytes]:
    if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("invalid cache key")
    path = root / stage / f"{key}.json"
    raw = path.read_bytes()
    item = strict_json(raw)
    inputs = item["key_inputs"]
    if (
        item.get("schema") != 1
        or inputs.get("schema") != 1
        or inputs.get("stage") != stage
        or inputs.get("audio_sha256") != audio_sha
        or inputs.get("audio_contract") != "mono_float32_16000"
        or inputs.get("context") is not None
        or object_digest(inputs) != key
        or object_digest(item["result"]) != item.get("payload_sha256")
    ):
        raise ValueError("invalid StageCache identity, audio, context or payload digest")
    identity = inputs["identity"]
    if (
        not identity.get("model")
        or not identity.get("implementation")
        or not identity.get("dependencies")
        or not (identity.get("backend") or identity.get("engine"))
    ):
        raise ValueError("StageCache requires complete model/implementation provenance")
    if stage == "phones":
        # Require a pinned independent acoustic model, not lexical G2P output.
        model = identity["model"].replace("\\", "/")
        revision = identity.get("model_revision") or identity.get("revision")
        if "/snapshots/" in model:
            revision = model.split("/snapshots/")[-1].split("/")[0]
        if (
            identity["backend"] not in {"torch", "onnx", "onnxruntime"}
            or not revision
            or len(revision) != 40
            or any(c not in "0123456789abcdef" for c in revision)
        ):
            raise ValueError("phone cache requires pinned acoustic recognizer provenance")
    value = item["result"]
    if not value.get("engine"):
        raise ValueError("cache must identify engine")
    result = (
        Transcript(
            value["text"],
            [WordHyp(**word) for word in value["words"]],
            value["engine"],
            [tuple(n) for n in value.get("nbest", [])],
            value.get("latency_ms", 0),
        )
        if stage == "asr"
        else PhoneSeq(
            [Phone(**phone) for phone in value["phones"]],
            value["engine"],
            value.get("latency_ms", 0),
        )
    )
    return result, identity, raw


def timing_eligibility(
    transcript: Transcript, phones: PhoneSeq, duration: float, config: FusionConfig | None = None
) -> dict:
    """Report usable local windows, without truth labels or replacing CTC timings."""
    tokens = _tokens(transcript)
    valid_words = bool(transcript.words) and all(
        math.isfinite(w.start)
        and math.isfinite(w.end)
        and math.isfinite(w.prob)
        and 0 <= w.start < w.end <= duration + 0.05
        and 0 <= w.prob <= 1
        for w in transcript.words
    )
    valid_words = valid_words and all(
        right.start >= left.start and right.end >= left.end
        for left, right in pairwise(transcript.words)
    )
    aligned = bool(tokens) and all(t.word is not None for t in tokens)
    valid_phones = bool(phones.phones) and all(
        math.isfinite(p.start)
        and math.isfinite(p.end)
        and math.isfinite(p.prob)
        and 0 <= p.start < p.end <= duration + 0.05
        and 0 <= p.prob <= 1
        and bool(p.symbol.strip())
        for p in phones.phones
    )
    counts = {"timed_windows": 0, "low_confidence_windows": 0, "phone_supported_windows": 0}
    if valid_words and aligned and valid_phones:
        config = config or FusionConfig()
        for first in range(len(tokens)):
            for last in range(first, min(len(tokens), first + config.max_span_words)):
                if last > first and any(
                    c not in " \t"
                    for c in transcript.text[tokens[last - 1].end : tokens[last].start]
                ):
                    break
                timing = _timing(transcript, tokens, first, last)
                if timing is None:
                    continue
                counts["timed_windows"] += 1
                start, end, confidence = timing
                if confidence > config.max_asr_confidence:
                    continue
                counts["low_confidence_windows"] += 1
                if _phone_evidence(phones, start, end, config) is not None and all(
                    _phone_evidence(
                        phones,
                        transcript.words[i].start,
                        transcript.words[i].end,
                        config,
                        min_phones=1,
                    )
                    is not None
                    for i in {token.word for token in tokens[first : last + 1]}
                ):
                    counts["phone_supported_windows"] += 1
    return {
        "valid_word_timing": valid_words,
        "tokens_aligned": aligned,
        "valid_phone_timing": valid_phones,
        **counts,
    }


def require_complete_dev(records: list[dict], expected_ids: set[str]) -> dict:
    if (
        len(records) != len({r["id"] for r in records})
        or {r["id"] for r in records} != expected_ids
    ):
        raise ValueError("DEV cache coverage must exactly match complete marker/manifest")
    if any(r["manifest"]["split"] != "dev" for r in records):
        raise ValueError("acoustic selection requires DEV records only")
    positives = sum(bool(r["manifest"]["target_terms"]) for r in records)
    negatives = len(records) - positives
    eligible = [
        r
        for r in records
        if all(
            r["eligibility"][key]
            for key in ("valid_word_timing", "tokens_aligned", "valid_phone_timing")
        )
    ]
    if not positives or not negatives:
        raise ValueError("complete DEV must contain genuine positive and negative controls")
    if not any(r["manifest"]["target_terms"] for r in eligible) or not any(
        not r["manifest"]["target_terms"] for r in eligible
    ):
        raise ValueError("both positive and negative DEV need aligned ASR and recognized phones")
    return {
        "complete": True,
        "utterances": len(records),
        "positive_utterances": positives,
        "negative_utterances": negatives,
        "aligned_timed_phone_utterances": len(eligible),
        "phone_supported_utterances": sum(
            r["eligibility"]["phone_supported_windows"] > 0 for r in records
        ),
    }


def acoustic_objective(summary: dict, no_phones: dict) -> dict:
    recovered = summary["target_hits"] - no_phones["target_hits"]
    added_false = summary["false_terms"] - no_phones["false_terms"]
    return {
        "recovered_targets": recovered,
        "added_false_terms": added_false,
        "utility": recovered - 2 * added_false,
        "word_errors": summary["word_errors"],
    }


def select_trial(trials: list[dict], no_phones: dict) -> int | None:
    def key(i):
        objective = acoustic_objective(trials[i]["summary"], no_phones)
        return (-objective["utility"], objective["word_errors"], i)

    chosen = min(range(len(trials)), key=key)
    if key(chosen)[:2] > (0, no_phones["word_errors"]):
        return None  # Every acoustic candidate loses to the no-phone control.
    return chosen
