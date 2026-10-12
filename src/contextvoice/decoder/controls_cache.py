"""Read genuine baseline StageCache envelopes without running acoustic engines."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from ._chat import strict_json
from .experiment import parse_acoustic_phones, parse_transcript


def canonical_digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_stage(path: Path, stage: str, audio_sha256: str) -> dict:
    """Verify schema, key, payload, context independence and acoustic provenance."""
    raw = strict_json(path.read_text(encoding="utf-8"))
    inputs = raw.get("key_inputs", {})
    if (
        type(raw.get("schema")) is not int
        or raw["schema"] != 1
        or type(inputs.get("schema")) is not int
        or inputs["schema"] != 1
        or inputs.get("stage") != stage
        or inputs.get("audio_sha256") != audio_sha256
        or inputs.get("audio_contract") != "mono_float32_16000"
        or inputs.get("context") is not None
        or "context" not in inputs
        or path.stem != canonical_digest(inputs)
        or raw.get("payload_sha256") != canonical_digest(raw.get("result"))
    ):
        raise ValueError("invalid independent acoustic cache envelope")
    identity = inputs.get("identity", {})
    if not identity.get("model") or not identity.get("implementation"):
        raise ValueError("missing acoustic model/implementation identity")
    elapsed = raw.get("observed_stage_wall_ms")
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("invalid recorded acoustic timing")
    if stage == "phones":
        parse_acoustic_phones(
            {"model_id": identity["model"], "audio_sha256": audio_sha256, "phones": raw["result"]},
            audio_sha256,
        )
    elif stage == "asr":
        transcript = parse_transcript({"transcript": raw["result"]})
        if not transcript.words:
            raise ValueError("native timed ASR words are required")
    else:
        raise ValueError("unsupported acoustic cache stage")
    return raw


def import_pair(row: dict, audio_path: Path, cache_root: Path) -> dict:
    """The unsafe source fusion hypothesis and all reference labels are ignored."""
    audio_sha = file_digest(audio_path)
    if row.get("status") != "ok" or row.get("audio_sha256") != audio_sha:
        raise ValueError("source row/audio mismatch or failed acoustic recording")
    if row.get("asr_context_applied") is not False:
        raise ValueError("context-conditioned ASR is not a matched independent baseline")
    envelopes, provenance = {}, {}
    for stage in ("asr", "phones"):
        key = row["stages"][stage]["key"]
        if (
            not isinstance(key, str)
            or len(key) != 64
            or any(c not in "0123456789abcdef" for c in key)
        ):
            raise ValueError("invalid acoustic cache key")
        path = cache_root / stage / f"{key}.json"
        raw = read_stage(path, stage, audio_sha)
        envelopes[stage] = raw
        provenance[stage] = {
            "path": str(path.resolve()),
            "sha256": file_digest(path),
            "key": key,
            "identity": raw["key_inputs"]["identity"],
            "historical_stage_wall_ms": raw["observed_stage_wall_ms"],
            "created_at": raw["created_at"],
        }
    return {
        "id": row["id"],
        "status": "ok",
        "audio_sha256": audio_sha,
        "audio_path": str(audio_path.resolve()),
        "transcript": envelopes["asr"]["result"],
        "recognized_phones": {
            "audio_sha256": audio_sha,
            "model_id": envelopes["phones"]["key_inputs"]["identity"]["model"],
            "phones": envelopes["phones"]["result"],
        },
        "input_provenance": provenance,
    }
