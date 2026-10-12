"""Bounded ablations. Only audio/context cross the stage boundary; truth stays here."""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import time
import uuid
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from contextvoice.types import ContextBundle, Phone, PhoneSeq, Term, Transcript, WordHyp

SCHEMA = 1
VARIANTS = (
    "plain",
    "hints",
    "aliases",
    "fusion",
    "acoustics",
    "decoder_nbest",
    "decoder_spans",
    "decoder_trie_plain",
    "decoder_trie",
    "resolver",
)
LLM_VARIANTS = {"decoder_nbest", "decoder_spans", "resolver"}
WER_NOTE = (
    "Primary WER uses written references. Identifier restoration may improve written WER "
    "while worsening spoken WER, or vice versa. Spoken WER is reported separately only "
    "where a spoken reference exists; do not compare unequal reference coverage."
)


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def file_digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def strict_json(text: str):
    def pairs(entries):
        output = {}
        for key, value in entries:
            if key in output:
                raise ValueError(f"duplicate JSON key: {key}")
            output[key] = value
        return output

    def constant(value):
        raise ValueError(f"non-finite JSON: {value}")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


def d_path(path: str | Path) -> Path:
    """All command-line output/cache locations must be absolute paths on D:."""
    path = Path(path).resolve()
    if path.drive.lower() != "d:":
        raise ValueError(f"output/cache must be on D:, got {path}")
    return path


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def safe_asset(root: Path, relative: str) -> Path:
    path = Path(relative)
    if not relative or path.is_absolute() or path.drive or ".." in path.parts:
        raise ValueError(f"unsafe dataset path: {relative}")
    result = (root / path).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError(f"dataset path escapes root: {relative}")
    return result


@dataclass(frozen=True)
class Record:
    """Scoring-side record; never passed to a model or pipeline."""

    id: str
    audio_path: Path
    context_path: Path | None
    reference: str
    target_terms: tuple[str, ...]
    context_id: str | None
    split: str | None
    spoken: str | None
    source: str | None
    speaker: str | None


def read_context(path: Path | None) -> ContextBundle | None:
    if path is None:
        return None
    data = strict_json(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or data.keys() - {"terms", "summary", "snippets"}:
        raise ValueError("context accepts only terms, summary and snippets; labels are forbidden")
    if not isinstance(data.get("summary", ""), str):
        raise TypeError("context summary must be a string")
    snippets = data.get("snippets", [])
    if not isinstance(snippets, list) or any(not isinstance(s, str) for s in snippets):
        raise ValueError("context snippets must be strings")
    entries = data.get("terms", [])
    if not isinstance(entries, list):
        raise TypeError("context terms must be a list")
    terms = []
    for entry in entries:
        if not isinstance(entry, dict) or entry.keys() - set(Term.__dataclass_fields__):
            raise ValueError("term accepts only shared Term fields")
        term = Term(**entry)
        if not isinstance(term.text, str) or not term.text or term.text != term.text.strip():
            raise ValueError("term text must be nonempty with no outer whitespace")
        if not isinstance(term.spoken_forms, list) or any(
            not isinstance(s, str) or not s.strip() for s in term.spoken_forms
        ):
            raise ValueError("spoken_forms must be nonempty strings")
        if (
            isinstance(term.weight, bool)
            or not isinstance(term.weight, (int, float))
            or not math.isfinite(term.weight)
            or term.weight < 0
        ):
            raise ValueError("term weight must be finite and nonnegative")
        if term.kind not in {"identifier", "file", "proper_noun", "jargon", "phrase", "other"}:
            raise ValueError("unknown term kind")
        if not isinstance(term.source, str) or (
            term.ipa is not None and not isinstance(term.ipa, str)
        ):
            raise ValueError("invalid term source/IPA")
        terms.append(term)
    return ContextBundle(terms, snippets, data.get("summary", ""))


def load_records(manifest: Path) -> tuple[list[Record], str]:
    """Validate the entire manifest/assets before any subset selection or inference."""
    manifest = manifest.resolve()
    raw = manifest.read_bytes()
    records, ids, contexts = [], set(), set()
    allowed = {
        "id",
        "audio",
        "text",
        "spoken",
        "context_id",
        "target_terms",
        "source",
        "speaker",
        "split",
        "duration_s",
    }
    for number, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        try:
            row = strict_json(line)
            if not isinstance(row, dict) or row.keys() - allowed:
                raise ValueError("manifest accepts only documented utterance fields")
            if not {"id", "audio", "text", "target_terms"} <= row.keys():
                raise ValueError("missing id/audio/text/target_terms")
            for key in ("id", "audio", "text"):
                if not isinstance(row[key], str) or (key != "text" and not row[key].strip()):
                    raise ValueError(f"invalid {key}")
            if row["id"] in ids:
                raise ValueError("duplicate utterance id")
            ids.add(row["id"])
            targets = row["target_terms"]
            if not isinstance(targets, list) or any(
                not isinstance(t, str) or not t or t != t.strip() for t in targets
            ):
                raise ValueError("invalid target_terms")
            if len(set(targets)) != len(targets):
                raise ValueError("duplicate target term")
            for term in targets:
                if not re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", row["text"]):
                    raise ValueError("target absent from written reference")
            context_id = row.get("context_id")
            if context_id is not None and (
                not isinstance(context_id, str)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", context_id)
            ):
                raise ValueError("unsafe context_id")
            audio = safe_asset(manifest.parent, row["audio"])
            if not audio.is_file():
                raise ValueError(f"missing audio: {audio}")
            context = (
                safe_asset(manifest.parent, f"contexts/{context_id}.json")
                if context_id is not None
                else None
            )
            if context is not None and context not in contexts:
                read_context(context)
                contexts.add(context)
            for key in ("spoken", "source", "speaker", "split"):
                if key in row and not isinstance(row[key], str):
                    raise ValueError(f"{key} must be a string when present")
            if "duration_s" in row and (
                isinstance(row["duration_s"], bool)
                or not isinstance(row["duration_s"], (int, float))
                or not math.isfinite(row["duration_s"])
                or row["duration_s"] <= 0
            ):
                raise ValueError("duration_s must be positive and finite")
            records.append(
                Record(
                    row["id"],
                    audio,
                    context,
                    row["text"],
                    tuple(targets),
                    context_id,
                    row.get("split"),
                    row.get("spoken"),
                    row.get("source"),
                    row.get("speaker"),
                )
            )
        except (ValueError, TypeError, OSError) as exc:
            raise ValueError(f"{manifest}:{number}: {exc}") from exc
    if not records:
        raise ValueError("empty manifest")
    # Adopt the canonical loader when available; never import another worktree.
    try:
        module = importlib.import_module("contextvoice.eval.manifest")
    except ModuleNotFoundError as exc:
        if exc.name not in {"contextvoice.eval", "contextvoice.eval.manifest"}:
            raise
    else:
        module.load_manifest(manifest)
    return records, hashlib.sha256(raw).hexdigest()


def select_records(
    records: list[Record],
    *,
    limit: int,
    seed: int = 0,
    splits: tuple[str, ...] = (),
    repos: tuple[str, ...] = (),
    per_repo: int | None = None,
) -> list[Record]:
    if (
        type(limit) is not int
        or limit < 1
        or (per_repo is not None and (type(per_repo) is not int or per_repo < 1))
    ):
        raise ValueError("limit and per_repo must be positive integers")
    selected = [
        r
        for r in records
        if (not splits or r.split in splits) and (not repos or r.context_id in repos)
    ]
    # Hash order is reproducible regardless of manifest order and Python RNG version.
    selected.sort(key=lambda r: (digest([seed, r.id]), r.id))
    counts, output = Counter(), []
    for record in selected:
        if per_repo is not None and counts[record.context_id] >= per_repo:
            continue
        counts[record.context_id] += 1
        output.append(record)
        if len(output) >= limit:
            break
    if not output:
        raise ValueError("no utterances match selection")
    return output


@dataclass(frozen=True)
class RunConfig:
    engine: str = "whisper"
    device: str = "cpu"
    model: str = "large-v3-turbo"
    phone_model: str = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
    phone_backend: str = "torch"
    context_policy: str = "ordinary"
    experiment_label: str | None = None
    trie_model: str = "tiny.en"
    seed: int = 0
    compute_type: str | None = None
    beam_size: int = 5
    cpu_threads: int | None = None
    downstream_hints: bool = False
    asr_options: dict = field(default_factory=dict)
    phone_options: dict = field(default_factory=dict)
    fusion_options: dict = field(default_factory=dict)
    decoder_options: dict = field(default_factory=dict)
    trie_strength: float = 2.0

    def __post_init__(self):
        if self.engine not in {"whisper", "parakeet"} or self.device not in {"cpu", "cuda"}:
            raise ValueError("engine must be whisper/parakeet; device must be cpu/cuda")
        if self.phone_backend not in {"torch", "onnx"}:
            raise ValueError("phone_backend must be torch/onnx")
        if self.context_policy not in {"ordinary", "strict", "diagnostic"}:
            raise ValueError("context_policy must be ordinary/strict/diagnostic")
        if self.context_policy == "diagnostic" and not self.experiment_label:
            raise ValueError("diagnostic context policy requires experiment_label")
        if self.phone_backend == "onnx" and self.device != "cpu":
            raise ValueError("ONNX phone backend is CPU-only")
        if type(self.seed) is not int or type(self.beam_size) is not int or self.beam_size < 1:
            raise ValueError("seed must be integer and beam_size positive")
        if self.cpu_threads is not None and (
            type(self.cpu_threads) is not int or not 1 <= self.cpu_threads <= 64
        ):
            raise ValueError("cpu_threads must be an integer in [1,64]")
        if self.cpu_threads is not None and self.device != "cpu":
            raise ValueError("cpu_threads is restricted to explicit CPU runs")
        if not math.isfinite(self.trie_strength) or not 0 <= self.trie_strength <= 10:
            raise ValueError("trie_strength must be in [0,10]")
        # These options are bounded JSON settings, never arbitrary injected backends.
        asr_allowed = (
            {"language", "vad_filter", "local_files_only", "max_context_terms"}
            if self.engine == "whisper"
            else {"quantization", "chunk_seconds"}
        )
        for options, allowed in (
            (self.asr_options, asr_allowed),
            (
                self.phone_options,
                {"threads", "chunk_seconds"}
                if self.phone_backend == "onnx"
                else {"local_files_only", "chunk_seconds", "gpu_timeout"},
            ),
            (
                self.fusion_options,
                {
                    "max_span_words",
                    "max_word_count_delta",
                    "max_terms",
                    "min_term_weight",
                    "max_asr_confidence",
                    "min_phone_confidence",
                    "min_phone_coverage",
                    "min_phones",
                    "max_phone_distance",
                    "min_lexical_similarity",
                    "min_word_count_similarity",
                    "min_acoustic_gain",
                    "min_candidate_score",
                    "min_replace_score",
                    "ambiguity_margin",
                    "max_alternatives",
                    "exact_mappings",
                    "mode",
                    "ambiguous_spoken_forms",
                },
            ),
        ):
            if not isinstance(options, dict) or options.keys() - allowed:
                raise ValueError(f"unsupported stage options: {options}")
        if self.decoder_options:
            raise ValueError("LLM decoder options disabled under the $0 authorization")
        digest(asdict(self))  # Reject NaN/non-JSON options.


class UnavailableVariant(ValueError):
    pass


def validate_variant(variant: str, config: RunConfig):
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant: {variant}")
    if variant in LLM_VARIANTS:
        raise UnavailableVariant(f"{variant} disabled: lead must separately authorize LLM work")
    if variant.startswith("decoder_trie") and config.device == "cuda":
        raise UnavailableVariant(
            "PyTorch trie GPU needs explicit later-lane authorization; CPU tiny permitted"
        )
    if config.engine == "parakeet" and (variant == "hints" or config.downstream_hints):
        raise UnavailableVariant("Parakeet is contextless; hints cannot be passed or measured")
    if variant.startswith("decoder_trie") and config.engine != "whisper":
        raise UnavailableVariant("trie decoder uses its own OpenAI Whisper backend")


def implementation_digest(*packages: str) -> str:
    """Fingerprint only this checkout's source, including shared contracts."""
    root = Path(__file__).resolve().parents[1] / "src" / "contextvoice"
    files = [root / "types.py", root / "config.py", root / "util.py"]
    for package in packages:
        files.extend(sorted((root / package).rglob("*.py")))
    return digest([(str(p.relative_to(root)), file_digest(p)) for p in files if p.is_file()])


def dependency_versions(names: tuple[str, ...]) -> dict:
    from importlib.metadata import PackageNotFoundError, version

    result = {}
    for name in names:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def assert_local_source():
    import contextvoice

    expected = Path(__file__).resolve().parents[1] / "src" / "contextvoice"
    imported = Path(contextvoice.__file__).resolve().parent
    if imported != expected:
        raise ValueError(f"PYTHONPATH must point to this worktree's src: {expected.parent}")


class RealStages:
    """Lazy adapters for the discovered APIs; no model loading in __init__."""

    def __init__(self, config: RunConfig):
        self.config = config
        self.engines = {}
        self.decoders = {}

    def identity(self, stage: str) -> dict:
        config = self.config
        if stage == "asr":
            return {
                "engine": config.engine,
                "model": config.model,
                "device": config.device,
                "compute_type": config.compute_type,
                "beam_size": config.beam_size,
                "cpu_threads": config.cpu_threads,
                "options": config.asr_options,
                "seed": config.seed,
                "implementation": implementation_digest("asr"),
                "dependencies": dependency_versions(
                    (
                        "numpy",
                        "torch",
                        "faster-whisper",
                        "ctranslate2",
                        "onnx-asr",
                        "onnxruntime-gpu",
                        "onnxruntime",
                        "soundfile",
                        "librosa",
                    )
                ),
            }
        if stage == "phones":
            return {
                "model": config.phone_model,
                "backend": config.phone_backend,
                "device": config.device,
                "options": config.phone_options,
                "seed": config.seed,
                "implementation": implementation_digest("phonetics"),
                "dependencies": dependency_versions(
                    ("numpy", "torch", "transformers", "onnxruntime", "soundfile", "librosa")
                ),
            }
        return {
            "model": config.trie_model,
            "device": config.device,
            "beam_size": config.beam_size,
            "strength": config.trie_strength if stage == "trie" else 0.0,
            "seed": config.seed,
            "implementation": implementation_digest("decoder"),
            "dependencies": dependency_versions(
                ("numpy", "torch", "openai-whisper", "soundfile", "librosa")
            ),
        }

    def _engine(self, key):
        if key not in self.engines:
            c = self.config
            if key == "asr":
                from contextvoice.asr import ParakeetEngine, WhisperEngine

                options = dict(c.asr_options)
                if c.engine == "whisper":
                    options.update(compute_type=c.compute_type, beam_size=c.beam_size)
                    if c.cpu_threads is not None:
                        # Harness-owned fixed configuration, never a CLI callback.
                        from faster_whisper import WhisperModel

                        options["backend_factory"] = partial(
                            WhisperModel, cpu_threads=c.cpu_threads, num_workers=1
                        )
                elif c.cpu_threads is not None:
                    import onnx_asr
                    import onnxruntime as ort

                    session_options = ort.SessionOptions()
                    session_options.intra_op_num_threads = c.cpu_threads
                    session_options.inter_op_num_threads = 1
                    session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                    options["backend_factory"] = partial(
                        onnx_asr.load_model, sess_options=session_options
                    )
                engine_type = WhisperEngine if c.engine == "whisper" else ParakeetEngine
                engine = engine_type(model=c.model, device=c.device, **options)
            elif key == "phones":
                if c.phone_backend == "onnx":
                    from contextvoice.phonetics.onnx_engine import OnnxPhonemeEngine

                    engine = OnnxPhonemeEngine(model_dir=c.phone_model, **c.phone_options)
                else:
                    from contextvoice.phonetics import PhonemeEngine

                    engine = PhonemeEngine(
                        model_id=c.phone_model, device=c.device, **c.phone_options
                    )
            else:
                from contextvoice.decoder.whisper_adapter import WhisperLogitsAdapter

                engine = WhisperLogitsAdapter(
                    model_name=c.trie_model,
                    device=c.device,
                    beam_size=c.beam_size,
                    strength=c.trie_strength if key == "trie" else 0.0,
                )
            self.engines[key] = engine
        return self.engines[key]

    def asr(self, audio, ctx):
        engine = self._engine("asr")
        if ctx is not None and not getattr(engine, "supports_context", False):
            raise UnavailableVariant("engine does not advertise supports_context")
        return engine.transcribe(audio, ctx)

    def phones(self, audio):
        return self._engine("phones").recognize(audio)

    def trie(self, audio, ctx, *, biased):
        return self._engine("trie" if biased else "trie_plain").transcribe(audio, ctx)

    def aliases(self, transcript, ctx):
        from contextvoice.fusion import fuse_no_phones

        return fuse_no_phones(transcript, ctx, config=self.fusion_config())

    def fusion_config(self):
        from contextvoice.fusion.config import FusionConfig

        options = copy.deepcopy(self.config.fusion_options)
        if "ambiguous_spoken_forms" in options:
            options["ambiguous_spoken_forms"] = tuple(options["ambiguous_spoken_forms"])
        return FusionConfig(**options)

    def fusion(self, transcript, phones, ctx):
        from contextvoice.fusion import fuse

        return fuse(transcript, phones, ctx, config=self.fusion_config())

    def decoder_nbest(self, transcript, ctx):
        # Adapter is ready for a separately authorized round. Current CLI never enables it.
        from contextvoice.decoder import NBestRescorer

        if "nbest" not in self.decoders:
            self.decoders["nbest"] = NBestRescorer()
        result = self.decoders["nbest"].rescore(transcript, ctx)
        return result.transcript, {"status": result.status, "selected_id": result.selected_id}

    def decoder_spans(self, rich, ctx):
        from contextvoice.decoder import ConstrainedSpanDecoder

        if "spans" not in self.decoders:
            self.decoders["spans"] = ConstrainedSpanDecoder()
        result = self.decoders["spans"].decode(rich, ctx)
        return result.rich, {"status": result.status, "decisions": result.decisions}

    def resolver(self, rich, ctx):
        from contextvoice.resolve import resolve

        return resolve(rich, ctx, model="ollama/qwen2.5:3b")

    @contextmanager
    def warm_session(self, variant):
        """ASR sessions own the shared GPU lock; phones retain their own guard."""
        key = (
            "trie"
            if variant == "decoder_trie"
            else "trie_plain"
            if variant == "decoder_trie_plain"
            else "asr"
        )
        engine = self._engine(key)
        if not hasattr(engine, "session"):
            raise ValueError(f"{key} has no bounded session API")
        with engine.session():
            yield

    def close(self):
        for engine in self.engines.values():
            if hasattr(engine, "close"):
                engine.close()
        self.engines.clear()
        self.decoders.clear()


def transcript_from_dict(data):
    words = [
        WordHyp(**{**w, "alternatives": [tuple(a) for a in w["alternatives"]]})
        for w in data["words"]
    ]
    return Transcript(
        text=data["text"],
        words=words,
        engine=data["engine"],
        nbest=[tuple(x) for x in data["nbest"]],
        latency_ms=data["latency_ms"],
    )


def phones_from_dict(data):
    return PhoneSeq([Phone(**p) for p in data["phones"]], data["engine"], data["latency_ms"])


class StageCache:
    """Immutable content-addressed intermediates. Truth is never part of a key/payload."""

    def __init__(self, root: Path, mode="readwrite", clock=time.perf_counter):
        if mode not in {"readwrite", "readonly", "off", "refresh"}:
            raise ValueError("invalid cache mode")
        self.root, self.mode, self.clock = root, mode, clock

    def get(self, stage: str, identity: dict, audio_sha: str, context, produce: Callable):
        key_inputs = {
            "schema": SCHEMA,
            "stage": stage,
            "identity": identity,
            "audio_sha256": audio_sha,
            "audio_contract": "mono_float32_16000",
            "context": asdict(context) if context is not None else None,
        }
        key = digest(key_inputs)
        path = self.root / stage / f"{key}.json"
        decode = phones_from_dict if stage == "phones" else transcript_from_dict
        begun = self.clock()
        if self.mode in {"readwrite", "readonly"} and path.exists():
            item = strict_json(path.read_text(encoding="utf-8"))
            if (
                not isinstance(item, dict)
                or item.get("key_inputs") != key_inputs
                or item.get("schema") != SCHEMA
                or item.get("payload_sha256") != digest(item.get("result"))
            ):
                raise ValueError(f"invalid cache envelope: {path}")
            result = decode(item["result"])
            historical = item["observed_stage_wall_ms"]
            if (
                isinstance(historical, bool)
                or not isinstance(historical, (int, float))
                or not math.isfinite(historical)
                or historical < 0
            ):
                raise ValueError("invalid historical cache latency")
            return result, {
                "cache_hit": True,
                "key": key,
                "current_wall_ms": (self.clock() - begun) * 1000,
                "observed_stage_wall_ms": None,
                "historical_stage_wall_ms": historical,
                "historical_created_at": item["created_at"],
                "source": "cache_replay_io",
                "includes_engine_gpu_wait": True,
            }
        if self.mode == "readonly":
            raise FileNotFoundError(f"readonly cache miss: {stage}/{key}")
        measured_start = self.clock()
        result = produce()
        elapsed = (self.clock() - measured_start) * 1000
        expected = PhoneSeq if stage == "phones" else Transcript
        if not isinstance(result, expected):
            raise TypeError(f"{stage} must return {expected.__name__}")
        payload = asdict(result)
        created = utc_now()
        if self.mode != "off":
            write_json(
                path,
                {
                    "schema": SCHEMA,
                    "key_inputs": key_inputs,
                    "created_at": created,
                    "observed_stage_wall_ms": elapsed,
                    "result": payload,
                    "payload_sha256": digest(payload),
                },
            )
        return copy.deepcopy(result), {
            "cache_hit": False,
            "key": key,
            "current_wall_ms": (self.clock() - begun) * 1000,
            "observed_stage_wall_ms": elapsed,
            "historical_stage_wall_ms": None,
            "historical_created_at": None,
            "source": "fresh_stage_perf_counter",
            "includes_engine_gpu_wait": True,
        }


def audio_loader(path: Path):
    from contextvoice.eval.runner import load_audio

    return load_audio(path)


def metric_backend():
    from contextvoice.eval.metrics import score_text
    from contextvoice.eval.runner import aggregate_results

    return score_text, aggregate_results


def output_text(result) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, Transcript):
        return result.text
    if hasattr(result, "plain"):
        return result.plain()
    raise TypeError("unsupported pipeline output")


class ExternalPhoneCache(StageCache):
    """Replay a frozen acoustic-only producer artifact; never claim fresh inference."""

    def __init__(self, root, mode, source: Path, model_id: str):
        super().__init__(root, mode)
        raw = source.read_bytes()
        self.source_sha256 = hashlib.sha256(raw).hexdigest()
        self.source_path = str(source.resolve())
        self.by_audio = {}
        allowed = {
            "id",
            "audio",
            "audio_sha256",
            "audio_sha256_format",
            "duration_s",
            "device",
            "model_id",
            "model_revision",
            "model_config_sha256",
            "config",
            "stage_latency_ms",
            "model_file",
            "model_sha256",
            "phones",
            "cold_first_ms",
        }
        for line in raw.decode("utf-8").splitlines():
            item = strict_json(line)
            if item.keys() - allowed or item["model_id"] != model_id:
                raise ValueError("external phones must be acoustic-only and match --phone-model")
            if item["device"] != "cpu" or item["config"]["backend"] != "onnx":
                raise ValueError("external phone artifact must declare CPU ONNX")
            if item["audio_sha256_format"] != "encoded WAV file bytes":
                raise ValueError("external cache requires encoded-WAV SHA256")
            checksum = item["audio_sha256"]
            if not re.fullmatch(r"[0-9a-f]{64}", checksum):
                raise ValueError("invalid external audio SHA256")
            phones_from_dict(item["phones"])
            elapsed = item["stage_latency_ms"]["phonetics"]
            if isinstance(elapsed, bool) or not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError("invalid external historical phone timing")
            if checksum in self.by_audio:
                old = self.by_audio[checksum]["phones"]
                if (
                    old["phones"] != item["phones"]["phones"]
                    or old["engine"] != item["phones"]["engine"]
                ):
                    raise ValueError("conflicting phone predictions for same encoded audio")
            self.by_audio[checksum] = item
        if not self.by_audio:
            raise ValueError("empty external phone cache")

    def get(self, stage, identity, audio_sha, context, produce):
        if stage != "phones":
            return super().get(stage, identity, audio_sha, context, produce)
        if context is not None:
            raise ValueError("phone replay never consumes context")
        start = time.perf_counter()
        if audio_sha not in self.by_audio:
            raise FileNotFoundError("external phone cache has no matching encoded-WAV SHA256")
        item = self.by_audio[audio_sha]
        value = phones_from_dict(copy.deepcopy(item["phones"]))
        provenance = {
            key: item[key]
            for key in (
                "model_id",
                "model_revision",
                "model_sha256",
                "model_config_sha256",
                "config",
                "device",
            )
        }
        return value, {
            "cache_hit": True,
            "key": digest(
                {"artifact": self.source_sha256, "audio": audio_sha, "consumer_identity": identity}
            ),
            "current_wall_ms": (time.perf_counter() - start) * 1000,
            "observed_stage_wall_ms": None,
            "historical_stage_wall_ms": item["stage_latency_ms"]["phonetics"],
            "historical_created_at": None,
            "source": "external_acoustic_cache_replay; producer CPU ONNX; no current inference",
            "source_artifact_sha256": self.source_sha256,
            "source_provenance": provenance,
            "includes_engine_gpu_wait": False,
        }


def run_variant(
    records: list[Record],
    variant: str,
    config: RunConfig,
    stages,
    cache: StageCache,
    *,
    loader=audio_loader,
    scorer=None,
    clock=time.perf_counter,
    on_row: Callable | None = None,
) -> list[dict]:
    validate_variant(variant, config)
    if scorer is None:
        scorer, _ = metric_backend()
    rows = []
    for record in records:
        row = {
            "id": record.id,
            "audio": str(record.audio_path),
            "context_id": record.context_id,
            "reference": record.reference,
            "spoken_reference": record.spoken,
            "target_terms": list(record.target_terms),
            "source": record.source,
            "speaker": record.speaker,
            "split": record.split,
            "status": "error",
            "error": None,
            "hypothesis": None,
            "metrics": None,
            "spoken_metrics": None,
            "audio_duration_s": None,
            "stages": {},
            "stage_latencies_ms": {},
            "timings_ms": {},
            "fresh_end_to_end_ms": None,
            "fresh_end_to_end_rtf": None,
            "cache_replay": False,
            "variant": variant,
        }
        begun, active, pipeline_elapsed = clock(), "prepare", None
        try:
            # Labels are not used to load audio/context, build identities or select candidates.
            audio, duration = loader(record.audio_path)
            if (
                isinstance(duration, bool)
                or not isinstance(duration, (int, float))
                or not math.isfinite(duration)
                or duration <= 0
            ):
                raise ValueError("audio duration must be finite and positive")
            row["audio_duration_s"] = float(duration)
            ctx = read_context(record.context_path)
            context_terms = [t.text for t in ctx.terms] if ctx else []
            row["context_terms"] = list(context_terms)
            absent = [t for t in record.target_terms if t not in context_terms]
            row["targets_absent_from_context"] = absent
            row["context_policy"] = config.context_policy
            row["experiment_label"] = config.experiment_label
            if absent and (
                config.context_policy == "strict"
                or (config.context_policy == "ordinary" and record.context_id is not None)
            ):
                raise ValueError(f"targets absent from context: {absent}")
            audio_sha = file_digest(record.audio_path)
            row["audio_sha256"] = audio_sha
            row["context_sha256"] = digest(asdict(ctx)) if ctx is not None else None
            row["timings_ms"]["prepare"] = (clock() - begun) * 1000
            hints = variant == "hints" or (
                config.downstream_hints
                and variant in {"aliases", "fusion", "decoder_nbest", "decoder_spans", "resolver"}
            )
            hint_ctx = copy.deepcopy(ctx) if hints else None
            active = (
                "trie"
                if variant == "decoder_trie"
                else ("trie_plain" if variant == "decoder_trie_plain" else "asr")
            )
            first_stage = active
            row["asr_context_applied"] = ctx is not None and (hints or variant == "decoder_trie")
            if active.startswith("trie"):
                hint_ctx = copy.deepcopy(ctx) if variant == "decoder_trie" else None
                produce = partial(stages.trie, audio, hint_ctx, biased=variant == "decoder_trie")
            else:
                produce = partial(stages.asr, audio, hint_ctx)
            transcript, timing = cache.get(
                active, stages.identity(active), audio_sha, hint_ctx, produce
            )
            row["stages"][first_stage] = timing
            row["base_transcript"] = asdict(transcript)
            row["cache_replay"] = timing["cache_hit"]
            result = transcript
            if variant == "aliases":
                active = "aliases"
                start = clock()
                result = stages.aliases(copy.deepcopy(transcript), copy.deepcopy(ctx))
                row["stage_latencies_ms"][active] = (clock() - start) * 1000
            elif variant in {"acoustics", "fusion", "decoder_spans", "resolver"}:
                active = "phones"
                phones, timing = cache.get(
                    active, stages.identity(active), audio_sha, None, partial(stages.phones, audio)
                )
                row["stages"][active] = timing
                row["cache_replay"] |= timing["cache_hit"]
                if variant != "acoustics":
                    active = "fusion"
                    start = clock()
                    result = stages.fusion(
                        copy.deepcopy(transcript), copy.deepcopy(phones), copy.deepcopy(ctx)
                    )
                    row["stage_latencies_ms"][active] = (clock() - start) * 1000
                if variant in {"decoder_spans", "resolver"}:
                    active = variant
                    start = clock()
                    if variant == "decoder_spans":
                        result, detail = stages.decoder_spans(
                            copy.deepcopy(result), copy.deepcopy(ctx)
                        )
                        row["decoder_detail"] = detail
                    else:
                        result = stages.resolver(copy.deepcopy(result), copy.deepcopy(ctx))
                    row["stage_latencies_ms"][active] = (clock() - start) * 1000
            elif variant == "decoder_nbest":
                active = variant
                start = clock()
                result, detail = stages.decoder_nbest(copy.deepcopy(transcript), copy.deepcopy(ctx))
                row["decoder_detail"] = detail
                row["stage_latencies_ms"][active] = (clock() - start) * 1000
            active = "output"
            row["hypothesis"] = output_text(result)
            if not isinstance(row["hypothesis"], str):
                raise TypeError("hypothesis must be a string")
            pipeline_elapsed = (clock() - begun) * 1000
            active = "metrics"
            row["metrics"] = scorer(
                record.reference, row["hypothesis"], record.target_terms, context_terms
            ).to_dict()
            if record.spoken is not None:
                row["spoken_metrics"] = scorer(record.spoken, row["hypothesis"]).to_dict()
            row["status"] = "ok"
        except Exception as exc:  # noqa: BLE001 - every failed utterance must remain visible
            row["error"] = {"stage": active, "type": type(exc).__name__, "message": str(exc)}
        elapsed = (clock() - begun) * 1000
        row["timings_ms"]["wall_including_scoring"] = elapsed
        row["timings_ms"]["pipeline_wall"] = pipeline_elapsed
        # Eval aggregate_results expects this shape. Avoid its E2E fields for cache replay.
        row["timings_ms"].update(gpu_wait=None, pipeline=None, total=None)
        if row["status"] == "ok" and not row["cache_replay"]:
            row["fresh_end_to_end_ms"] = pipeline_elapsed
            row["fresh_end_to_end_rtf"] = pipeline_elapsed / 1000 / row["audio_duration_s"]
        for name, timing in row["stages"].items():
            if not timing["cache_hit"]:
                row["stage_latencies_ms"][name] = timing["observed_stage_wall_ms"]
        rows.append(row)
        if on_row is not None:
            on_row(row)
    return rows


def timing_stats(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None}
    values = sorted(values)

    def percentile(q):
        position = (len(values) - 1) * q
        lo, hi = math.floor(position), math.ceil(position)
        return values[lo] + (values[hi] - values[lo]) * (position - lo)

    return {
        "count": len(values),
        "mean": sum(values) / len(values),
        "p50": percentile(0.5),
        "p95": percentile(0.95),
    }


def summarize(rows: list[dict], aggregator: Callable | None = None) -> dict:
    if aggregator is None:
        _, aggregator = metric_backend()
    summary = aggregator(rows)
    summary["rows_with_absent_context_targets"] = sum(
        bool(r.get("targets_absent_from_context")) for r in rows
    )
    fresh = [r for r in rows if r["fresh_end_to_end_ms"] is not None]
    summary["fresh_end_to_end_ms"] = {
        **timing_stats([r["fresh_end_to_end_ms"] for r in fresh]),
        "rtf": sum(r["fresh_end_to_end_ms"] for r in fresh)
        / 1000
        / sum(r["audio_duration_s"] for r in fresh)
        if fresh
        else None,
        "source": "fresh_pipeline_wall_including_prepare_and_cache_persistence",
    }
    summary["pipeline_wall_ms"] = timing_stats(
        [
            r["timings_ms"]["pipeline_wall"]
            for r in rows
            if r["timings_ms"]["pipeline_wall"] is not None
        ]
    )
    summary["cache_replay_utterances"] = sum(r["cache_replay"] for r in rows)
    stage_names = sorted({s for r in rows for s in r["stages"]})
    summary["cache_stages"] = {}
    for stage in stage_names:
        timings = [r["stages"][stage] for r in rows if stage in r["stages"]]
        summary["cache_stages"][stage] = {
            "hits": sum(t["cache_hit"] for t in timings),
            "fresh_observed_ms": timing_stats(
                [t["observed_stage_wall_ms"] for t in timings if not t["cache_hit"]]
            ),
            "historical_only_ms": timing_stats(
                [t["historical_stage_wall_ms"] for t in timings if t["cache_hit"]]
            ),
            "current_wall_ms": timing_stats([t["current_wall_ms"] for t in timings]),
        }
    spoken = [r for r in rows if r["status"] == "ok" and r["spoken_metrics"] is not None]
    spoken_words = sum(r["spoken_metrics"]["reference_words"] for r in spoken)
    summary["spoken_wer"] = {
        "count": len(spoken),
        "reference_words": spoken_words,
        "word_errors": sum(r["spoken_metrics"]["word_errors"] for r in spoken),
        "wer": sum(r["spoken_metrics"]["word_errors"] for r in spoken) / max(1, spoken_words)
        if spoken
        else None,
    }
    summary["wer_note"] = WER_NOTE
    return summary


def metadata(config: RunConfig) -> dict:
    root = Path(__file__).resolve().parents[1]

    def git(*args):
        result = subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, check=False
        )
        return result.stdout.strip() if result.returncode == 0 else None

    packages = dependency_versions(
        (
            "numpy",
            "torch",
            "faster-whisper",
            "onnx-asr",
            "onnxruntime-gpu",
            "transformers",
            "openai-whisper",
            "soundfile",
            "librosa",
            "ctranslate2",
        )
    )
    try:
        gpu = (
            subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,uuid,driver_version,memory.total",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if shutil.which("nvidia-smi")
            else None
        )
    except (OSError, subprocess.TimeoutExpired):
        gpu = None
    return {
        "config": asdict(config),
        "seeds": {"python": config.seed, "numpy": config.seed, "torch": "set_on_import_by_cli"},
        "python": sys.version,
        "platform": platform.platform(),
        "cpu": {
            "processor": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
            "logical_cores": os.cpu_count(),
        },
        "thread_limits": {
            name: os.environ.get(name)
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
        "executable": sys.executable,
        "worktree": str(root),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": git("status", "--porcelain"),
        "packages": packages,
        "gpu_inventory": gpu.stdout.strip() if gpu and gpu.returncode == 0 else None,
        "device_requested": config.device,
        "gpu_lock": "stage_owned; waits included in stage wall",
        "spend_cap_usd": 0,
        "llm_variants_enabled": False,
        "determinism": "seeded selection; GPU bitwise determinism is not guaranteed",
    }


def seed_runtime(seed: int, *, device: str = "cpu"):
    random.seed(seed)
    import numpy as np

    np.random.seed(seed % (2**32))
    # CPU ONNX/CTranslate2 runs must not initialize or seed the shared GPU.
    if device != "cuda":
        return False
    from contextvoice.util import gpu_lock

    with gpu_lock():
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    return True
