"""Injectable pipeline and lazy adapters for components built in separate worktrees."""

from __future__ import annotations

import contextlib
import importlib
import inspect
import io
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

from contextvoice.types import (
    SAMPLE_RATE,
    Candidate,
    ContextBundle,
    PhoneSeq,
    RichTranscript,
    Span,
    Transcript,
    as_mono16k,
)


class PipelineError(RuntimeError):
    """An actionable application error, safe to show to a local user."""


class ComponentUnavailable(PipelineError):
    pass


class CloudNotAllowed(PipelineError):
    pass


class ASREngine(Protocol):
    def transcribe(self, audio: np.ndarray, ctx: ContextBundle | None = None) -> Transcript: ...


class PhonemeEngine(Protocol):
    def recognize(self, audio: np.ndarray) -> PhoneSeq: ...


@dataclass(frozen=True)
class PipelineOptions:
    asr: str = "whisper"
    phonetic: str = "none"
    fusion: str = "auto"
    decoder: str = "none"
    resolver: str = "none"
    model: str = "ollama/qwen2.5:3b"
    allow_cloud: bool = False
    device: str = "auto"

    def validate(self) -> None:
        if self.decoder != "none" or self.resolver != "none":
            if not self.model.startswith("ollama/") and not self.allow_cloud:
                raise CloudNotAllowed("Cloud model requires explicit --allow-cloud / allow_cloud=true.")
        if self.fusion not in {"none", "auto", "phonetic"} and ":" not in self.fusion:
            raise PipelineError("fusion must be none, auto, phonetic, or module:attribute")


@dataclass
class PipelineResult:
    rich: RichTranscript
    context: ContextBundle
    timings_ms: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    resolved: str | None = None

    @property
    def text(self) -> str:
        return self.resolved if self.resolved is not None else self.rich.plain()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "text": self.text,
            "plain": self.rich.plain(),
            "annotated": self.rich.annotated(),
            "resolved": self.resolved,
            "rich": asdict(self.rich),
            "context": asdict(self.context),
            "timings_ms": self.timings_ms,
            "warnings": self.warnings,
        }

    def format(self, output: str = "plain") -> str:
        if output == "plain":
            return self.text
        if output == "annotated":
            return self.rich.annotated()
        if output == "json":
            import json

            return json.dumps(self.to_dict(), ensure_ascii=False)
        raise ValueError("output must be plain, annotated, or json")


def read_audio(source: str | Path | bytes) -> tuple[np.ndarray, int]:
    """Decode through soundfile, without temporary files or model imports."""
    try:
        import soundfile as sf
    except ImportError as exc:
        raise ComponentUnavailable("Audio input requires soundfile.") from exc
    try:
        return sf.read(io.BytesIO(source) if isinstance(source, bytes) else source, dtype="float32")
    except (OSError, RuntimeError, ValueError) as exc:
        raise PipelineError("Cannot decode audio; provide a readable WAV/FLAC audio file.") from exc


def normalize_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    if not isinstance(sample_rate, int) or sample_rate <= 0:
        raise PipelineError("sample_rate must be a positive integer")
    samples = np.asarray(audio)
    if samples.ndim not in (1, 2) or not samples.size:
        raise PipelineError("Audio must be a nonempty mono or frames-by-channels array")
    if samples.dtype.kind not in "fiu":
        raise PipelineError("Audio samples must be numeric")
    # Average PCM only after scaling: shared helper averages stereo integers before scaling.
    if samples.dtype.kind in "iu":
        info = np.iinfo(samples.dtype)
        samples = samples.astype(np.float32)
        if info.min == 0:
            midpoint = (info.max + 1) / 2
            samples = (samples - midpoint) / midpoint
        else:
            samples /= max(abs(info.min), info.max)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if not np.isfinite(samples).all():
        raise PipelineError("Audio contains NaN or infinite samples")
    samples = np.ascontiguousarray(as_mono16k(samples, sample_rate), dtype=np.float32)
    if not samples.size or not np.isfinite(samples).all():
        raise PipelineError("Audio normalization produced invalid samples")
    return samples


def plain_rich(transcript: Transcript, phones: PhoneSeq | None = None) -> RichTranscript:
    # Preserve exact punctuation and whitespace; word-by-word joining loses that information.
    end = max((w.end for w in transcript.words), default=0.0)
    spans = [Span(transcript.text, 0.0, end, [Candidate(transcript.text, 1.0)])]
    return RichTranscript(spans=spans, base=transcript, phones=phones)


def _symbol(targets: list[str]) -> Any:
    for target in targets:
        module_name, name = target.split(":", 1)
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name and (module_name == exc.name or module_name.startswith(exc.name + ".")):
                continue
            raise ComponentUnavailable(f"{target} requires missing package {exc.name}.") from exc
        if hasattr(module, name):
            return getattr(module, name)
    raise ComponentUnavailable(
        f"Component not available: {', '.join(targets)}. Merge its worker branch or inject an engine."
    )


def _invoke(function: Callable, values: dict[str, Any], *, require_model: bool = False) -> Any:
    """Adapt named contract arguments; reject unknown required parameters before a model call."""
    signature = inspect.signature(function)
    accepts_kwargs = any(p.kind == p.VAR_KEYWORD for p in signature.parameters.values())
    if require_model and "model" not in signature.parameters:
        raise PipelineError("LLM component must accept an explicit model parameter for local-only use.")
    kwargs = values if accepts_kwargs else {k: v for k, v in values.items() if k in signature.parameters}
    try:
        signature.bind(**kwargs)
    except TypeError as exc:
        raise PipelineError(f"Unsupported component signature {signature}: {exc}") from exc
    return function(**kwargs)


class _LazyEngine:
    def __init__(self, targets: list[str], device: str) -> None:
        self.targets = targets
        self.device = device
        self.instance: Any = None

    def _get(self) -> Any:
        if self.instance is None:
            constructor = _symbol(self.targets)
            kwargs = {} if self.device == "auto" else {"device": self.device}
            self.instance = _invoke(constructor, kwargs)
        return self.instance

    def transcribe(self, audio: np.ndarray, ctx: ContextBundle) -> Transcript:
        return self._get().transcribe(audio, ctx)

    def recognize(self, audio: np.ndarray) -> PhoneSeq:
        return self._get().recognize(audio)

    def close(self) -> None:
        if self.instance is not None:
            close = getattr(self.instance, "close", None) or getattr(self.instance, "unload", None)
            if callable(close):
                close()
            self.instance = None


class Pipeline:
    """Reusable synchronous pipeline; serialize callers externally (HTTP/desktop do this).

    Injected stages are trusted application code. Loaded LLM stages must accept `model`.
    The GPU lock covers engine construction and inference, including local Ollama stages.
    """

    def __init__(
        self,
        asr: ASREngine,
        *,
        phonetic: PhonemeEngine | None = None,
        collector: Callable | None = None,
        fusion: Callable | None = None,
        decoder: Callable | None = None,
        resolver: Callable | None = None,
        options: PipelineOptions | None = None,
        use_gpu_lock: bool = True,
        auto_context: bool = True,
        auto_fusion: bool = False,
    ) -> None:
        self.asr = asr
        self.phonetic = phonetic
        self.collector = collector
        self.fusion = fusion
        self.decoder = decoder
        self.resolver = resolver
        self.options = options or PipelineOptions()
        self.options.validate()
        # Injected LLM stages also obey the configured cloud policy.
        if (decoder or resolver) and not self.options.model.startswith("ollama/"):
            if not self.options.allow_cloud:
                raise CloudNotAllowed("Injected LLM stages require allow_cloud=true for cloud models.")
        self.use_gpu_lock = use_gpu_lock
        self.auto_context = auto_context
        self.auto_fusion = auto_fusion

    def transcribe_file(self, path: str | Path, **kwargs: Any) -> PipelineResult:
        audio, sample_rate = read_audio(path)
        return self.transcribe(audio, sample_rate, **kwargs)

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        *,
        ctx: ContextBundle | None = None,
        repo: str | Path | None = None,
        markdown: list[str | Path] | None = None,
        chat: str | Path | None = None,
    ) -> PipelineResult:
        started = time.perf_counter()
        timings: dict[str, float] = {}
        warnings: list[str] = []

        def stage(name: str, call: Callable) -> Any:
            t0 = time.perf_counter()
            result = call()
            timings[name] = (time.perf_counter() - t0) * 1000
            return result

        samples = stage("audio", lambda: normalize_audio(audio, sample_rate))
        if ctx is None:
            collector = self.collector
            if collector is None and self.auto_context and (repo or markdown or chat):
                try:
                    collector = _symbol(["contextvoice.context:collect", "contextvoice.context.collect:collect"])
                except ComponentUnavailable as exc:
                    warnings.append(str(exc) + " Using empty context.")
            ctx = stage("context", lambda: _invoke(collector, {
                "repo": repo, "markdown": markdown or [], "chat": chat,
            })) if collector else ContextBundle()
        if not isinstance(ctx, ContextBundle):
            raise PipelineError("Context collector must return ContextBundle")
        if self.use_gpu_lock:
            from contextvoice.util import gpu_lock

            lock = gpu_lock()
        else:
            lock = contextlib.nullcontext()
        with lock:
            transcript = stage("asr", lambda: self.asr.transcribe(samples, ctx))
            if not isinstance(transcript, Transcript):
                raise PipelineError("ASR engine must return Transcript")
            phones = stage("phonetic", lambda: self.phonetic.recognize(samples)) if self.phonetic else None
            if phones is not None and not isinstance(phones, PhoneSeq):
                raise PipelineError("Phonetic engine must return PhoneSeq")
            fusion = self.fusion
            if fusion is None and self.auto_fusion:
                try:
                    fusion = _symbol(["contextvoice.fusion:fuse", "contextvoice.fusion.matcher:fuse"])
                except ComponentUnavailable as exc:
                    warnings.append(str(exc) + " Returning unmodified ASR text.")
            rich = stage("fusion", lambda: fusion(transcript, phones or PhoneSeq(), ctx)) if fusion else plain_rich(transcript, phones)
            if not isinstance(rich, RichTranscript):
                raise PipelineError("Fusion stage must return RichTranscript")
            if self.decoder:
                decoded = stage("decoder", lambda: _invoke(self.decoder, {
                    "rich": rich, "transcript": transcript, "phones": phones or PhoneSeq(),
                    "ctx": ctx, "audio": samples, "model": self.options.model,
                }))
                if isinstance(decoded, RichTranscript):
                    rich = decoded
                elif isinstance(decoded, Transcript):
                    rich = plain_rich(decoded, phones)
                elif isinstance(decoded, str):
                    rich = RichTranscript([Span(transcript.text, 0, len(samples) / SAMPLE_RATE,
                                                [Candidate(decoded, 1.0, "llm")])], transcript, phones)
                else:
                    raise PipelineError("Decoder must return RichTranscript, Transcript, or str")
            resolved = stage("resolver", lambda: _invoke(self.resolver, {
                "rich": rich, "ctx": ctx, "model": self.options.model,
            })) if self.resolver else None
            if resolved is not None and not isinstance(resolved, str):
                raise PipelineError("Resolver must return str")
        timings["total"] = (time.perf_counter() - started) * 1000
        return PipelineResult(rich, ctx, timings, warnings, resolved)

    def close(self) -> None:
        # Only release engines assembled here; injected engines stay caller-owned.
        from contextvoice.util import gpu_lock

        with gpu_lock() if self.use_gpu_lock else contextlib.nullcontext():
            for engine in (self.asr, self.phonetic):
                if isinstance(engine, _LazyEngine):
                    engine.close()


def _lazy_function(targets: list[str], *, llm: bool = False) -> Callable:
    def call(**values: Any) -> Any:
        return _invoke(_symbol(targets), values, require_model=llm)

    return call


def create_pipeline(options: PipelineOptions | None = None) -> Pipeline:
    options = options or PipelineOptions()
    options.validate()
    asr_targets = {
        "whisper": ["contextvoice.asr:WhisperEngine", "contextvoice.asr.whisper:WhisperEngine"],
        "parakeet": ["contextvoice.asr:ParakeetEngine", "contextvoice.asr.parakeet:ParakeetEngine"],
    }
    targets = asr_targets.get(options.asr)
    if targets is None:
        if ":" not in options.asr:
            raise PipelineError("asr must be whisper, parakeet, or module:EngineClass")
        targets = [options.asr]
    phonetic = None
    if options.phonetic != "none":
        if options.phonetic in {"wav2vec2", "phoneme"}:
            phone_targets = ["contextvoice.phonetics:PhonemeEngine", "contextvoice.phonetics.engine:PhonemeEngine"]
        elif ":" in options.phonetic:
            phone_targets = [options.phonetic]
        else:
            raise PipelineError("phonetic must be none, wav2vec2, or module:EngineClass")
        phonetic = _LazyEngine(phone_targets, options.device)
    fusion = None
    if options.fusion == "phonetic":
        fusion = _lazy_function(["contextvoice.fusion:fuse", "contextvoice.fusion.matcher:fuse"])
        # Fusion's guaranteed public interface is positional; give the lazy adapter named values.
        lazy_fusion = fusion
        fusion = lambda transcript, phones, ctx: lazy_fusion(transcript=transcript, phones=phones, ctx=ctx)
    elif ":" in options.fusion:
        lazy_fusion = _lazy_function([options.fusion])
        fusion = lambda transcript, phones, ctx: lazy_fusion(transcript=transcript, phones=phones, ctx=ctx)
    decoder = None
    if options.decoder != "none":
        if options.decoder in {"rescore", "decode"}:
            decoder_targets = [f"contextvoice.decoder:{options.decoder}", f"contextvoice.decoder.{options.decoder}:{options.decoder}"]
        elif ":" in options.decoder:
            decoder_targets = [options.decoder]
        else:
            raise PipelineError("decoder must be none, rescore, decode, or module:function")
        decoder = _lazy_function(decoder_targets, llm=True)
    resolver = None
    if options.resolver != "none":
        if options.resolver in {"llm", "resolve"}:
            resolver_targets = ["contextvoice.resolve:resolve", "contextvoice.resolve.resolver:resolve"]
        elif ":" in options.resolver:
            resolver_targets = [options.resolver]
        else:
            raise PipelineError("resolver must be none, llm, or module:function")
        resolver = _lazy_function(resolver_targets, llm=True)
    return Pipeline(
        _LazyEngine(targets, options.device), phonetic=phonetic, fusion=fusion,
        decoder=decoder, resolver=resolver, options=options, auto_fusion=options.fusion == "auto",
    )
