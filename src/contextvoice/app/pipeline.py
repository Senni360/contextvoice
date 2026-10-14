"""Injectable pipeline and lazy adapters for components built in separate worktrees."""

from __future__ import annotations

import contextlib
import importlib
import inspect
import io
import math
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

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

from .context_cache import ContextCache


class PipelineError(RuntimeError):
    """An actionable application error, safe to show to a local user."""


class ConfigurationError(PipelineError, ValueError):
    """Invalid app configuration, including direct API and CLI callers."""


def validate_duration_limit(seconds: float, *, name: str) -> None:
    if not math.isfinite(seconds) or seconds <= 0:
        raise ConfigurationError(f"{name} must be finite and positive")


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
    asr_model: str | None = None
    asr_language: str = "auto"
    asr_tag: str = "app-asr"
    asr_budget_usd: float = 2.0
    phonetic: str = "none"
    fusion: str = "auto"
    decoder: str = "none"
    resolver: str = "none"
    generative_mode: str = "full"
    model: str = "ollama/qwen2.5:3b"
    allow_cloud: bool = False
    device: str = "auto"
    context_max_age: float = 30.0
    asr_hints: bool = False
    fusion_mode: str = "conservative"
    keep_model_loaded: bool = False
    acoustic_verify: bool = False
    decision: str = "none"
    decision_model: str | None = None
    output_mode: str = "plain"
    proposal_gate: str = "none"
    project_lexicon: bool = False
    personal_memory: str | None = None
    incremental_asr: bool = False

    def validate(self) -> None:
        if not isinstance(self.asr_tag, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", self.asr_tag):
            raise ConfigurationError("Invalid ASR spend tag")
        if type(self.asr_budget_usd) not in (int, float) or not math.isfinite(self.asr_budget_usd) or not 0 < self.asr_budget_usd <= 2:
            raise ConfigurationError("ASR tag budget must be in (0,2]")
        if self.asr_language not in {"auto", "en", "nl"}:
            raise ConfigurationError("asr_language must be auto, en, or nl")
        if not isinstance(self.incremental_asr, bool):
            raise ConfigurationError("incremental_asr must be a boolean")
        if self.incremental_asr and self.asr not in {"whisper", "cloud-chunks"}:
            raise ConfigurationError("Incremental ASR supports Whisper or experimental cloud-chunks")
        if self.incremental_asr and (self.acoustic_verify or self.proposal_gate == "acoustic"):
            raise ConfigurationError("Incremental audio does not support batch acoustic verification")
        if self.incremental_asr and (self.decoder != "none" or self.decision != "none"):
            raise ConfigurationError("Incremental audio supports raw or incremental resolver modes")
        if self.incremental_asr and self.resolver not in {"none", "incremental"}:
            raise ConfigurationError("Incremental ASR correction requires --resolver incremental")
        if self.resolver == "incremental" and (not self.allow_cloud or self.model.startswith("ollama/")):
            raise CloudNotAllowed("Incremental correction requires --allow-cloud and an explicit OpenRouter model")
        if self.output_mode not in {"plain", "raw", "corrected", "agent"}:
            raise ConfigurationError("output_mode must be plain, raw, corrected, or agent")
        if self.proposal_gate not in {"none", "phonetic", "acoustic"}:
            raise ConfigurationError("proposal_gate must be none, phonetic, or acoustic")
        if self.proposal_gate != "none" and self.resolver == "none":
            raise ConfigurationError("proposal gate requires a resolver")
        if self.proposal_gate == "acoustic" and self.asr != "whisper":
            raise ConfigurationError("acoustic proposal gate requires local Whisper")
        if self.proposal_gate != "none" and self.acoustic_verify:
            raise ConfigurationError("Choose proposal gate or legacy acoustic verification")
        if not isinstance(self.project_lexicon, bool):
            raise ConfigurationError("project_lexicon must be a boolean")
        if self.asr == "openrouter" and (not self.asr_model or "/" not in self.asr_model):
            raise ConfigurationError("OpenRouter ASR requires --asr-model provider/model")
        if self.asr_model is not None and self.asr not in {"openrouter", "cloud-chunks"}:
            raise ConfigurationError("asr_model is only supported with OpenRouter ASR")
        if self.personal_memory is not None:
            from contextvoice.config import DATA_ROOT

            if not Path(self.personal_memory).resolve().is_relative_to(DATA_ROOT.resolve()):
                raise ConfigurationError("personal memory must be under the data root")
        if self.asr == "openai-transcribe":
            if not self.allow_cloud:
                raise CloudNotAllowed("Cloud ASR requires explicit --allow-cloud / allow_cloud=true.")
            if self.keep_model_loaded:
                raise ConfigurationError("Cloud ASR does not support --warm-model")
            raise ConfigurationError("Direct-provider ASR is disabled; use --asr openrouter --asr-model provider/model")
        if self.generative_mode not in {"full", "spans"}:
            raise ConfigurationError("generative_mode must be full or spans")
        if self.generative_mode != "full" and self.resolver != "generative":
            raise ConfigurationError("generative span mode requires the generative resolver")
        if not isinstance(self.acoustic_verify, bool):
            raise ConfigurationError("acoustic_verify must be a boolean")
        if self.acoustic_verify and self.asr not in {"whisper", "hybrid"}:
            raise ConfigurationError("acoustic verification requires Whisper or hybrid ASR")
        if self.acoustic_verify and self.decision != "none":
            raise ConfigurationError("acoustic verification cannot override a decision policy")
        if self.resolver == "generative":
            if self.allow_cloud is not True:
                raise CloudNotAllowed("Generative correction requires explicit allow_cloud=true")
            if self.model.startswith("ollama/"):
                raise ConfigurationError("Generative correction requires an explicit cloud model")
        if self.decision not in {"none", "heard-first", "trained", "llm", "jev"}:
            raise ConfigurationError("decision must be none, heard-first, trained, llm, or jev")
        if self.decision != "none" and self.resolver != "none":
            raise ConfigurationError("A resolver cannot override the decision stage; choose one.")
        if self.decision == "trained" and not self.decision_model:
            raise ConfigurationError("trained decision requires an explicit decision_model path")
        if self.decision == "trained":
            from contextvoice.config import DATA_ROOT

            if not Path(self.decision_model).resolve().is_relative_to(DATA_ROOT.resolve()):
                raise ConfigurationError(
                    "trained decision model must be under the configured data root"
                )
        if self.decision in {"llm", "jev"}:
            if self.allow_cloud is not True:
                raise CloudNotAllowed("Cloud decisions require explicit allow_cloud=true.")
            if self.decision == "llm" and self.model.startswith("ollama/"):
                raise ConfigurationError("LLM decisions require an explicit cloud options.model")
        if self.asr in {"hybrid", "gemini-lite", "gemini-audio", "openrouter", "cloud-chunks"} and self.allow_cloud is not True:
            raise CloudNotAllowed("Cloud ASR requires explicit --allow-cloud / allow_cloud=true.")
        if self.keep_model_loaded and self.asr in {"hybrid", "gemini-lite", "gemini-audio", "openrouter", "cloud-chunks"}:
            raise PipelineError(
                "Cloud ASR does not support --warm-model; use a local session-backed engine."
            )
        if not math.isfinite(self.context_max_age) or self.context_max_age < 0:
            raise ConfigurationError("context_max_age must be finite and nonnegative")
        if not isinstance(self.keep_model_loaded, bool):
            raise PipelineError("keep_model_loaded must be a boolean")
        if not isinstance(self.asr_hints, bool):
            raise PipelineError("asr_hints must be a boolean")
        if self.fusion_mode not in {"conservative", "identifier_dictation"}:
            raise PipelineError("fusion_mode must be conservative or identifier_dictation")
        if (
            (self.decoder != "none" or self.resolver != "none")
            and not self.model.startswith("ollama/")
            and not self.allow_cloud
        ):
            raise CloudNotAllowed("Cloud model requires explicit --allow-cloud / allow_cloud=true.")
        if (
            self.fusion not in {"none", "auto", "phonetic", "suggestions", "code-suggestions", "lexicon"}
            and ":" not in self.fusion
        ):
            raise PipelineError(
                "fusion must be none, auto, phonetic, suggestions, code-suggestions, or module:attribute"
            )


@dataclass
class PipelineResult:
    rich: RichTranscript
    context: ContextBundle
    timings_ms: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    resolved: str | None = None
    stage_status: dict[str, str] = field(default_factory=dict)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    raw: str | None = None
    agent: str | None = None
    proposals: list[dict[str, Any]] = field(default_factory=list)
    output_mode: str = "plain"

    @property
    def corrected(self) -> str:
        return self.resolved if self.resolved is not None else self.rich.plain()

    @property
    def raw_text(self) -> str:
        if self.raw is not None:
            return self.raw
        return self.rich.base.text if self.rich.base is not None else "".join(s.heard for s in self.rich.spans)

    @property
    def text(self) -> str:
        if self.output_mode == "raw":
            return self.raw_text
        if self.output_mode == "agent":
            return self.agent if self.agent is not None else self.corrected
        return self.corrected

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
            "stage_status": self.stage_status,
            "decisions": self.decisions,
            "raw": self.raw_text,
            "corrected": self.corrected,
            "agent": self.agent,
            "proposals": self.proposals,
            "output_mode": self.output_mode,
        }

    def format(self, output: str = "plain") -> str:
        if output == "plain":
            return self.text
        if output == "annotated":
            return self.rich.annotated()
        if output == "raw":
            return self.raw_text
        if output == "corrected":
            return self.corrected
        if output == "agent":
            if self.agent is None:
                try:
                    from contextvoice.resolve.agent_output import render_agent_output as render
                except ImportError:
                    raise ComponentUnavailable("Agent output module unavailable") from None
                self.agent = render(self.raw_text, decisions=self.proposals, include_instruction=True)
            return self.agent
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
    # Explicit frame-by-channel handling also covers very short stereo clips.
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


def apply_review_veto(gated, memory, scope):
    """An applicable explicit rejection vetoes a proposal, including in streams."""
    if memory is None:
        return gated
    decisions = []
    for decision in gated.decisions:
        matches = memory.lookup(decision.span.heard, context=scope, include_suppressed=True)
        rejected = any(m.intended == decision.span.proposed and m.suppressed for m in matches)
        decisions.append(replace(decision, accepted=False, reason="explicit_user_reject") if rejected else decision)
    gated.decisions = decisions
    gated.text = gated.heard
    for decision in reversed(decisions):
        if decision.accepted:
            span = decision.span
            gated.text = gated.text[:span.start] + span.proposed + gated.text[span.end:]
    return gated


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
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        raise PipelineError(
            "Cannot inspect component parameters; use a named-argument callable."
        ) from None
    accepts_kwargs = any(p.kind == p.VAR_KEYWORD for p in signature.parameters.values())
    if require_model and "model" not in signature.parameters:
        raise PipelineError(
            "LLM component must accept an explicit model parameter for local-only use."
        )
    kwargs = (
        values if accepts_kwargs else {k: v for k, v in values.items() if k in signature.parameters}
    )
    try:
        signature.bind(**kwargs)
    except TypeError:
        missing = [
            name
            for name, parameter in signature.parameters.items()
            if parameter.default is inspect.Parameter.empty
            and parameter.kind
            in {
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            }
            and name not in kwargs
            and name.isascii()
            and name.isidentifier()
        ]
        detail = (
            "Missing required parameters: " + ", ".join(missing)
            if missing
            else "Component must accept the provided arguments by name."
        )
        # Signature/default/annotation reprs and custom binding errors may contain secrets.
        raise PipelineError(f"Unsupported component parameters. {detail}") from None
    return function(**kwargs)


def _invoke_decoder(function: Callable, values: dict[str, Any]) -> Any:
    if getattr(function, "__module__", None) == "contextvoice.decoder.api":
        kind = getattr(function, "__name__", None)
        if kind in {"decode", "rescore"}:
            names = ["transcript", "ctx", "model"] + (["phones"] if kind == "decode" else [])
            values = {name: values[name] for name in names}
            values["chat_fn"] = _application_chat
    return _invoke(function, values)


class _LazyEngine:
    def __init__(
        self, targets: list[str], device: str, *, allow_cloud=False, cloud=False, model=None,
        needs_context_for_routing=False, owns_gpu_lock=False, acoustic_verify=False,
        language="auto", tag="app-asr", budget_usd=2.0
    ) -> None:
        self.targets = targets
        self.device = device
        self.instance: Any = None
        self.allow_cloud = allow_cloud
        self.is_cloud = cloud
        self.model = model
        self.needs_context_for_routing = needs_context_for_routing
        self.owns_gpu_lock = owns_gpu_lock
        self.acoustic_verify = acoustic_verify
        self.language = language
        self.tag, self.budget_usd = tag, budget_usd

    def _get(self) -> Any:
        if self.instance is None:
            constructor = _symbol(self.targets)
            values = {"device": self.device, "language": None if self.language == "auto" else self.language,
                      "lock_timeout": 30}
            if self.acoustic_verify and self.needs_context_for_routing:
                values.update(
                    verifier=_symbol(["contextvoice.acoustic_verify.bridge:hybrid_verifier"]),
                    acoustic_policy="s2-acoustic-v1",
                )
            if self.is_cloud or getattr(constructor, "is_cloud", False):
                if self.allow_cloud is not True:
                    raise CloudNotAllowed("Cloud ASR requires explicit allow_cloud=true.")
                values["allow_cloud"] = self.allow_cloud
                if self.targets[0] in {"contextvoice.asr.openrouter_transcribe:OpenRouterTranscribeEngine",
                                       "contextvoice.asr.cloud_chunks:CloudChunkEngine"}:
                    values["tag"] = self.tag
                    values["budget_usd"] = self.budget_usd
                if self.model is not None:
                    values["model"] = self.model
            self.instance = _invoke(constructor, values)
        return self.instance

    @property
    def supports_context(self) -> bool:
        return _supports_asr_context(self._get())

    def transcribe(self, audio: np.ndarray, ctx: ContextBundle | None = None) -> Transcript:
        return self._get().transcribe(audio, ctx)

    def recognize(self, audio: np.ndarray) -> PhoneSeq:
        return self._get().recognize(audio)

    def session(self):
        engine = self._get()
        session = getattr(engine, "session", None)
        if not callable(session):
            raise ComponentUnavailable(
                "Selected ASR does not support session(); remove --warm-model or choose Whisper/Parakeet."
            )
        return session()

    def close(self) -> None:
        if self.instance is not None:
            try:
                close = getattr(self.instance, "close", None) or getattr(
                    self.instance, "unload", None
                )
                if callable(close):
                    close()
            finally:
                # A closed owner must not reuse a partly shut down native instance.
                # Detaching is not a guarantee that failed native cleanup succeeded.
                self.instance = None


def _supports_asr_context(engine: ASREngine) -> bool:
    declared = getattr(engine, "supports_context", None)
    if declared is not None:
        return bool(declared)
    # Custom engines can advertise support through their context-aware contract.
    parameters = inspect.signature(engine.transcribe).parameters
    return "ctx" in parameters


def _builtin_fusion(transcript, phones, ctx, *, mode: str):
    function = _symbol(["contextvoice.fusion:fuse", "contextvoice.fusion.matcher:fuse"])
    config_type = _symbol(
        ["contextvoice.fusion:FusionConfig", "contextvoice.fusion.config:FusionConfig"]
    )
    if "mode" in inspect.signature(config_type).parameters:
        return function(transcript, phones, ctx, config=config_type(mode=mode))
    if mode != "conservative":
        raise ComponentUnavailable(
            "identifier_dictation requires the fusion policy branch to be merged."
        )
    return function(transcript, phones, ctx)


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
        context_ranker: Callable | None = None,
    ) -> None:
        self.asr = asr
        self.phonetic = phonetic
        self.collector = collector
        self.fusion = fusion
        self.decoder = decoder
        self.resolver = resolver
        self.options = options or PipelineOptions()
        self.options.validate()
        if getattr(asr, "is_cloud", False) and self.options.allow_cloud is not True:
            raise CloudNotAllowed("Injected cloud ASR requires explicit allow_cloud=true.")
        if getattr(asr, "is_cloud", False) and self.options.keep_model_loaded:
            raise PipelineError(
                "Cloud ASR does not support --warm-model; use a local session-backed engine."
            )
        # Injected LLM stages also obey the configured cloud policy.
        if (
            (decoder or resolver)
            and not self.options.model.startswith("ollama/")
            and not self.options.allow_cloud
        ):
            raise CloudNotAllowed("Injected LLM stages require allow_cloud=true for cloud models.")
        self.use_gpu_lock = use_gpu_lock and not getattr(asr, "owns_gpu_lock", False) and (
            not getattr(asr, "is_cloud", False)
            or phonetic is not None
            or ((decoder is not None or resolver is not None) and self.options.model.startswith("ollama/"))
        )
        self.auto_context = auto_context
        self.auto_fusion = auto_fusion
        self.context_cache = ContextCache(self.options.context_max_age)
        self.context_ranker = context_ranker
        self._rank_cache = ContextCache(self.options.context_max_age)
        self._before_asr: Callable | None = None
        self._project_collector: Callable | None = None
        self._memory = None
        self._decision = _DecisionStage(self.options) if self.options.decision != "none" else None
        if self._decision is not None and resolver is not None:
            raise ConfigurationError("An injected resolver cannot override the decision stage.")

    @contextlib.contextmanager
    def _interactive_asr(self, before_asr: Callable):
        """Scope a worker-owned lazy lifetime hook, including nested pipeline calls."""
        previous = self._before_asr
        self._before_asr = before_asr
        try:
            yield
        finally:
            self._before_asr = previous

    def clear_context(self) -> None:
        self.context_cache.clear()
        self._rank_cache.clear()

    def personal_memory(self):
        if self.options.personal_memory is None:
            return None
        if self._memory is None:
            constructor = _symbol(["contextvoice.context.personal_memory:PersonalMemory"])
            self._memory = constructor(self.options.personal_memory)
        return self._memory

    def prepare_context(
        self,
        *,
        repo=None,
        markdown=None,
        chat=None,
        refresh=False,
        warnings=None,
        context_revision=None,
        context_files=None,
        context_query=None,
        context_top_k=64,
    ) -> tuple[ContextBundle, str]:
        collector = self.collector
        if collector is None and self.auto_context and (repo or markdown or chat):
            try:
                collector = _symbol(
                    ["contextvoice.context:collect", "contextvoice.context.collect:collect"]
                )
            except ComponentUnavailable as exc:
                if warnings is not None:
                    warnings.append(str(exc) + " Using empty context.")
        if self.options.project_lexicon:
            if self._project_collector is None:
                base_collector = collector

                def collect_project(**inputs):
                    prior = _invoke(base_collector, inputs) if base_collector else ContextBundle()
                    build = _symbol(["contextvoice.context.project_lexicon:build_project_lexicon"])
                    return build(repo=inputs.get("repo"), prior_context=prior)

                self._project_collector = collect_project
            collector = self._project_collector
        if collector is None:
            return ContextBundle(), "empty"
        values = {
            "repo": repo,
            "markdown": markdown or [],
            "chat": chat,
            "context_revision": context_revision,
            "context_files": context_files or [],
        }
        incremental = getattr(collector, "incremental", None)
        try:
            bundle, status = self.context_cache.get(
                collector,
                lambda: _invoke(collector, values),
                repo=repo,
                markdown=markdown,
                chat=chat,
                refresh=refresh,
                revision=context_revision,
                files=context_files,
                update=(lambda previous: _invoke(incremental, {**values, "previous": previous}))
                if callable(incremental)
                else None,
            )
            if self.context_ranker is not None:
                # A new live query ranks the existing collection, without scanning
                # the repo again. Source invalidation also invalidates ranked output.
                bundle, _ = self._rank_cache.get(
                    self.context_ranker,
                    lambda: _invoke(
                        self.context_ranker,
                        {
                            "ctx": bundle,
                            "query": context_query or "",
                            "top_k": context_top_k,
                            "recent_files": [str(p) for p in context_files or []],
                        },
                    ),
                    cache_key=(self.context_cache.version, context_query, context_top_k),
                    refresh=refresh,
                )
            return bundle, status
        except TypeError as exc:
            raise PipelineError("Context collector must return ContextBundle") from exc

    def warmup(
        self,
        *,
        repo=None,
        markdown=None,
        chat=None,
        audio=None,
        sample_rate=SAMPLE_RATE,
        refresh_context=False,
        context_revision=None,
        context_files=None,
        context_query=None,
        context_top_k=64,
    ) -> dict[str, Any]:
        """Prepare context and ASR before recording; invoke through PipelineWorker.

        Warm workers retain their locked session until close/release. Direct calls
        and cold workers do not promise residency. Silence loads weights and primes
        VAD/audio processing; representative speech also primes inference kernels.
        No fusion, phoneme, decoder, resolver or LLM stages run here.
        """
        started = time.perf_counter()
        if getattr(self.asr, "is_cloud", False):
            raise PipelineError(
                "Cloud ASR does not support local warmup; use a local session-backed engine."
            )
        samples = normalize_audio(
            np.zeros(SAMPLE_RATE, dtype=np.float32) if audio is None else audio, sample_rate
        )
        warnings: list[str] = []
        t0 = time.perf_counter()
        ctx, status = self.prepare_context(
            repo=repo,
            markdown=markdown,
            chat=chat,
            refresh=refresh_context,
            warnings=warnings,
            context_revision=context_revision,
            context_files=context_files,
            context_query=context_query,
            context_top_k=context_top_k,
        )
        context_ms = (time.perf_counter() - t0) * 1000
        from contextvoice.util import gpu_lock

        t0 = time.perf_counter()
        with gpu_lock() if self.use_gpu_lock else contextlib.nullcontext():
            if self._before_asr is not None:
                self._before_asr()
            # Discard probe output; hints must not turn silence into project terms.
            transcript = self.asr.transcribe(samples, None)
            if not isinstance(transcript, Transcript):
                raise PipelineError("ASR engine must return Transcript")
        return {
            "timings_ms": {
                "context": context_ms,
                "asr": (time.perf_counter() - t0) * 1000,
                "total": (time.perf_counter() - started) * 1000,
            },
            "context_status": status,
            "terms": len(ctx.terms),
            "retained": self._before_asr is not None,
            "warnings": warnings,
            "probe": "silence" if audio is None else "provided",
        }

    def transcribe_file(self, path: str | Path, **kwargs: Any) -> PipelineResult:
        audio, sample_rate = read_audio(path)
        return self.transcribe(audio, sample_rate, **kwargs)

    def stream_raw(self, audio, ctx=None):
        """Run only ASR on the model-owner thread; no nested text/GPU stage."""
        if self._before_asr is not None:
            self._before_asr()
        return self.asr.transcribe(audio, ctx if self.options.asr_hints else None)

    def as_evaluator(self) -> Callable:
        """Adapt eval's `(audio, context)` contract while retaining per-stage timings."""
        try:
            from contextvoice.eval import PipelineOutput
        except ImportError as exc:
            raise ComponentUnavailable(
                "Evaluation adapter requires the eval worker package."
            ) from exc

        def evaluate_audio(audio: np.ndarray, context: ContextBundle) -> Any:
            result = self.transcribe(audio, ctx=context)
            return PipelineOutput(result.text, result.timings_ms)

        return evaluate_audio

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        *,
        ctx: ContextBundle | None = None,
        repo: str | Path | None = None,
        markdown: list[str | Path] | None = None,
        chat: str | Path | None = None,
        refresh_context: bool = False,
        context_revision=None,
        context_files=None,
        context_query=None,
        context_top_k=64,
        memory_context: dict[str, str] | None = None,
    ) -> PipelineResult:
        started = time.perf_counter()
        timings: dict[str, float] = {}
        warnings: list[str] = []
        stage_status: dict[str, str] = {}
        decisions: list[dict[str, Any]] = []

        def stage(name: str, call: Callable) -> Any:
            t0 = time.perf_counter()
            result = call()
            timings[name] = (time.perf_counter() - t0) * 1000
            return result

        samples = stage("audio", lambda: normalize_audio(audio, sample_rate))
        if ctx is None:
            ctx, stage_status["context"] = stage(
                "context",
                lambda: self.prepare_context(
                    repo=repo,
                    markdown=markdown,
                    chat=chat,
                    refresh=refresh_context,
                    warnings=warnings,
                    context_revision=context_revision,
                    context_files=context_files,
                    context_query=context_query,
                    context_top_k=context_top_k,
                ),
            )
        else:
            stage_status["context"] = "provided"
        if not isinstance(ctx, ContextBundle):
            raise PipelineError("Context collector must return ContextBundle")
        memory = self.personal_memory()
        memory_scope = memory_context if memory_context is not None else ({"repo": str(repo)} if repo else {})
        if memory is not None:
            remembered = stage("personal_memory", lambda: memory.terms(context=memory_scope))
            ctx = ContextBundle(terms=[*ctx.terms, *remembered], snippets=list(ctx.snippets), summary=ctx.summary)
            stage_status["personal_memory"] = "explicit_review_only"
        if self.use_gpu_lock:
            from contextvoice.util import gpu_lock

            lock = gpu_lock()
        else:
            lock = contextlib.nullcontext()
        with lock:
            asr_context = None
            stage_status["asr_hints"] = "disabled"
            if self.options.asr_hints:
                if _supports_asr_context(self.asr):
                    asr_context = ctx
                    stage_status["asr_hints"] = "enabled"
                else:
                    stage_status["asr_hints"] = "unsupported"
                    warnings.append(
                        "Selected ASR engine does not support context hints; hints skipped."
                    )
            if getattr(self.asr, "needs_context_for_routing", False):
                # The hybrid engine keeps its local ASR unhinted; this bundle
                # selects uncertain clips and guides only an opted-in cloud call.
                asr_context = ctx
                stage_status["asr_hints"] = "routing_only"

            def run_asr():
                if self._before_asr is not None:
                    self._before_asr()
                return self.asr.transcribe(samples, asr_context)

            transcript = stage("asr", run_asr)
            if not isinstance(transcript, Transcript):
                raise PipelineError("ASR engine must return Transcript")
            raw_transcript = transcript
            if getattr(self.asr, "needs_context_for_routing", False):
                owner = getattr(self.asr, "instance", self.asr)
                trace = getattr(owner, "last_result", None)
                status = getattr(trace, "cloud_status", None)
                if status in {"not_routed", "disabled", "unavailable", "ok", "empty", "failed"}:
                    stage_status["hybrid_cloud"] = status
                if status in {"failed", "empty", "unavailable"}:
                    warnings.append("Hybrid cloud correction was unavailable; heard text was kept.")

            def decode(rich: RichTranscript, phones: PhoneSeq | None) -> RichTranscript:
                decoded = stage(
                    "decoder",
                    lambda: _invoke_decoder(
                        self.decoder,
                        {
                            "rich": rich,
                            # Span-callable APIs name their rich input `transcript`.
                            # N-best adapters explicitly run before fusion instead.
                            "transcript": (rich.base or transcript) if before_fusion else rich,
                            "asr_transcript": rich.base or transcript,
                            "phones": phones if phones is not None else rich.phones,
                            "ctx": ctx,
                            "audio": samples,
                            "model": self.options.model,
                        },
                    ),
                )
                # Decoder worker returns reports, preserving abstention/fallback visibility.
                status = getattr(decoded, "status", None)
                if isinstance(status, str):
                    stage_status["decoder"] = status
                    if status.startswith("fallback:"):
                        warnings.append(f"Decoder {status}; retained safe output.")
                if isinstance(getattr(decoded, "rich", None), RichTranscript):
                    decoded = decoded.rich
                elif isinstance(getattr(decoded, "transcript", None), Transcript):
                    decoded = decoded.transcript
                if isinstance(decoded, RichTranscript):
                    return decoded
                if isinstance(decoded, Transcript):
                    return plain_rich(decoded, phones)
                if isinstance(decoded, str):
                    return RichTranscript(
                        [
                            Span(
                                transcript.text,
                                0,
                                len(samples) / SAMPLE_RATE,
                                [Candidate(decoded, 1.0, "llm")],
                            )
                        ],
                        transcript,
                        phones,
                    )
                raise PipelineError(
                    "Decoder must return RichTranscript, Transcript, str, or decoder report"
                )

            before_fusion = getattr(self.decoder, "phase", None) == "before_fusion" or (
                getattr(self.decoder, "__module__", None) == "contextvoice.decoder.api"
                and getattr(self.decoder, "__name__", None) == "rescore"
            )
            if self.decoder and before_fusion:
                rescored = decode(plain_rich(transcript), None)
                transcript = rescored.base or transcript
            phones = (
                stage("phonetic", lambda: self.phonetic.recognize(samples))
                if self.phonetic
                else None
            )
            if phones is not None and not isinstance(phones, PhoneSeq):
                raise PipelineError("Phonetic engine must return PhoneSeq")
            fusion = self.fusion
            if fusion is None and self.auto_fusion:
                try:
                    _symbol(["contextvoice.fusion:fuse", "contextvoice.fusion.matcher:fuse"])
                    fusion = lambda transcript, phones, ctx: _builtin_fusion(
                        transcript, phones, ctx, mode=self.options.fusion_mode
                    )
                except ComponentUnavailable as exc:
                    warnings.append(str(exc) + " Returning unmodified ASR text.")
            rich = (
                stage("fusion", lambda: fusion(transcript, phones or PhoneSeq(), ctx))
                if fusion
                else plain_rich(transcript, phones)
            )
            if not isinstance(rich, RichTranscript):
                raise PipelineError("Fusion stage must return RichTranscript")
            if self.decoder and not before_fusion:
                rich = decode(rich, phones)
            if self._decision is not None:
                rich = stage("decision", lambda: self._decision(rich, ctx, decisions))
                if not isinstance(rich, RichTranscript):
                    raise PipelineError("Decision stage must return RichTranscript")
                stage_status["decision"] = self.options.decision
            def resolve_transcript():
                return stage(
                    "resolver",
                    lambda: _invoke(
                        self.resolver,
                        {
                            "rich": rich,
                            "ctx": ctx,
                            "model": self.options.model,
                            "raw_transcript": raw_transcript,
                        },
                    ),
                )

            # Text-only generation needs no GPU lease while the provider runs.
            generative = isinstance(self.resolver, (_GenerativeStage, _IncrementalStage))
            resolved = resolve_transcript() if self.resolver and not generative else None
            if resolved is not None and not isinstance(resolved, str):
                raise PipelineError("Resolver must return str")
        if generative:
            resolved = resolve_transcript()
            if not isinstance(resolved, str):
                raise PipelineError("Resolver must return str")
            report = getattr(self.resolver, "last_result", None)
            if report is None:
                report = type("ResolverStatus", (), {"status": "ok"})()
            stage_status["resolver"] = report.status
            if report.status.startswith("fallback:"):
                warnings.append("Generative correction unavailable; previous text was kept.")
            elif report.status == "ok" and resolved != raw_transcript.text:
                # Review actual returned edits; these are not calibrated choices.
                from difflib import SequenceMatcher

                heard_tokens = list(re.finditer(r"\S+|\s+", raw_transcript.text))
                output_tokens = list(re.finditer(r"\S+|\s+", resolved))
                for operation, a, b, c, d in SequenceMatcher(
                    None, [m.group() for m in heard_tokens],
                    [m.group() for m in output_tokens], autojunk=False,
                ).get_opcodes():
                    if operation == "equal":
                        continue
                    start = heard_tokens[a].start() if a < len(heard_tokens) else len(raw_transcript.text)
                    end = heard_tokens[b - 1].end() if b > a else start
                    output_start = output_tokens[c].start() if c < len(output_tokens) else len(resolved)
                    output_end = output_tokens[d - 1].end() if d > c else output_start
                    choice = resolved[output_start:output_end]
                    decisions.append({
                        "backend": "generative", "experimental": True,
                        "span_index": None, "start_char": start, "end_char": end,
                        "output_start_char": output_start, "output_end_char": output_end,
                        "heard": raw_transcript.text[start:end], "choice": choice,
                        "selected": choice, "candidate": choice, "action": "suggest",
                        "probability": None, "reason": "generative_rewrite",
                    })
        if self.options.acoustic_verify:
            if getattr(self.asr, "needs_context_for_routing", False):
                owner = getattr(self.asr, "instance", self.asr)
                trace = getattr(owner, "last_result", None)
                stage_status["acoustic_verify"] = (
                    "hybrid:" + trace.verification_policy
                    if getattr(trace, "verification_policy", None) else "hybrid:unavailable"
                )
            else:
                previous = resolved if resolved is not None else rich.plain()

                def verify_acoustics():
                    from contextvoice.acoustic_verify.stage import VerificationResult, verify_local

                    owner = self.asr._get() if isinstance(self.asr, _LazyEngine) else self.asr
                    session = getattr(owner, "session", None)
                    if not callable(session):
                        return VerificationResult(previous, "unsupported:no_local_session")
                    try:
                        with session():
                            return verify_local(
                                samples, raw_transcript, ctx, owner, local_text=previous
                            )
                    except Exception:  # noqa: BLE001 -- model errors must retain output without private payloads.
                        return VerificationResult(previous, "fallback:local_model_unavailable")

                verified = stage("acoustic_verify", verify_acoustics)
                stage_status["acoustic_verify"] = verified.status
                bounds, offset = [], 0
                for index, span in enumerate(rich.spans):
                    bounds.append((index, offset, offset + len(span.heard)))
                    offset += len(span.heard)
                for span in verified.verified_spans:
                    index = next(
                        (i for i, a, b in bounds if a <= span.start_char < span.end_char <= b),
                        None,
                    )
                    decisions.append({
                        "backend": "acoustic", "experimental": True, "policy": verified.policy_id,
                        "span_index": index, "start_char": span.start_char,
                        "end_char": span.end_char, "heard": span.heard,
                        "selected": span.selected_text if span.outcome == "candidate" else None,
                        "choice": span.selected_text if span.outcome == "candidate" else span.heard,
                        "action": "suggest" if span.outcome == "candidate" else "abstain",
                        "candidate": span.selected_text, "probability": None,
                        "reason": "acoustic_candidate" if span.outcome == "candidate" else "acoustic_unresolved",
                    })
                if verified.text != previous:
                    resolved = verified.text
                if verified.status.startswith(("fallback:", "unsupported:")):
                    warnings.append("Acoustic verification unavailable; previous text was kept.")
        proposals = []
        if self.options.proposal_gate != "none":
            proposed = resolved if resolved is not None else rich.plain()

            def gate_proposals():
                gate = _symbol(["contextvoice.resolve.proposal_gate:gate"])
                acoustic = None
                if self.options.proposal_gate == "acoustic":
                    make = _symbol(["contextvoice.acoustic_verify.proposal_bridge:make_proposal_callback"])
                    owner = self.asr._get() if isinstance(self.asr, _LazyEngine) else self.asr
                    spans = _symbol(["contextvoice.resolve.proposal_gate:proposal_spans"])(raw_transcript.text, proposed)
                    config_type = _symbol(["contextvoice.acoustic_verify.proposal_bridge:ProposalAcousticConfig"])
                    acoustic = make(samples, raw_transcript, owner, spans=spans,
                                    config=config_type(), language=None if self.options.asr_language == "auto" else self.options.asr_language)
                config_type = _symbol(["contextvoice.resolve.proposal_gate:GateConfig"])
                # S auto uses heard-text language heuristics; mixed/unknown abstains.
                # This is engineering support, never human-verified language evidence.
                language = {"en": "en-us", "nl": "nl"}.get(self.options.asr_language, "auto")
                return gate(raw_transcript, proposed, ctx, acoustic=acoustic,
                            config=config_type(language=language))

            try:
                gated = stage("proposal_gate", gate_proposals)
                if not isinstance(gated.text, str):
                    raise PipelineError("Proposal gate must return text")
                if memory is not None:
                    apply_review_veto(gated, memory, memory_scope)
                proposals = gated.to_dict()["decisions"]
                resolved = gated.text
                stage_status["proposal_gate"] = "ok"
            except Exception:  # Provider/acoustic errors can contain private payloads.
                resolved = raw_transcript.text
                stage_status["proposal_gate"] = "fallback:heard"
                warnings.append("Proposal verification unavailable; heard text was kept.")
        timings["total"] = (time.perf_counter() - started) * 1000
        result = PipelineResult(rich, ctx, timings, warnings, resolved, stage_status, decisions,
                                raw=raw_transcript.text, proposals=proposals,
                                output_mode=self.options.output_mode)
        try:
            result.format("agent")
        except ComponentUnavailable:
            if self.options.output_mode == "agent":
                raise
        return result

    def close(self) -> None:
        self.clear_context()
        if self._decision is not None:
            self._decision.close()
        # Only release engines assembled here; injected engines stay caller-owned.
        engines = [
            engine
            for engine in (self.asr, self.phonetic)
            if isinstance(engine, _LazyEngine) and engine.instance is not None
        ]
        if not engines:
            # An unused worker owns no native resources. In particular, a
            # failed nonblocking GPU lease must not block on an empty shutdown.
            return
        from contextvoice.util import gpu_lock

        with gpu_lock() if self.use_gpu_lock else contextlib.nullcontext():
            failure = None
            for engine in engines:
                try:
                    engine.close()
                except BaseException as exc:  # noqa: BLE001 - cleanup must survive interrupts
                    # Give every owned engine its cleanup opportunity, then
                    # propagate the first failure with its original traceback.
                    if failure is None:
                        failure = exc
            if failure is not None:
                raise failure


class _GenerativeStage:
    """Opt-in text correction; retains prior output on provider/schema failure."""

    def __init__(self, options: PipelineOptions):
        self.options = options
        self.instance = None
        self.last_result = None

    def __call__(self, rich, ctx, model, raw_transcript=None):
        if self.instance is None:
            from contextvoice.resolve.generative import GenerativeConfig, GenerativeResolver

            self.instance = GenerativeResolver(
                allow_cloud=self.options.allow_cloud,
                config=GenerativeConfig(model=model, mode=self.options.generative_mode,
                                        tag="app-generative", budget_usd=2),
            )
        raw = raw_transcript or rich.base or Transcript("".join(s.heard for s in rich.spans))
        self.last_result = self.instance.resolve(raw, ctx)
        return rich.plain() if self.last_result.status.startswith("fallback:") else self.last_result.text


class _IncrementalStage:
    """Batch fallback for a server configured for incremental correction."""
    def __init__(self, options):
        self.options = options
        self.last_result = None

    def __call__(self, rich, ctx, model, raw_transcript=None):
        from contextvoice.resolve.incremental import IncrementalConfig, IncrementalResolver
        raw = raw_transcript or rich.base or Transcript("".join(s.heard for s in rich.spans))
        with IncrementalResolver(ctx, allow_cloud=self.options.allow_cloud,
                                 config=IncrementalConfig(model=model, tag="app-incremental", budget_usd=2)) as resolver:
            self.last_result = resolver.update(raw.text, final=True)
        return self.last_result.text


class _DecisionStage:
    """Load an explicitly selected decider once; leave the default path untouched."""

    def __init__(self, options: PipelineOptions):
        self.options = options
        self.decider = None

    def _get(self):
        if self.decider is None:
            mode = self.options.decision
            if mode == "heard-first":
                self.decider = _symbol(["contextvoice.decision:heard_first"])()
            elif mode == "trained":
                thresholds = _symbol(["contextvoice.decision:Thresholds"])(substitute_p=0.98)
                self.decider = _symbol(["contextvoice.decision:trained"])(
                    self.options.decision_model, thresholds=thresholds
                )
            elif mode == "llm":
                self.decider = _symbol(["contextvoice.decision:llm"])(self.options.model)
            else:
                backend = _symbol(["contextvoice.decision.typesafe:TypeSafeBackend"])()
                thresholds = _symbol(["contextvoice.decision:Thresholds"])(auto_substitute=False, show_uncalibrated=True)
                self.decider = _symbol(["contextvoice.decision:Decider"])(backend, thresholds=thresholds)
        return self.decider

    def __call__(self, rich, ctx, metadata):
        decisions = []
        function = _symbol(["contextvoice.decision:apply_decisions"])
        updated = function(rich, ctx, decider=self._get(), decisions=decisions)
        metadata.extend(asdict(decision) for decision in decisions)
        return updated

    def close(self):
        self.decider = None


def _lazy_function(targets: list[str], *, llm: bool = False) -> Callable:
    def call(**values: Any) -> Any:
        return _invoke(_symbol(targets), values, require_model=llm)

    return call


def _application_chat(messages: list[dict], **kwargs: Any) -> Any:
    """Use the app's assigned spend tag, including when adapting a decoder worker class."""
    from contextvoice.llm import chat

    kwargs.pop("tag", None)
    return chat(messages, tag="app", **kwargs)


class _ClassDecoder:
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.phase = "before_fusion" if kind == "rescore" else "after_fusion"

    def __call__(self, **values: Any) -> Any:
        class_name = "NBestRescorer" if self.kind == "rescore" else "ConstrainedSpanDecoder"
        module = "rescore" if self.kind == "rescore" else "spans"
        constructor = _symbol(
            [f"contextvoice.decoder:{class_name}", f"contextvoice.decoder.{module}:{class_name}"]
        )
        decoder = _invoke(
            constructor,
            {"model": values["model"], "chat_fn": _application_chat},
            require_model=True,
        )
        if self.kind == "rescore":
            return decoder.rescore(values["transcript"], values["ctx"])
        # Fusion may already supply better boundaries. Otherwise let the decoder build spans.
        if any(span.ambiguous for span in values["rich"].spans):
            return decoder.decode(values["rich"], values["ctx"])
        return decoder.transcribe(values["asr_transcript"], values["phones"], values["ctx"])


class _PublicDecoder:
    """Public **options are decoder settings, not arbitrary pipeline stage inputs."""

    def __init__(self, kind: str):
        self.kind = kind
        self.phase = "before_fusion" if kind == "rescore" else "after_fusion"

    def __call__(self, **values: Any) -> Any:
        function = _symbol([f"contextvoice.decoder:{self.kind}"])
        kwargs = {name: values[name] for name in ("transcript", "ctx", "model")}
        if self.kind == "decode":
            kwargs["phones"] = values["phones"]
        kwargs["chat_fn"] = _application_chat
        return _invoke(function, kwargs, require_model=True)


def create_pipeline(options: PipelineOptions | None = None) -> Pipeline:
    options = options or PipelineOptions()
    options.validate()
    asr_targets = {
        "whisper": ["contextvoice.asr:WhisperEngine", "contextvoice.asr.whisper:WhisperEngine"],
        "parakeet": ["contextvoice.asr:ParakeetEngine", "contextvoice.asr.parakeet:ParakeetEngine"],
        "gemini-audio": ["contextvoice.asr.cloud:GeminiAudioEngine"],
        "openrouter": ["contextvoice.asr.openrouter_transcribe:OpenRouterTranscribeEngine"],
        "cloud-chunks": ["contextvoice.asr.cloud_chunks:CloudChunkEngine"],
        "hybrid": ["contextvoice.asr.hybrid:WhisperHybridEngine"],
        "gemini-lite": ["contextvoice.asr.fast_audio:FastAudioEngine"],
    }
    targets = asr_targets.get(options.asr)
    if targets is None:
        if ":" not in options.asr:
            raise PipelineError(
                "asr must be whisper, parakeet, hybrid, gemini-lite, gemini-audio, openai-transcribe, or module:EngineClass"
            )
        targets = [options.asr]
    phonetic = None
    if options.phonetic != "none":
        if options.phonetic in {"wav2vec2", "phoneme"}:
            phone_targets = [
                "contextvoice.phonetics:PhonemeEngine",
                "contextvoice.phonetics.engine:PhonemeEngine",
            ]
        elif ":" in options.phonetic:
            phone_targets = [options.phonetic]
        else:
            raise PipelineError("phonetic must be none, wav2vec2, or module:EngineClass")
        phonetic = _LazyEngine(phone_targets, options.device)
    fusion = None
    if options.fusion == "phonetic":
        fusion = lambda transcript, phones, ctx: _builtin_fusion(
            transcript, phones, ctx, mode=options.fusion_mode
        )
    elif options.fusion in {"suggestions", "code-suggestions", "lexicon"} or ":" in options.fusion:
        target = (
            "contextvoice.fusion.suggestions:suggest"
            if options.fusion == "suggestions"
            else "contextvoice.fusion.code_suggestions:suggest"
            if options.fusion == "code-suggestions"
            else "contextvoice.fusion.lexicon_candidates:suggest"
            if options.fusion == "lexicon"
            else options.fusion
        )
        lazy_fusion = _lazy_function([target])
        fusion = lambda transcript, phones, ctx: lazy_fusion(
            transcript=transcript, phones=phones, ctx=ctx
        )
    decoder = None
    if options.decoder != "none":
        if options.decoder in {"rescore", "decode"}:
            decoder = _ClassDecoder(options.decoder)
        elif options.decoder in {
            "contextvoice.decoder:decode",
            "contextvoice.decoder.api:decode",
            "contextvoice.decoder:rescore",
            "contextvoice.decoder.api:rescore",
        }:
            decoder = _PublicDecoder(options.decoder.rsplit(":", 1)[1])
        elif ":" in options.decoder:
            decoder = _lazy_function([options.decoder], llm=True)
        else:
            raise PipelineError("decoder must be none, rescore, decode, or module:function")
    resolver = None
    if options.resolver == "generative":
        resolver = _GenerativeStage(options)
    elif options.resolver == "incremental":
        resolver = _IncrementalStage(options)
    elif options.resolver != "none":
        if options.resolver in {"llm", "resolve"}:
            resolver_targets = [
                "contextvoice.resolve:resolve",
                "contextvoice.resolve.resolver:resolve",
            ]
        elif ":" in options.resolver:
            resolver_targets = [options.resolver]
        else:
            raise PipelineError("resolver must be none, llm, or module:function")
        resolver = _lazy_function(resolver_targets, llm=True)
    return Pipeline(
        _LazyEngine(
            targets,
            options.device,
            allow_cloud=options.allow_cloud,
            cloud=options.asr in {"hybrid", "gemini-lite", "gemini-audio", "openrouter", "cloud-chunks"},
            model=options.asr_model if options.asr in {"openrouter", "cloud-chunks"} else options.model
            if options.asr in {"hybrid", "gemini-lite", "gemini-audio"} and options.model.startswith("google/gemini-")
            else "google/gemini-3.1-flash-lite-preview" if options.asr == "gemini-lite"
            else None,
            needs_context_for_routing=options.asr == "hybrid",
            owns_gpu_lock=options.asr == "hybrid",
            acoustic_verify=options.acoustic_verify,
            language=options.asr_language,
            tag=options.asr_tag,
            budget_usd=options.asr_budget_usd,
        ),
        phonetic=phonetic,
        fusion=fusion,
        decoder=decoder,
        resolver=resolver,
        options=options,
        use_gpu_lock=options.device != "cpu"
        or options.decoder != "none"
        or options.resolver != "none",
        auto_fusion=options.fusion == "auto",
    )
