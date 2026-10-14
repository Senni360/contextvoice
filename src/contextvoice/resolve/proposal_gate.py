"""Offline span gate: no network, audio model, or reference labels.

Text-bearing dataclass fields are hidden from repr. ``to_dict`` contains private
text and belongs only in caller-approved storage, never an aggregate log.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from time import perf_counter

from contextvoice.types import ContextBundle, Term, Transcript

_TOKENS = re.compile(r"\w+(?:[._/\\-]\w+)*|[^\w\s]", re.UNICODE)


@dataclass(frozen=True)
class GateConfig:
    known_max_distance: float = 0.22
    unknown_max_distance: float = 0.12
    acoustic_max_distance: float = 0.40
    language: str = "en-us"  # "auto" supports English/Dutch; mixed/unknown abstains
    max_span_tokens: int = 12

    def __post_init__(self):
        for name in ("known_max_distance", "unknown_max_distance", "acoustic_max_distance"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("distance thresholds must be finite and in [0,1]")
        if type(self.max_span_tokens) is not int or not 1 <= self.max_span_tokens <= 64:
            raise ValueError("max_span_tokens must be an integer in [1,64]")
        if not isinstance(self.language, str) or not self.language:
            raise ValueError("language must be nonempty")


@dataclass(frozen=True)
class ProposalSpan:
    start: int
    end: int
    proposed_start: int
    proposed_end: int
    heard: str = field(repr=False)
    proposed: str = field(repr=False)


@dataclass(frozen=True)
class AcousticEvidence:
    """Callback verdict on this exact span; scores are NOT probabilities.

    Set measured only after actual audio verification. None means abstention.
    Exceptions/invalid callback payloads fail closed; their text is never kept.
    The callback owns audio/time alignment and must use gpu_lock() for GPU work.
    """

    accepted: bool | None = None
    measured: bool = False
    audio_mean_delta: float | None = None


@dataclass(frozen=True)
class GateDecision:
    span: ProposalSpan
    accepted: bool
    reason: str
    phonetic_distance: float | None = None
    known_token: bool = False
    acoustic: AcousticEvidence | None = None
    acoustic_status: str = "not_requested"

    @property
    def start(self):
        return self.span.start

    @property
    def end(self):
        return self.span.end


@dataclass
class GateResult:
    text: str = field(repr=False)
    heard: str = field(repr=False)
    proposed: str = field(repr=False)
    decisions: list[GateDecision] = field(default_factory=list)
    latency_ms: float = 0.0
    config: GateConfig = field(default_factory=GateConfig)

    def to_dict(self) -> dict:
        """Private serialization including rejected alternatives and raw offsets."""
        return asdict(self)

    @property
    def rejected(self) -> list[GateDecision]:
        return [decision for decision in self.decisions if not decision.accepted]


def _compact(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def _format_only(heard: str, proposed: str) -> bool:
    # Formatting is deliberately narrow: punctuation inside code/path expressions
    # can change meaning. Only trailing sentence punctuation is freely editable.
    if _compact(heard) != _compact(proposed):
        return False
    if heard.casefold() == proposed.casefold():
        return True
    allowed = " _\t\r\n"
    heard = heard.rstrip(".!?, ")
    proposed = proposed.rstrip(".!?, ")
    structural = lambda s: "".join(c for c in s if not c.isalnum() and c not in allowed)
    if structural(heard) != structural(proposed):
        return False
    if any(c.isdigit() for c in heard + proposed):
        return re.sub(r"\s+", " ", heard).strip().casefold() == re.sub(r"\s+", " ", proposed).strip().casefold()
    return True


def _structural_change(heard: str, proposed: str) -> bool:
    # G2P discards punctuation, so it cannot support semantic changes to paths,
    # operators, apostrophes or decimal points. Preserve those for user review.
    marks = re.compile(r"[^\w\s.!?,]|[.!?,](?=\w)")
    if re.findall(r"\d+", heard) != re.findall(r"\d+", proposed):
        return True
    return marks.findall(heard) != marks.findall(proposed)


def detect_clip_language(text: str) -> str:
    """Small transparent function-word heuristic, NOT human language labels.

    Inspect the heard text only, never a model proposal/reference. Code identifiers
    without language evidence are unknown. Real-corpus callers should preserve
    their data worker's detector/provenance when available.
    """
    words = set(re.findall(r"[^\W\d_]+", text.casefold()))
    english = words & {"the", "this", "that", "with", "please", "want", "have",
                       "and", "from", "your", "should", "would", "could", "rename",
                       "change", "keep", "use", "make", "is", "not", "we", "to"}
    dutch = words & {"het", "een", "dat", "dit", "voor", "niet", "maar", "zijn",
                     "met", "ik", "je", "jij", "wil", "heb", "als", "ook", "naar",
                     "moet", "kunnen", "wordt", "deze", "graag", "en"}
    if english and dutch:
        return "mixed"
    if dutch:
        return "nl"
    if english:
        return "en"
    return "unknown"


def proposal_spans(raw: str, proposed: str) -> list[ProposalSpan]:
    """Disjoint edits with offsets into both original strings, including inserts.

    Token matching isolates independent edits; a replace opcode is atomic so a
    multiword identifier is never half accepted. Whitespace between tokens stays
    with the original unless it is inside a replacement span.
    """
    left, right = list(_TOKENS.finditer(raw)), list(_TOKENS.finditer(proposed))
    matcher = SequenceMatcher(None, [m.group() for m in left], [m.group() for m in right],
                              autojunk=False)
    spans = []
    for op, i, j, a, b in matcher.get_opcodes():
        if op == "equal":
            # Internal whitespace-only differences do not need changing.
            continue
        start = left[i].start() if i < len(left) else len(raw)
        end = left[j - 1].end() if j > i else start
        pstart = right[a].start() if a < len(right) else len(proposed)
        pend = right[b - 1].end() if b > a else pstart
        replacement = proposed[pstart:pend]
        if op == "insert" and replacement:
            # Include proposal whitespace at an insertion seam, preserving raw.
            if a > 0:
                pstart = right[a - 1].end()
            if start < len(raw) and b < len(right):
                pend = right[b].start()
            replacement = proposed[pstart:pend]
            if start < len(raw) and a > 0:
                replacement = replacement.lstrip()
        spans.append(ProposalSpan(start, end, pstart, pend, raw[start:end], replacement))
    return spans


def _bundle(ctx: ContextBundle | Mapping | None) -> ContextBundle:
    if ctx is None:
        return ContextBundle()
    if isinstance(ctx, ContextBundle):
        return ctx
    if isinstance(ctx, Mapping):
        return ContextBundle(
            terms=[t if isinstance(t, Term) else Term(**t) for t in ctx.get("terms", [])],
            summary=ctx.get("summary", ""), snippets=list(ctx.get("snippets", [])),
        )
    raise TypeError("ctx must be ContextBundle, mapping or None")


def _support(span: ProposalSpan, ctx: ContextBundle) -> tuple[bool, list[str]]:
    candidate = _compact(span.proposed)
    terms = [t for t in ctx.terms if _compact(t.text) == candidate]
    # A prior snippet can establish spelling, but it cannot establish sound.
    prior = "\n".join([ctx.summary, *ctx.snippets])
    known = bool(terms) or bool(re.search(
        r"(?<!\w)" + re.escape(span.proposed.strip()) + r"(?!\w)", prior, re.IGNORECASE
    ))
    forms = [span.proposed.strip()]
    forms.extend(form for term in terms for form in term.spoken_forms if form.strip())
    return known, list(dict.fromkeys(forms))


def _distance(heard: str, forms: list[str], language: str) -> float | None:
    try:
        from contextvoice.phonetics.g2p import g2p
        from contextvoice.phonetics.phones import phone_distance

        phones = g2p(heard, language)
        targets = [g2p(form, language) for form in forms]
        if not phones or not any(targets):
            return None
        distance = min(phone_distance(phones, target) for target in targets if target)
        return distance if math.isfinite(distance) and 0 <= distance <= 1 else None
    except Exception:  # native library errors may contain private input
        return None


def _acoustic(callback, span):
    if callback is None:
        return None, "not_requested"
    try:
        value = callback(span)
        if value is None:
            return None, "unavailable"
        if isinstance(value, Mapping):
            # Whitelist fields; never retain callback error/debug text.
            value = AcousticEvidence(**{k: value[k] for k in
                ("accepted", "measured", "audio_mean_delta") if k in value})
        if not isinstance(value, AcousticEvidence):
            return None, "invalid"
        if value.accepted is not None and type(value.accepted) is not bool:
            return None, "invalid"
        if type(value.measured) is not bool or (value.audio_mean_delta is not None and (
            type(value.audio_mean_delta) not in (int, float) or
            not math.isfinite(value.audio_mean_delta)
        )):
            return None, "invalid"
        return value, "measured" if value.measured else "unmeasured"
    except Exception:
        return None, "error"


def gate(
    raw: str | Transcript,
    proposed: str,
    ctx: ContextBundle | Mapping | None = None,
    acoustic: Callable[[ProposalSpan], AcousticEvidence | Mapping | None] | None = None,
    *,
    config: GateConfig | None = None,
) -> GateResult:
    """Retain heard spans unless case/format or sound support permits the edit.

    Unknown spellings need a stricter phonetic match. Insertions and deletions
    abstain without a measured positive acoustic verdict. With a callback,
    missing/unmeasured evidence abstains on semantic edits; measured negative
    evidence vetoes. Acoustic positives can relax distance but not long edits.
    Context must be frozen before dictation and must never include gold labels.
    """
    started = perf_counter()
    heard = raw.text if isinstance(raw, Transcript) else raw
    if not isinstance(heard, str) or not isinstance(proposed, str):
        raise TypeError("raw and proposed must be strings or raw Transcript")
    cfg, context = config or GateConfig(), _bundle(ctx)
    language = cfg.language
    if language == "auto":
        language = {"en": "en-us", "nl": "nl"}.get(detect_clip_language(heard), "und")
    result = GateResult(heard, heard, proposed, config=cfg)
    for span in proposal_spans(heard, proposed):
        known, forms = _support(span, context)
        distance, evidence, acoustic_status = None, None, "not_requested"
        accepted, reason = False, "low_phonetic_support"
        formatting = _format_only(span.heard, span.proposed)
        if not _compact(span.heard) and not _compact(span.proposed):
            # Token diffs isolate punctuation from its enclosing expression.
            # A comma/period deletion inside a call is not sentence formatting.
            formatting = formatting and span.end == len(heard) and span.proposed_end == len(proposed)
        if formatting:
            accepted, reason = True, "safe_case_format"
        else:
            evidence, acoustic_status = _acoustic(acoustic, span)
            measured = evidence is not None and evidence.measured and evidence.accepted is True
            if not _compact(span.heard) and not _compact(span.proposed):
                reason = "structural_change_abstain"
            elif _structural_change(span.heard, span.proposed):
                reason = "structural_change_abstain"
            elif max(len(_TOKENS.findall(span.heard)), len(_TOKENS.findall(span.proposed))) > cfg.max_span_tokens:
                reason = "span_too_long"
            elif acoustic is not None and not measured:
                reason = "acoustic_veto" if evidence and evidence.measured and evidence.accepted is False else "acoustic_abstain"
            elif not span.heard.strip() or not span.proposed.strip():
                accepted, reason = measured, "acoustic_supported" if measured else "no_heard_support"
            elif language in {"und", "mixed", "unknown"}:
                reason = "language_abstain"
            else:
                distance = _distance(span.heard, forms, language)
                limit = cfg.acoustic_max_distance if measured else (
                    cfg.known_max_distance if known else cfg.unknown_max_distance
                )
                if distance is None:
                    reason = "phonetics_unavailable"
                elif distance <= limit:
                    accepted, reason = True, "acoustic_supported" if measured else "phonetic_supported"
                elif not known:
                    reason = "unknown_token_abstain"
        result.decisions.append(GateDecision(span, accepted, reason, distance, known, evidence,
                                             acoustic_status))
    for decision in reversed(result.decisions):
        if decision.accepted:
            span = decision.span
            result.text = result.text[:span.start] + span.proposed + result.text[span.end:]
    result.latency_ms = (perf_counter() - started) * 1000
    return result
