"""Opt-in research candidates from context pronunciation and DEV confusion memory.

Text-derived scores are NOT acoustic evidence or probabilities. This module never
selects a replacement, adds an absent entity, mutates a bundle, or invokes a model.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from functools import lru_cache
from itertools import pairwise

from contextvoice.fusion import code_suggestions, suggestions
from contextvoice.fusion.result import FusedTranscript
from contextvoice.phonetics.g2p import g2p, spoken_text
from contextvoice.phonetics.phones import phone_distance
from contextvoice.types import Candidate, ContextBundle, Span, Term, Transcript

TOKEN = re.compile(r"[^\W_]+(?:[.'’/_-][^\W_]+)*", re.UNICODE)
LETTER_NAMES = dict(
    zip(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        (
            "ay",
            "bee",
            "see",
            "dee",
            "ee",
            "eff",
            "gee",
            "aitch",
            "eye",
            "jay",
            "kay",
            "ell",
            "em",
            "en",
            "oh",
            "pee",
            "cue",
            "ar",
            "ess",
            "tee",
            "you",
            "vee",
            "double you",
            "ex",
            "why",
            "zee",
        ),
    )
)


@dataclass(frozen=True)
class SpokenConfig:
    max_terms: int = 128
    max_forms: int = 8
    max_span_words: int = 4
    max_alternatives: int = 5
    max_spans: int = 12
    min_lexical_similarity: float = 0.3
    max_proxy_distance: float = 0.24
    min_score: float = 0.72
    acronym_proxy_distance: float = 0.30
    acronym_lexical_similarity: float = 0.50
    split_acronyms: bool = True
    memory: bool = False

    def __post_init__(self):
        for name, upper in (
            ("max_terms", 256),
            ("max_forms", 16),
            ("max_span_words", 6),
            ("max_alternatives", 8),
            ("max_spans", 16),
        ):
            if type(getattr(self, name)) is not int or not 1 <= getattr(self, name) <= upper:
                raise ValueError(f"invalid {name}")
        for name in (
            "min_lexical_similarity",
            "max_proxy_distance",
            "min_score",
            "acronym_proxy_distance",
            "acronym_lexical_similarity",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"invalid {name}")


def normal(text: str) -> str:
    return " ".join(m.group().casefold() for m in TOKEN.finditer(text))


def spoken_forms(text: str) -> list[str]:
    """Spelling rules only: acronym word/letters, compounds and punctuation names."""
    spaced = spoken_text(text)
    forms = [text, spaced, spaced.casefold()]
    if re.fullmatch(r"[A-Z]{2,8}s?", text):
        letters = text.rstrip("s")
        suffix = "s" if text.endswith("s") else ""
        forms.extend(
            (" ".join(letters) + suffix, " ".join(LETTER_NAMES[c] for c in letters) + suffix)
        )
        # Lower-case eSpeak treats a pronounceable acronym as a word (NITE).
        if re.search(r"[AEIOU]", letters):
            forms.append(text.casefold())
    if re.search(r"[./_-]", text):
        named = re.sub(r"\.", " dot ", text)
        named = re.sub(r"/", " slash ", named)
        named = re.sub(r"_", " underscore ", named)
        forms.append(" ".join(spoken_text(named).casefold().split()))
    return list(dict.fromkeys(f.strip() for f in forms if f.strip()))


def expand_context(
    ctx: ContextBundle, aliases: dict[str, list[str]] | None = None
) -> ContextBundle:
    """Aliases attach only to existing terms; new model-produced entities are ignored."""
    aliases = aliases or {}
    terms = []
    for term in ctx.terms:
        extra = [
            f
            for f in aliases.get(term.text, [])
            if isinstance(f, str) and 0 < len(f) <= 80 and not any(c in f for c in "\r\n\t")
        ]
        terms.append(
            replace(
                term,
                spoken_forms=list(
                    dict.fromkeys([*term.spoken_forms, *spoken_forms(term.text), *extra])
                ),
                ipa=None,
            )
        )
    return ContextBundle(terms, list(ctx.snippets), ctx.summary)


def resolver_context(
    ctx: ContextBundle,
    rich: FusedTranscript,
    *,
    aliases: dict[str, list[str]] | None = None,
    memory: list[dict] | None = None,
    max_snippets: int = 6,
) -> ContextBundle:
    """Transport offered entities and bounded PRIOR mentions to a choice resolver.

    Reweighting controls serialization order only. It is not stronger entity or
    acoustic evidence. No transcript, reference, target label or model generation
    supplies snippet text. Composite candidates require both original entities.
    """
    term_map = {t.text: t for t in ctx.terms}
    wanted = set()
    for span in rich.spans:
        for candidate in span.candidates[1:]:
            parts = _parts(candidate.text, term_map)
            if parts:
                wanted.update(t.text for t in parts)
    combined = {k: list(v) for k, v in (aliases or {}).items()}
    for record in memory or []:
        if record.get("count", 0) > 0 and record.get("term") in wanted:
            combined.setdefault(record["term"], []).append(record["heard"])
    expanded = expand_context(ctx, combined)
    # Fixed unit weights explicitly communicate ordering, not invented confidence.
    terms = [
        replace(
            t,
            weight=2.0 if t.text in wanted else 1.0,
            spoken_forms=list(
                dict.fromkeys(
                    [*term_map[t.text].spoken_forms, *combined.get(t.text, []), *t.spoken_forms]
                )
            ),
        )
        for t in expanded.terms
    ]
    snippets = []
    # Latest prior occurrences help long cumulative transcripts; each excerpt is
    # verbatim, bounded and deduplicated. No combinatorial context ranking model.
    for name in sorted(wanted):
        pattern = re.compile(r"(?<!\w)" + re.escape(name) + r"(?!\w)", re.IGNORECASE)
        mentions = [(s, match) for s in ctx.snippets for match in pattern.finditer(s)]
        for snippet, match in reversed(mentions[-2:]):
            excerpt = snippet[max(0, match.start() - 120) : match.end() + 160]
            if excerpt not in snippets:
                snippets.append(excerpt)
            if len(snippets) >= max_snippets:
                break
        if len(snippets) >= max_snippets:
            break
    if len(snippets) < max_snippets and ctx.snippets:
        tail = ctx.snippets[-1][-500:]
        if tail not in snippets:
            snippets.append(tail)
    return ContextBundle(terms, snippets, ctx.summary)


def _parts(text: str, terms: dict[str, Term]) -> list[Term] | None:
    """A memory may name one supplied term or a pair of supplied acronyms."""
    if text in terms:
        return [terms[text]]
    components = text.split()
    if len(components) == 2 and all(
        p in terms and re.fullmatch(r"[A-Z]{2,8}", p) for p in components
    ):
        return [terms[p] for p in components]
    return None


@lru_cache(maxsize=32768)
def proxy_distance(left: str, right: str) -> float:
    a, b = g2p(left), g2p(right)
    return phone_distance(a, b) if a and b else 1.0


def suggest(
    transcript: Transcript,
    ctx: ContextBundle | None,
    *,
    config: SpokenConfig | None = None,
    aliases: dict[str, list[str]] | None = None,
    memory: list[dict] | None = None,
) -> FusedTranscript:
    """Add bounded pronunciation proposals to unchanged v3 proposals; heard stays first."""
    cfg = config or SpokenConfig()
    baseline = code_suggestions.suggest(transcript, ctx)
    if not ctx or not transcript.text or len(transcript.text) > 4096 or len(ctx.terms) > 4096:
        return baseline
    tokens = list(TOKEN.finditer(transcript.text))
    if len(tokens) > 256:
        return baseline
    expanded = expand_context(ctx, aliases)
    term_map = {
        t.text: t
        for t in ctx.terms
        if t.text and len(t.text) <= 80 and math.isfinite(t.weight) and t.weight > 0
    }
    prepared = []
    for term in sorted(expanded.terms, key=lambda t: (-t.weight, t.text))[: cfg.max_terms]:
        if term.text not in term_map or len(term.text) < 2:
            continue
        # Retain one form per pronunciation, so aliases cannot be truncated by
        # redundant written/spaced spellings.
        forms, seen = [], set()
        for form in term.spoken_forms:
            if len(form) > 80 or len(form.split()) > cfg.max_span_words:
                continue
            try:
                pronunciation = g2p(form)
            except (ImportError, OSError, RuntimeError):
                return baseline
            if pronunciation and pronunciation not in seen:
                forms.append(form)
                seen.add(pronunciation)
        prepared.append((term_map[term.text], forms[: cfg.max_forms]))
    protected = [
        m.span()
        for term in term_map.values()
        for m in re.finditer(r"(?<!\w)" + re.escape(term.text) + r"(?!\w)", transcript.text)
    ]
    proposals = {}
    offset = 0
    for span in baseline.spans:
        if span.ambiguous:
            proposals[(offset, offset + len(span.heard))] = list(span.candidates[1:])
        offset += len(span.heard)
    acronym_terms = [t for t in term_map.values() if re.fullmatch(r"[A-Z]{2,8}", t.text)]
    memory_index = {}
    if cfg.memory:
        for record in memory or []:
            parts = _parts(record.get("term", ""), term_map)
            if parts and record.get("count", 0) >= 1:
                memory_index.setdefault(normal(record["heard"]), []).append((record, parts))
    try:
        for first in range(len(tokens)):
            for count in range(1, min(cfg.max_span_words, len(tokens) - first) + 1):
                subset = tokens[first : first + count]
                if any(
                    not re.fullmatch(r"[ \t]+", transcript.text[a.end() : b.start()])
                    for a, b in pairwise(subset)
                ):
                    break
                start, end = subset[0].start(), subset[-1].end()
                if code_suggestions._boundary(transcript.text, start, end):
                    continue
                if any(a < end and b > start for a, b in protected):
                    continue
                heard = transcript.text[start:end]
                words = normal(heard).split()
                syntax_words = spoken_text(heard).casefold().split()
                # Keep negation/function words protected, except explicit letter
                # runs such as N I T E. Never match a bare single-letter pronoun.
                letter_run = len(words) >= 2 and all(len(w) == 1 for w in words)
                if not letter_run and (
                    any(w in suggestions._SYNTAX for w in syntax_words) or len("".join(words)) < 3
                ):
                    continue
                found = list(proposals.get((start, end), []))
                for term, forms in prepared:
                    if term.text == heard:
                        continue
                    best = -1.0
                    for form in forms:
                        # Equal word counts or an explicitly derived phrase:
                        # concatenation matches cannot swallow a correct component.
                        left = "".join(spoken_text(heard).casefold().split())
                        right = "".join(spoken_text(form).casefold().split())
                        if len(left) < 3 or len(right) < 2:
                            continue
                        if suggestions._inflection_change(normal(heard), normal(form)):
                            continue
                        lexical = SequenceMatcher(None, left, right, autojunk=False).ratio()
                        if lexical < cfg.min_lexical_similarity:
                            continue
                        if count > 1 and len(form.split()) == 1 and left != right:
                            continue
                        if left != right and (left in right or right in left):
                            continue
                        distance = proxy_distance(heard, form)
                        score = 0.85 * (1 - distance) + 0.15 * lexical
                        if distance <= cfg.max_proxy_distance and score >= cfg.min_score:
                            best = max(best, score)
                    if best >= cfg.min_score:
                        found.append(Candidate(term.text, best, "context", term))
                # Repair a fused acronym only when an exact supplied acronym is
                # its prefix and the remaining letters support a second one.
                if cfg.split_acronyms and count == 1 and re.fullmatch(r"[A-Z]{5,16}", heard):
                    for left_term in acronym_terms:
                        if not heard.startswith(left_term.text):
                            continue
                        tail = heard[len(left_term.text) :]
                        if len(tail) < 2:
                            continue
                        for right_term in acronym_terms:
                            if right_term.text == left_term.text:
                                continue
                            similarity = SequenceMatcher(None, tail, right_term.text).ratio()
                            if (
                                similarity < cfg.acronym_lexical_similarity
                                or abs(len(tail) - len(right_term.text)) > 2
                            ):
                                continue
                            letters = " ".join(heard)
                            target = " ".join(left_term.text + right_term.text)
                            distance = proxy_distance(letters, target)
                            if distance <= cfg.acronym_proxy_distance:
                                phrase = left_term.text + " " + right_term.text
                                term = Term(
                                    phrase,
                                    weight=min(left_term.weight, right_term.weight),
                                    kind="phrase",
                                    source="context:acronym-pair",
                                )
                                found.append(
                                    Candidate(
                                        phrase,
                                        0.85 * (1 - distance) + 0.15 * similarity,
                                        "context",
                                        term,
                                    )
                                )
                for record, parts in memory_index.get(normal(heard), []):
                    # Context presence is a hard gate. Recurrence ranks evidence;
                    # it does not authorize selection or prove sound identity.
                    score = min(0.99, 0.88 + 0.03 * math.log2(1 + record["count"]))
                    term = (
                        parts[0]
                        if len(parts) == 1
                        else Term(
                            record["term"],
                            weight=min(t.weight for t in parts),
                            kind="phrase",
                            source="context:dev-memory-pair",
                        )
                    )
                    found.append(Candidate(term.text, score, "context", term))
                if found:
                    unique = {}
                    for candidate in found:
                        if (
                            candidate.text not in unique
                            or candidate.score > unique[candidate.text].score
                        ):
                            unique[candidate.text] = candidate
                    proposals[(start, end)] = sorted(
                        unique.values(), key=lambda c: (-c.score, c.text)
                    )[: cfg.max_alternatives]
    except (ImportError, OSError, RuntimeError):
        return baseline
    selected = []
    for (start, end), candidates in sorted(
        proposals.items(), key=lambda p: (-p[1][0].score, -(p[0][1] - p[0][0]), p[0])
    ):
        if len(selected) >= cfg.max_spans:
            break
        if not any(a < end and b > start for a, b, _ in selected):
            selected.append((start, end, candidates))
    spans, cursor = [], 0
    for start, end, candidates in sorted(selected):
        if cursor < start:
            spans.append(Span(transcript.text[cursor:start], 0, 0))
        heard = transcript.text[start:end]
        # No guessed audio boundaries: newly formed spans have unknown times.
        spans.append(Span(heard, 0, 0, [Candidate(heard, 1, "asr"), *candidates]))
        cursor = end
    if cursor < len(transcript.text):
        spans.append(Span(transcript.text[cursor:], 0, 0))
    return FusedTranscript(spans=spans, base=transcript, phones=None)
