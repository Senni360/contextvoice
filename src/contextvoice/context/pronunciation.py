"""Optional, bounded literal pronunciation candidates for existing context terms.

These forms are candidate readings, not ASR corrections or audio/reference labels.
See docs/PRONUNCIATIONS.md for sources and the downstream ambiguity policy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from itertools import islice, product

from contextvoice.types import ContextBundle

# Only literal readings of coding names. No semantic aliases or ASR error table.
# Keys match complete snake/camel/path components, never arbitrary substrings.
_READINGS: dict[str, tuple[str, ...]] = {
    "pytest": ("py test", "pie test"),
    "pytorch": ("py torch", "pie torch"),
    "pydantic": ("py dantic", "pie dantic"),
    "json": ("json", "j s o n"),
    "sql": ("s q l", "sequel"),
    "jsx": ("j s x",),
    "tsx": ("t s x",),
    "npm": ("n p m",),
    "pnpm": ("p n p m",),
    "cli": ("c l i",),
    "api": ("a p i",),
    "http": ("h t t p",),
    "https": ("h t t p s",),
    "httpx": ("h t t p x",),
    "fastapi": ("fast a p i",),
    "numpy": ("num py", "num pie"),
    "scipy": ("sci py", "sigh pie"),
    "sqlalchemy": ("s q l alchemy", "sequel alchemy"),
    "typescript": ("type script",),
    "javascript": ("java script",),
    "tensorflow": ("tensor flow",),
    "sklearn": ("s k learn",),
    "scikitlearn": ("scikit learn",),
    "vite": ("veet",),
}
_PARTS = re.compile(r"[A-Z]+(?=[A-Z][a-z]|[0-9]|$)|[A-Z]?[a-z]+|[0-9]+")
_CHUNKS = re.compile(r"[A-Za-z0-9]+|[./\\]")
_SAFE_TEXT = re.compile(r"[A-Za-z0-9_./\\-]+\Z")


@dataclass(frozen=True)
class EnrichmentOptions:
    """Per-term bounds; existing forms are preserved even when above the caps."""

    max_added_forms: int = 16
    max_term_chars: int = 100

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")


def _choices(text: str) -> tuple[list[tuple[str, ...]], bool]:
    choices: list[tuple[str, ...]] = []
    matched = False
    for chunk in _CHUNKS.findall(text):
        if chunk in (".", "/", "\\"):
            choices.append(("dot",))  # Match the collector's literal separator policy.
            continue
        parts = _PARTS.findall(chunk)
        index = 0
        while index < len(parts):
            for size in range(min(3, len(parts) - index), 0, -1):
                key = "".join(parts[index : index + size]).lower()
                if key in _READINGS:
                    choices.append(_READINGS[key])
                    matched = True
                    index += size
                    break
            else:
                part = parts[index]
                choices.append(
                    (" ".join(part.lower()) if part.isupper() and len(part) > 1 else part.lower(),)
                )
                index += 1
    return choices, matched


def enrich_context(
    ctx: ContextBundle, *, options: EnrichmentOptions | None = None
) -> ContextBundle:
    """Return an independent bundle with append-only, deterministic spoken forms.

    Exact written terms, order, relevance, provenance, snippets and summary remain
    intact. Existing first forms stay first so cached ``ipa`` keeps its meaning.
    When there are no forms but cached IPA exists, retain the written form first.
    No lexicon entries are injected for packages absent from the supplied context.
    """
    options = options or EnrichmentOptions()
    terms = []
    for term in ctx.terms:
        forms = list(term.spoken_forms)
        if (
            options.max_added_forms
            and 0 < len(term.text) <= options.max_term_chars
            and _SAFE_TEXT.fullmatch(term.text)
        ):
            choices, matched = _choices(term.text)
            if matched:
                if not forms and term.ipa:
                    forms.append(term.text)
                seen = {form.casefold() for form in forms}
                # A fixed prefix (independent of existing forms) makes repeated
                # enrichment idempotent even when the product exceeds the cap.
                candidates = islice(product(*choices), options.max_added_forms)
                for candidate in candidates:
                    form = " ".join(candidate)
                    if form.casefold() not in seen:
                        forms.append(form)
                        seen.add(form.casefold())
        terms.append(replace(term, spoken_forms=forms))
    return replace(ctx, terms=terms, snippets=list(ctx.snippets))
