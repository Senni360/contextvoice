"""Orthographic restoration is weaker evidence than semantic identification."""

import re
from collections.abc import Callable

from contextvoice.types import Term, Transcript

# Called with the source and exact character offsets, never a reference label.
AliasEvidence = Callable[[Transcript, int, int, Term], bool]


def format_restoration(spoken: str, written: str) -> bool:
    """Require visible code structure and the same letters/digits in order.

    A title-case name (Rich) or one-word homophone (cloud/Claude) does not
    establish identifier intent. No dictionary or term kind can prove intent.
    Verbal separators may be removed only when present in the written form.
    """
    words = re.findall(r"[^\W_]+", spoken.casefold())
    spelled_acronym = (
        len(written) >= 2
        and written.isupper()
        and written.isalpha()
        and len(words) >= 2
        and all(len(word) == 1 for word in words)
    )
    structured = bool(
        re.search(r"[a-z][A-Z]|[A-Z]{2,}[a-z]", written)
        or any(char in written for char in "_./\\")
        or spelled_acronym
    )
    if not structured:
        return False
    separators = {".": "dot", "_": "underscore", "/": "slash", "\\": "backslash"}
    for symbol, name in separators.items():
        if symbol in written:
            words = [word for word in words if word != name]
    letters = "".join(char for char in written.casefold() if char.isalnum())
    return bool(letters) and "".join(words) == letters


def alias_authorized(
    transcript: Transcript,
    start: int,
    end: int,
    term: Term,
    mode: str,
    evidence: AliasEvidence | None,
) -> bool:
    if mode == "identifier_dictation":
        return True
    if evidence is None:
        return False
    accepted = evidence(transcript, start, end, term)
    if not isinstance(accepted, bool):
        raise TypeError("alias_evidence must return bool")
    return accepted
