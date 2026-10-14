"""Compact Double Metaphone-style keys (pure Python, English-oriented)."""

from __future__ import annotations

_VOWELS = frozenset("AEIOU")
_SILENT_START = {
    "GN": "N",
    "KN": "N",
    "PN": "N",
    "WR": "R",
    "PS": "S",
}


def _transcode(text: str, *, alternate: bool) -> str:
    text = text.upper()
    if not text:
        return ""
    i, code = 0, []
    while i < len(text):
        ch = text[i]
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if ch in _VOWELS:
            if i == 0:
                code.append("A")
            i += 1
            continue
        if ch == "B":
            code.append("P")
            i += 2 if nxt == "B" else 1
            continue
        if ch == "C":
            if nxt == "H":
                code.append("X")
                i += 2
            elif nxt in "EIY":
                code.append("S")
                i += 2
            else:
                code.append("K")
                i += 2 if nxt in "CKQ" else 1
            continue
        if ch == "D":
            if nxt == "G" and (i + 2 < len(text) and text[i + 2] in "EIY"):
                code.append("J")
                i += 3
            else:
                code.append("T")
                i += 2 if nxt == "D" else 1
            continue
        if ch in "FJLMNR":
            code.append(ch)
            i += 2 if nxt == ch else 1
            continue
        if ch == "G":
            if nxt == "H" and (i + 2 >= len(text) or text[i + 2] not in _VOWELS):
                i += 2
            elif nxt in "EIY":
                code.append("J" if alternate else "K")
                i += 2
            elif nxt == "G":
                code.append("K")
                i += 2
            else:
                code.append("K")
                i += 1
            continue
        if ch == "H":
            if (i == 0 or text[i - 1] in _VOWELS) and nxt in _VOWELS:
                code.append("H")
            i += 1
            continue
        if ch == "K":
            if nxt == "N":
                code.append("N")
                i += 2
            else:
                code.append("K")
                i += 2 if nxt == "K" else 1
            continue
        if ch == "P":
            code.append("F" if nxt == "H" else "P")
            i += 2 if nxt in "PH" else 1
            continue
        if ch == "Q":
            code.append("K")
            i += 2 if nxt == "Q" else 1
            continue
        if ch == "S":
            if nxt == "H":
                code.append("X")
                i += 2
            elif text[i : i + 3] == "SIO" or text[i : i + 3] == "SIA":
                code.append("X")
                i += 3
            else:
                code.append("S")
                i += 2 if nxt in "SZ" else 1
            continue
        if ch == "T":
            if text[i : i + 4] == "TION":
                code.append("X")
                i += 4
            elif nxt == "H":
                code.append("0" if alternate else "T")
                i += 2
            elif nxt in "TD":
                code.append("T")
                i += 2
            else:
                code.append("T")
                i += 1
            continue
        if ch == "V":
            code.append("F")
            i += 1
            continue
        if ch == "W":
            if nxt in _VOWELS:
                code.append("W")
            i += 1
            continue
        if ch == "X":
            code.append("KS")
            i += 1
            continue
        if ch == "Z":
            code.append("S")
            i += 2 if nxt == "Z" else 1
            continue
        i += 1
    out = []
    prev = ""
    for part in code:
        if part and part != prev:
            out.append(part)
        prev = part
    return "".join(out)[:8]


def metaphone(word: str) -> tuple[str, str]:
    w = "".join(c for c in word.upper() if c.isalpha())
    if not w:
        return "", ""
    for prefix, repl in _SILENT_START.items():
        if w.startswith(prefix):
            w = repl + w[len(prefix) :]
            break
    primary = _transcode(w, alternate=False)
    alternate = _transcode(w, alternate=True)
    if primary == alternate:
        alternate = primary[:1] + primary[1:].replace("0", "T") if "0" in primary else primary
    return primary, alternate


def phrase_keys(text: str) -> tuple[str, str]:
    """Primary/alternate keys for a phrase; words joined, plus a glued variant."""
    words = [w for w in text.casefold().split() if w]
    if not words:
        return "", ""
    primaries, alternates = [], []
    for word in words:
        p, a = metaphone(word)
        primaries.append(p or word[:4])
        alternates.append(a or p or word[:4])
    glued = "".join(w.replace(" ", "") for w in words)
    gp, ga = metaphone(glued)
    primary = "|".join(primaries) + ";" + (gp or glued[:8])
    alternate = "|".join(alternates) + ";" + (ga or gp or glued[:8])
    return primary, alternate
