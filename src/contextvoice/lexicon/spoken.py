"""Generate how developers say identifiers, paths, and package names."""

from __future__ import annotations

import re
from itertools import product

_PARTS = re.compile(r"[A-Z]+(?=[A-Z][a-z]|[0-9]|$)|[A-Z]?[a-z]+|[0-9]+")
_CHUNK = re.compile(r"[A-Za-z0-9@]+|[./\\_-]+")
_DIGIT_WORD = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}
_SYMBOL_WORDS = {
    "@": ("at",),
    "#": ("hash", "pound"),
    "$": ("dollar",),
    "&": ("and", "ampersand"),
    "+": ("plus",),
    "*": ("star", "asterisk"),
}
_EXT_SPOKEN = {
    "ts": ("tee ess", "typescript"),
    "tsx": ("tee ess ex",),
    "js": ("jay ess", "javascript"),
    "jsx": ("jay ess ex",),
    "py": ("pie", "python"),
    "json": ("jay son", "jason"),
    "yaml": ("yam ul",),
    "yml": ("yum ul",),
    "md": ("em dee", "markdown"),
    "toml": ("tom ul",),
}
# Lower-case keys match whole chunks or concatenated acronym runs.
_CURATED: dict[str, tuple[str, ...]] = {
    "json": ("jason", "jay son", "j s o n"),
    "sql": ("sequel", "s q l"),
    "npm": ("n p m", "en pee em"),
    "pnpm": ("p n p m", "pee en pee em"),
    "nginx": ("engine x", "en jinx"),
    "kubectl": ("kube control", "kube c t l"),
    "sudo": ("sue do", "s u d o"),
    "regex": ("regecks", "rej ex"),
    "gif": ("jif", "giff"),
    "postgres": ("post gres", "postgress"),
    "postgresql": ("post gres q l", "postgress q l"),
    "uvicorn": ("you v corn", "uvi corn"),
    "pytorch": ("pie torch", "py torch"),
    "fastapi": ("fast a p i", "fast api"),
    "nextjs": ("next jay ess", "next js"),
    "next": ("next",),
    "tailwind": ("tail wind",),
    "claude": ("clod", "cloud"),
    "gemma": ("jema", "gamma"),
    "kubernetes": ("kubernetes", "koo ber netties"),
    "k8s": ("kubernetes", "k eights", "k eight s"),
    "t3": ("t three", "tree three", "tee three"),
    "usestate": ("use state", "you state"),
    "typescript": ("type script",),
    "javascript": ("java script",),
    "jsx": ("j s x",),
    "tsx": ("t s x",),
    "api": ("a p i", "api"),
    "http": ("h t t p",),
    "https": ("h t t p s",),
    "cli": ("c l i",),
    "vite": ("veet",),
    "pytest": ("py test", "pie test"),
    "pydantic": ("py dantic", "pie dantic"),
    "numpy": ("num py", "num pie"),
    "httpx": ("h t t p x",),
}


def _split_identifier(text: str) -> list[str]:
    if not text:
        return []
    if text.isupper() and len(text) > 1:
        return list(text)
    if "_" in text or "-" in text:
        parts = re.split(r"[_-]+", text)
        out: list[str] = []
        for part in parts:
            out.extend(_PARTS.findall(part) or [part])
        return out
    return _PARTS.findall(text) or [text]


def _digit_token(token: str) -> tuple[str, ...]:
    if token.isdigit():
        if len(token) == 1:
            return (_DIGIT_WORD[token], token)
        return (" ".join(_DIGIT_WORD[d] for d in token), token)
    m = re.fullmatch(r"v(\d+(?:\.\d+)*)", token, re.IGNORECASE)
    if m:
        pieces = m.group(1).split(".")
        spoken = " ".join(_DIGIT_WORD[d] if d.isdigit() and len(d) == 1 else d for d in pieces)
        return (f"v {spoken}", f"version {spoken}", token)
    m = re.fullmatch(r"(\d+(?:\.\d+)*)", token)
    if m:
        pieces = m.group(1).split(".")
        if all(len(p) == 1 and p.isdigit() for p in pieces):
            return (" point ".join(_DIGIT_WORD[p] for p in pieces), token)
    return (token.lower(),)


def _chunk_readings(chunk: str) -> list[tuple[str, ...]]:
    key = chunk.casefold()
    if key in _CURATED:
        return [ _CURATED[key] ]
    if chunk.startswith("@"):
        inner = chunk[1:]
        if "/" in inner:
            scope, name = inner.split("/", 1)
            return [
                ("at " + scope + " slash " + name, "at scope " + name),
                ("at " + scope.replace("_", " ") + " slash " + name.replace("_", " "),),
            ]
        return [("at " + inner.replace("_", " "),)]
    parts = _split_identifier(chunk)
    if not parts:
        return [(chunk.lower(),)]
    choices: list[tuple[str, ...]] = []
    run: list[str] = []
    for part in parts:
        lk = part.casefold()
        if lk in _CURATED:
            if run:
                choices.append(tuple(run))
                run = []
            choices.append(_CURATED[lk])
        elif part.isupper() and 1 < len(part) <= 8:
            letters = " ".join(part.lower())
            spelled = " ".join(part)
            run.append(letters)
            choices.append((letters, spelled))
        elif part.isdigit() or re.fullmatch(r"v\d+(\.\d+)*", part, re.I):
            if run:
                choices.append(tuple(run))
                run = []
            choices.append(_digit_token(part))
        else:
            run.append(part.lower())
    if run:
        choices.append(tuple(run))
    return choices or [(chunk.lower(),)]


def _path_variants(chunks: list[str]) -> list[str]:
    """Path / dotted names with optional extension readings."""
    if not chunks:
        return []
    readings_per: list[list[str]] = []
    for chunk in chunks:
        if chunk in "./\\":
            readings_per.append(["dot", "slash", ""])
            continue
        if chunk in "_-":
            readings_per.append([""])
            continue
        opts = _chunk_readings(chunk)
        readings_per.append([o for t in opts for o in t])
    forms: list[str] = []
    for combo in product(*readings_per):
        text = " ".join(p for p in combo if p).strip()
        if text:
            forms.append(re.sub(r"\s+", " ", text))
    if len(chunks) >= 3 and chunks[-2] == ".":
        ext = chunks[-1].casefold()
        if ext in _EXT_SPOKEN:
            base = " ".join(
                p
                for chunk in chunks[:-2]
                if chunk not in "./\\_-"
                for p in (_chunk_readings(chunk)[0][0],)
            )
            for ext_form in _EXT_SPOKEN[ext]:
                forms.append(f"{base} dot {ext_form}".strip())
    return forms


def spoken_forms(term: str) -> list[str]:
    """Return distinct spoken variants for *term* (identifiers, paths, scopes)."""
    if not isinstance(term, str) or not term.strip():
        return []
    raw = term.strip()
    out: list[str] = []
    seen: set[str] = set()

    def add(form: str) -> None:
        form = re.sub(r"\s+", " ", form.strip())
        key = form.casefold()
        if form and key not in seen:
            seen.add(key)
            out.append(form)

    add(raw)
    add(raw.casefold())
    chunks = [m.group() for m in _CHUNK.finditer(raw)]
    if not chunks:
        return out
    for variant in _path_variants(chunks):
        add(variant)
    glued = "".join(c for c in raw if c.isalnum())
    if glued.casefold() in _CURATED:
        for form in _CURATED[glued.casefold()]:
            add(form)
    if raw.startswith("@"):
        add(raw.replace("/", " slash ").replace("@", "at ").replace("_", " "))
    for sym, names in _SYMBOL_WORDS.items():
        if sym in raw:
            for name in names:
                add(raw.replace(sym, f" {name} "))
    return out
