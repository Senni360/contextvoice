"""Strict JSONL manifest and context parsing, with dataset-contained paths."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

from .metrics import contains_term


class ManifestError(ValueError):
    """Invalid dataset metadata, including unsafe paths."""


def _pairs(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ManifestError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _constant(value: str) -> None:
    raise ManifestError(f"nonfinite JSON number: {value}")


def strict_json(text: str) -> Any:
    try:
        return json.loads(text, object_pairs_hook=_pairs, parse_constant=_constant)
    except (ValueError, TypeError) as exc:
        raise ManifestError(str(exc)) from exc


def safe_relative_path(root: str | Path, relative: str) -> Path:
    """Reject absolute/drive/traversal/ADS paths, including Windows spellings.

    Resolve existing symlinks/junctions before checking containment. Missing files
    are permitted here and become explicit per-utterance runner failures.
    """
    if not isinstance(relative, str) or not relative or relative != relative.strip():
        raise ManifestError("relative path must be a nonempty trimmed string")
    win = PureWindowsPath(relative)
    parts = relative.replace("\\", "/").split("/")
    if win.drive or win.root or relative.startswith("/"):
        raise ManifestError(f"absolute or drive-qualified path forbidden: {relative!r}")
    if any(p in ("", ".", "..") or p.endswith((" ", ".")) for p in parts):
        raise ManifestError(f"empty, dot, traversal or ambiguous path component: {relative!r}")
    if any(any(ord(c) < 32 or c in ':<>"|?*' for c in p) for p in parts):
        raise ManifestError(f"invalid Windows path character: {relative!r}")
    reserved = {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
    if any(p.split(".")[0].upper() in reserved for p in parts):
        raise ManifestError(f"reserved Windows device name: {relative!r}")
    root = Path(root).resolve()
    try:
        resolved = root.joinpath(*parts).resolve()
        resolved.relative_to(root)
    except (ValueError, OSError, RuntimeError) as exc:
        raise ManifestError(f"path escapes dataset or cannot resolve: {relative!r}") from exc
    return resolved


def _string(value: Any, name: str, *, empty: bool = False) -> str:
    if not isinstance(value, str) or (not empty and not value.strip()):
        raise ManifestError(f"{name} must be {'a' if empty else 'a nonempty'} string")
    return value


def _strings(value: Any, name: str, *, terms: bool = False) -> list[str]:
    if not isinstance(value, list):
        raise ManifestError(f"{name} must be a list of strings")
    for item in value:
        _string(item, name, empty=not terms)
        if terms and item != item.strip():
            raise ManifestError(f"{name} cannot have outer whitespace")
    if terms and len(set(value)) != len(value):
        raise ManifestError(f"duplicate {name}")
    return value


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ManifestError(f"{name} must be a finite nonnegative number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ManifestError(f"{name} is out of range") from exc
    if not math.isfinite(number) or number < 0:
        raise ManifestError(f"{name} must be a finite nonnegative number")
    return number


@dataclass(frozen=True)
class Utterance:
    id: str
    audio: str
    text: str
    context_id: str | None
    target_terms: tuple[str, ...]
    root: Path
    spoken: str | None = None
    source: str | None = None
    speaker: str | None = None
    split: str | None = None
    duration_s: float | None = None

    @property
    def audio_path(self) -> Path:
        return safe_relative_path(self.root, self.audio)

    @property
    def context_path(self) -> Path | None:
        if self.context_id is None:
            return None
        return safe_relative_path(self.root, f"contexts/{self.context_id}.json")


@dataclass(frozen=True)
class Dataset:
    manifest_path: Path
    sha256: str
    utterances: tuple[Utterance, ...]

    def __iter__(self):
        return iter(self.utterances)

    def __len__(self):
        return len(self.utterances)


def load_manifest(
    path: str | Path, *, split: str | None = None, limit: int | None = None
) -> Dataset:
    """Validate every row before filtering. Relative assets use manifest.parent."""
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError("limit must be a positive integer")
    path = Path(path).resolve()
    raw = path.read_bytes()
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeError as exc:
        raise ManifestError("manifest must be UTF-8") from exc
    allowed = {
        "id",
        "audio",
        "text",
        "context_id",
        "target_terms",
        "spoken",
        "source",
        "speaker",
        "split",
        "duration_s",
    }
    required = {"id", "audio", "text", "target_terms"}
    rows, ids = [], set()
    # JSONL uses LF, not arbitrary Unicode paragraph/line separators inside text.
    lines = content.split("\n")
    if lines[-1] == "":
        lines.pop()
    for line_no, line in enumerate(lines, 1):
        try:
            row = strict_json(line)
            if not isinstance(row, dict):
                raise ManifestError("each JSONL row must be an object")
            if unknown := row.keys() - allowed:
                raise ManifestError(f"unknown fields: {sorted(unknown)}")
            if missing := required - row.keys():
                raise ManifestError(f"missing fields: {sorted(missing)}")
            uid = _string(row["id"], "id")
            if uid in ids:
                raise ManifestError(f"duplicate utterance id: {uid}")
            ids.add(uid)
            audio = _string(row["audio"], "audio")
            safe_relative_path(path.parent, audio)
            text = _string(row["text"], "text", empty=True)
            terms = _strings(row["target_terms"], "target_terms", terms=True)
            for term in terms:
                if not contains_term(text, term):
                    raise ManifestError(
                        f"target {term!r} absent from reference at token boundaries"
                    )
            context_id = row.get("context_id")
            if context_id is not None:
                _string(context_id, "context_id")
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", context_id):
                    raise ManifestError("context_id must be a safe filename stem")
                safe_relative_path(path.parent, f"contexts/{context_id}.json")
            optional = {
                key: _string(row[key], key, empty=True)
                for key in ("spoken", "source", "speaker", "split")
                if key in row
            }
            if "duration_s" in row:
                optional["duration_s"] = _number(row["duration_s"], "duration_s")
            rows.append(
                Utterance(uid, audio, text, context_id, tuple(terms), path.parent, **optional)
            )
        except (ValueError, TypeError) as exc:
            raise ManifestError(f"{path.name}:{line_no}: {exc}") from exc
    if not rows:
        raise ManifestError("manifest must contain at least one utterance")
    selected = [row for row in rows if split is None or row.split == split]
    if limit is not None:
        selected = selected[:limit]
    if not selected:
        raise ManifestError("no utterances match selection")
    return Dataset(path, hashlib.sha256(raw).hexdigest(), tuple(selected))


def load_context(path: str | Path):
    """Deserialize the shared ContextBundle, rejecting malformed metadata."""
    from contextvoice.types import ContextBundle, Term

    data = strict_json(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or data.keys() - {"terms", "snippets", "summary"}:
        raise ManifestError("context must be an object with only terms/snippets/summary")
    terms = data.get("terms", [])
    if not isinstance(terms, list):
        raise ManifestError("context terms must be a list")
    parsed = []
    kinds = {"identifier", "file", "proper_noun", "jargon", "phrase", "other"}
    for entry in terms:
        allowed = {"text", "spoken_forms", "weight", "kind", "source", "ipa"}
        if not isinstance(entry, dict) or "text" not in entry or entry.keys() - allowed:
            raise ManifestError("term must have text and only shared Term fields")
        text = _string(entry["text"], "term.text")
        if text != text.strip():
            raise ManifestError("term.text cannot have outer whitespace")
        spoken = _strings(entry.get("spoken_forms", []), "term.spoken_forms")
        weight = _number(entry.get("weight", 1.0), "term.weight")
        kind = _string(entry.get("kind", "other"), "term.kind")
        if kind not in kinds:
            raise ManifestError(f"unknown term.kind: {kind}")
        source = _string(entry.get("source", ""), "term.source", empty=True)
        ipa = entry.get("ipa")
        if ipa is not None:
            _string(ipa, "term.ipa", empty=True)
        parsed.append(Term(text, spoken, weight, kind, source, ipa))
    return ContextBundle(
        parsed,
        _strings(data.get("snippets", []), "snippets"),
        _string(data.get("summary", ""), "summary", empty=True),
    )
