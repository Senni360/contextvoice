"""Local intended-text and synthetic-voice manifests; no network or model calls.

An exact intended label is not evidence that an engine spoke it correctly. Only
``audio_reviewed`` provenance with an explicit review receipt is audio verified.
Errors deliberately omit text, identifiers and candidate values (private data).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from contextvoice.eval.manifest import Dataset, ManifestError, Utterance, safe_relative_path, strict_json
from contextvoice.eval.metrics import contains_term, normalize_words

SPLITS = {"train", "dev", "test"}
LANGUAGES = {"en", "nl", "mixed", "und"}
TEXT_FIELDS = {
    "id", "text", "spoken", "target_terms", "trap_terms", "terms", "split",
    "language", "source", "label_provenance", "source_id", "family_id",
}


class UservoiceError(ManifestError):
    """Invalid uservoice data; messages never include private values."""


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def intended_provenance(text: str, spoken: str, *, origin: str,
                        kind: str = "intended_template", **metadata: Any) -> dict:
    """Bind a requested written/spoken pair; never claim audio verification."""
    result = dict(metadata)
    result.update(kind=kind, origin=origin, audio_verified=False,
                  text_sha256=text_sha256(text), spoken_sha256=text_sha256(spoken))
    return result


@dataclass(frozen=True)
class UservoiceRow:
    id: str
    text: str
    spoken: str
    target_terms: tuple[str, ...]
    trap_terms: tuple[str, ...]
    terms: tuple[str, ...]
    split: str
    language: str
    source: str
    label_provenance: dict
    source_id: str
    family_id: str
    root: Path
    audio: str | None = None
    condition: str | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def audio_path(self) -> Path:
        if self.audio is None:
            raise UservoiceError("text-only row has no audio")
        try:
            return safe_relative_path(self.root, self.audio)
        except ManifestError:
            raise UservoiceError("unsafe audio path") from None

    @property
    def audio_verified(self) -> bool:
        return self.label_provenance["audio_verified"]

    def to_dict(self) -> dict:
        result = {name: getattr(self, name) for name in TEXT_FIELDS}
        for name in ("target_terms", "trap_terms", "terms"):
            result[name] = list(result[name])
        if self.audio is not None:
            result.update(audio=self.audio, condition=self.condition)
        return {**self.metadata, **result}


@dataclass(frozen=True)
class UservoiceDataset:
    manifest_path: Path
    sha256: str
    rows: tuple[UservoiceRow, ...]

    def __iter__(self):
        return iter(self.rows)

    def __len__(self):
        return len(self.rows)

    @property
    def utterances(self):
        return self.rows


def _string(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise UservoiceError(f"{field_name} must be a nonempty string without NUL")
    return value


def _terms(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise UservoiceError(f"{name} must be a list")
    for item in value:
        _string(item, name)
        if item != item.strip():
            raise UservoiceError(f"{name} has outer whitespace")
    if len(set(value)) != len(value):
        raise UservoiceError(f"duplicate {name}")
    return tuple(value)


def _provenance(value: Any, text: str, spoken: str, *, manifest: bool) -> dict:
    if not isinstance(value, dict):
        raise UservoiceError("label_provenance must be an object")
    required = {"kind", "origin", "audio_verified", "text_sha256", "spoken_sha256"}
    if not required <= value.keys():
        raise UservoiceError("label_provenance missing exact-label fields")
    if value["kind"] not in {"intended_template", "intended_source", "audio_reviewed"}:
        raise UservoiceError("unsupported label provenance kind")
    _string(value["origin"], "label_provenance.origin")
    if type(value["audio_verified"]) is not bool:
        raise UservoiceError("audio_verified must be boolean")
    if value["text_sha256"] != text_sha256(text) or value["spoken_sha256"] != text_sha256(spoken):
        raise UservoiceError("exact written/spoken label hashes do not match provenance")
    reviewed = value["kind"] == "audio_reviewed"
    if value["audio_verified"] != reviewed or (reviewed and not manifest):
        raise UservoiceError("intended text cannot claim audio verification")
    if reviewed:
        _string(value.get("review_id"), "label_provenance.review_id")
    return dict(value)


def _parse(row: Any, root: Path, *, manifest: bool) -> UservoiceRow:
    if not isinstance(row, dict) or not TEXT_FIELDS <= row.keys():
        raise UservoiceError("row must be an object with every required text field")
    strings = {name: _string(row[name], name) for name in
               ("id", "text", "spoken", "split", "language", "source", "source_id", "family_id")}
    if strings["split"] not in SPLITS or strings["language"] not in LANGUAGES:
        raise UservoiceError("invalid split or language")
    targets, traps, terms = (_terms(row[name], name) for name in
                              ("target_terms", "trap_terms", "terms"))
    if set(targets) & set(traps) or not set(targets + traps) <= set(terms):
        raise UservoiceError("targets/traps must be disjoint candidate subsets")
    if any(not contains_term(strings["text"], t) for t in targets):
        raise UservoiceError("target absent at exact token boundaries")
    if any(contains_term(strings["text"], t) for t in traps):
        raise UservoiceError("trap occurs in intended written text")
    provenance = _provenance(row["label_provenance"], strings["text"], strings["spoken"], manifest=manifest)
    audio, condition = None, None
    if manifest:
        audio = _string(row.get("audio"), "audio")
        condition = _string(row.get("condition"), "condition")
        try:
            safe_relative_path(root, audio)
        except ManifestError:
            raise UservoiceError("unsafe audio path") from None
    elif "audio" in row or "condition" in row:
        raise UservoiceError("text pool cannot contain audio or condition")
    extras = {k: v for k, v in row.items() if k not in TEXT_FIELDS | {"audio", "condition"}}
    if "duration_s" in extras:
        duration = extras["duration_s"]
        if (isinstance(duration, bool) or not isinstance(duration, (int, float))
                or not math.isfinite(duration) or duration <= 0):
            raise UservoiceError("duration_s must be positive and finite")
    for name in ("speaker", "context_id"):
        if name in extras:
            _string(extras[name], name)
    if "context_id" in extras:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", extras["context_id"]):
            raise UservoiceError("unsafe context_id")
    return UservoiceRow(**strings, target_terms=targets, trap_terms=traps, terms=terms,
                        label_provenance=provenance, root=root, audio=audio,
                        condition=condition, metadata=extras)


def validate_split_leakage(rows) -> None:
    """Guard all conditions using family, source-id, written AND spoken labels.

    Normalize case/Unicode/spacing and punctuation for leakage detection only;
    preserve exact original labels for scoring and provenance hashes.
    """
    seen: dict[tuple[str, str], str] = {}
    ids = set()
    for row in rows:
        if row.id in ids:
            raise UservoiceError("duplicate row id")
        ids.add(row.id)
        keys = [("family", row.family_id), ("source", row.source_id)]
        for text in (row.text, row.spoken):
            # Shared namespace catches one row's written label in another's spoken label.
            normalized = " ".join(normalize_words(unicodedata.normalize("NFKC", text)))
            keys.append(("label", normalized))
        for key in keys:
            if key in seen and seen[key] != row.split:
                raise UservoiceError(f"cross-split {key[0]} leakage")
            seen[key] = row.split


def _load(path: str | Path, *, manifest: bool, split: str | None) -> UservoiceDataset:
    if split is not None and split not in SPLITS:
        raise UservoiceError("invalid requested split")
    path = Path(path).resolve()
    raw = path.read_bytes()
    try:
        lines = raw.decode("utf-8-sig").split("\n")
    except UnicodeError:
        raise UservoiceError("input must be UTF-8") from None
    if lines[-1] == "":
        lines.pop()
    rows = []
    for line_no, line in enumerate(lines, 1):
        try:
            try:
                item = strict_json(line)
            except (ValueError, TypeError):
                raise UservoiceError("invalid JSON object or duplicate key") from None
            rows.append(_parse(item, path.parent, manifest=manifest))
        except UservoiceError as exc:
            raise UservoiceError(f"row {line_no}: {exc}") from None
    if not rows:
        raise UservoiceError("input must contain at least one row")
    validate_split_leakage(rows)  # Never hide leakage with a split filter.
    selected = tuple(row for row in rows if split is None or row.split == split)
    if not selected:
        raise UservoiceError("no rows match selection")
    return UservoiceDataset(path, hashlib.sha256(raw).hexdigest(), selected)


def load_text_pool(path: str | Path, *, split: str | None = None) -> UservoiceDataset:
    return _load(path, manifest=False, split=split)


def load_manifest(path: str | Path, *, split: str | None = None) -> UservoiceDataset:
    """Load uservoice_v1/manifest.jsonl; validate all rows before selection.

    File presence is checked by load_audio, allowing a manifest to describe a
    pending synthesis batch. Metadata is retained, including condition/provenance.
    """
    return _load(path, manifest=True, split=split)


def load_audio(row: UservoiceRow):
    """Return (mono float32 16 kHz samples, duration_s), using safe path resolution."""
    from contextvoice.eval.runner import load_audio as read_audio
    return read_audio(row.audio_path)


@dataclass(frozen=True)
class UservoiceEvalUtterance(Utterance):
    uservoice: UservoiceRow | None = None
    candidate_context_path: Path | None = None

    @property
    def context_path(self) -> Path | None:
        return self.candidate_context_path


def to_eval_dataset(dataset: UservoiceDataset, *, context_dir: str | Path) -> Dataset:
    """Adapt to eval.runner.evaluate, materializing authored candidate contexts.

    context_dir is an explicit caller-owned output directory. Audio stays in the
    original dataset; every candidate (including traps) participates in TermFA.
    This is synthetic supplied context, not evidence of live-context coverage.
    Original provenance/condition remains available on utterance.uservoice.
    """
    context_dir = Path(context_dir).resolve()
    parsed = []
    for row in dataset:
        row.audio_path  # Also revalidate paths in case a symlink was replaced.
        cid = "uv-" + text_sha256(json.dumps(row.terms, ensure_ascii=False))[:24]
        context_path = safe_relative_path(context_dir, f"{cid}.json")
        context = {"summary": "Authored synthetic candidate context", "snippets": [],
                   "terms": [{"text": t, "source": "uservoice:authored_candidates"} for t in row.terms]}
        payload = json.dumps(context, ensure_ascii=False, sort_keys=True) + "\n"
        context_dir.mkdir(parents=True, exist_ok=True)
        if context_path.exists() and context_path.read_text(encoding="utf-8") != payload:
            raise UservoiceError("existing eval context differs from candidate list")
        if not context_path.exists():
            context_path.write_text(payload, encoding="utf-8")
        parsed.append(UservoiceEvalUtterance(
            row.id, row.audio, row.text, cid, row.target_terms, row.root,
            spoken=row.spoken, source=row.source, speaker=row.metadata.get("speaker"),
            split=row.split, duration_s=row.metadata.get("duration_s"),
            uservoice=row, candidate_context_path=context_path))
    return Dataset(dataset.manifest_path, dataset.sha256, tuple(parsed))
