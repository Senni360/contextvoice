"""Real MIT computing lecture speech with strictly preceding transcript context.

No ASR, GPU, or LLM calls. Publisher captions are the reference; their spelling
is retained. This is a derived, noncommercial research corpus, not an official
benchmark or a verified coding-dictation dataset.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import shutil
import subprocess
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from contextvoice.data.public import atomic_build, file_hash, write_json, write_jsonl
from contextvoice.eval.manifest import load_context, load_manifest
from contextvoice.eval.metrics import contains_term

LICENSE_URL = "https://creativecommons.org/licenses/by-nc-sa/4.0/"
TERMS_URL = "https://ocw.mit.edu/pages/privacy-and-terms-of-use/"


@dataclass(frozen=True)
class Lecture:
    id: str
    page: str
    media: str
    captions: str
    speaker: str
    split: str
    abstract: str


SOURCES = (
    Lecture(
        "mit-python-l1",
        "https://ocw.mit.edu/courses/6-0001-introduction-to-computer-science-and-programming-in-python-fall-2016/resources/lecture-1-what-is-computation/",
        "https://archive.org/download/MIT6.0001F16/MIT6_0001F16_Lecture_01_300k.mp4",
        "https://ocw.mit.edu/courses/6-0001-introduction-to-computer-science-and-programming-in-python-fall-2016/a746f6bc380f5e6d807ffff5f56cd877_nykOeWgQcHM.vtt",
        "Ana Bell",
        "dev",
        "Introduction to computation and computational thinking; programming languages, "
        "basic Python syntax and data structures. MIT 6.0001, Fall 2016, lecture 1.",
    ),
    Lecture(
        "mit-algorithms-l1",
        "https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-fall-2011/resources/lecture-1-algorithmic-thinking-peak-finding/",
        "https://archive.org/download/MIT6.006F11/MIT6_006F11_lec01_300k.mp4",
        "https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-fall-2011/f219ea40335d59aca990a5e0d99cdc6d_HtSuA80QTyo.vtt",
        "Srini Devadas",
        "test",
        "Overview of course content and motivating problems; 1-D and 2-D peak finding "
        "and designing efficient algorithms. MIT 6.006, Fall 2011, lecture 1.",
    ),
)

# Fixed research annotation vocabulary, not extracted from selected utterances.
# A term is offered to ASR only when already present in the abstract or history.
# Case variants in targets are literal publisher spellings, never substitutions.
TECH_TERMS = (
    "Python", "Java", "C++", "MATLAB", "IDLE", "NumPy", "float", "int", "bool",
    "integer", "integers", "Boolean", "string", "strings", "variable", "variables",
    "syntax", "data structures", "algorithm", "algorithms", "binary search",
    "binary search tree", "heap", "heaps", "hashing", "hash table", "sorting",
    "insertion sort", "merge sort", "heap sort", "dynamic programming", "recursion",
    "recursive", "dictionary", "dictionaries", "tuple", "tuples", "list", "lists",
    "array", "arrays", "peak finding", "asymptotic", "complexity", "logarithmic",
    "linear", "quadratic", "polynomial", "divide and conquer", "pseudocode",
    "compiler", "interpreter", "object", "objects", "function", "functions",
    "floating point", "operand", "operands", "operator", "operators",
)
TERM_PATTERN = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(t) for t in sorted(TECH_TERMS, key=len, reverse=True))
    + r")(?!\w)", re.IGNORECASE,
)


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    text: str


def _seconds(value: str) -> float:
    if not re.fullmatch(r"(?:\d+:)?\d{2}:\d{2}[.,]\d{3}", value):
        raise ValueError("Invalid caption timestamp")
    parts = value.replace(",", ".").split(":")
    if len(parts) not in (2, 3):
        raise ValueError("Invalid caption timestamp")
    parts = [float(p) for p in parts]
    if any(p < 0 for p in parts) or parts[-1] >= 60 or parts[-2] >= 60:
        raise ValueError("Invalid caption timestamp")
    return sum(part * 60**i for i, part in enumerate(reversed(parts)))


def parse_vtt(text: str) -> list[Cue]:
    """Parse non-overlapping publisher captions; retain speaker labels for filtering."""
    if not text.lstrip("\ufeff").startswith("WEBVTT"):
        raise ValueError("Expected WEBVTT captions")
    cues = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        lines = block.strip().splitlines()
        timing = next((i for i, line in enumerate(lines) if " --> " in line), None)
        if timing is None:
            continue
        left, right = lines[timing].split(" --> ", 1)
        start, end = _seconds(left), _seconds(right.split()[0])
        if end <= start or (cues and start < cues[-1].end - 0.001):
            raise ValueError("Caption timestamps overlap or are out of order")
        content = html.unescape(re.sub(r"<[^>]*>", "", " ".join(lines[timing + 1:])))
        content = re.sub(r"\s+", " ", content).strip()
        if content:
            cues.append(Cue(start, end, content))
    if not cues:
        raise ValueError("No usable captions")
    return cues


def terms_in(text: str) -> list[str]:
    """Literal reference casing; longest overlapping phrase wins."""
    return list(dict.fromkeys(match.group() for match in TERM_PATTERN.finditer(text)))


def preceding_context(lecture: Lecture, cues: list[Cue], start: float) -> tuple[dict, list[Cue]]:
    """Only complete cues ending BEFORE the clip, within the prior 180 seconds."""
    previous = [c for c in cues if start - 180 <= c.start and c.end <= start]
    history = " ".join(c.text for c in previous)
    terms = terms_in(lecture.abstract + " " + history)
    context = {
        "summary": lecture.abstract,
        "snippets": [history] if history else [],
        "terms": [
            {"text": t, "spoken_forms": [], "weight": 1.0, "kind": "jargon",
             "source": f"{lecture.page}#abstract-and-prior-transcript"}
            for t in terms
        ],
    }
    return context, previous


def sentence_clips(cues: list[Cue]) -> list[Cue]:
    """Non-overlapping 4–20s caption sentence groups after the opening two minutes.

    Skip stage directions and explicitly labelled speaker changes. Unlabelled
    audience speech may remain: lecturer identity is session-level attribution.
    Long sentences are dropped rather than given incomplete references.
    """
    clips, pending = [], []
    blocked = False
    for cue in cues:
        if not pending:
            blocked = False
        pending.append(cue)
        # All labels are excluded, even the lecturer's, to avoid guessing identity.
        blocked |= bool(re.search(r"\[[^]]*\]|\b[A-Z][A-Z .-]{2,}:", cue.text))
        if re.search(r"[.!?][\"']?$", cue.text):
            start, end = pending[0].start, pending[-1].end
            if end - start >= 4:
                if start >= 120 and end - start <= 20 and not blocked:
                    clips.append(Cue(start, end, " ".join(c.text for c in pending)))
                pending = []
    return clips


def select_clips(lecture: Lecture, cues: list[Cue], count: int) -> list[Cue]:
    """Stable source-wise sampling: 80% jargon positives, 20% negative controls."""
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 100:
        raise ValueError("clips per source must be between 1 and 100")
    groups = {True: [], False: []}
    for clip in sentence_clips(cues):
        groups[bool(terms_in(clip.text))].append(clip)
    key = lambda c: hashlib.sha256(f"{lecture.id}:{c.start:.3f}".encode()).hexdigest()
    for group in groups.values():
        group.sort(key=key)
    negative_count = count // 5
    picked = groups[False][:negative_count] + groups[True][:count - negative_count]
    if len(picked) != count:
        raise ValueError(f"Not enough positive/negative clips for {lecture.id}")
    return sorted(picked, key=lambda c: c.start)


def download_sources(directory: Path) -> None:
    """Download only the two declared lectures; bounded below 500 MB total media."""
    directory.mkdir(parents=True, exist_ok=True)
    for lecture in SOURCES:
        for suffix, url in ((".html", lecture.page), (".vtt", lecture.captions),
                            (".mp4", lecture.media)):
            destination = directory / (lecture.id + suffix)
            if destination.exists():
                continue
            part = destination.with_suffix(destination.suffix + ".part")
            with urllib.request.urlopen(url, timeout=60) as response, part.open("wb") as out:
                total = 0
                while chunk := response.read(1024 * 1024):
                    total += len(chunk)
                    if total > 250 * 1024**2:
                        raise ValueError("Source exceeds the 250 MB per-file download bound")
                    out.write(chunk)
            part.replace(destination)
    destination = directory / "mit-terms.html"
    if not destination.exists():
        with urllib.request.urlopen(TERMS_URL, timeout=60) as response:
            destination.write_bytes(response.read())


@atomic_build
def build_tech_human(root: Path, sources_dir: Path, *, clips_per_source: int = 10,
                     ffmpeg: str = "ffmpeg") -> dict:
    """Publish a standalone corpus. Existing outputs are never overwritten."""
    import soundfile as sf

    root.mkdir(parents=True, exist_ok=True)
    rows, records, sources = [], [], []
    for lecture in SOURCES:
        captions = sources_dir / (lecture.id + ".vtt")
        media = sources_dir / (lecture.id + ".mp4")
        cues = parse_vtt(captions.read_text(encoding="utf-8-sig"))
        selected = select_clips(lecture, cues, clips_per_source)
        decoded = root / (lecture.id + ".wav")
        subprocess.run(
            [ffmpeg, "-nostdin", "-v", "error", "-i", str(media), "-vn", "-ac", "1",
             "-ar", "16000", "-c:a", "pcm_s16le", str(decoded)],
            check=True, capture_output=True, timeout=180,
        )
        source_info = {
            "id": lecture.id, "page": lecture.page, "media_url": lecture.media,
            "captions_url": lecture.captions, "speaker": lecture.speaker,
            "split": lecture.split, "media_bytes": media.stat().st_size,
            "media_sha256": file_hash(media), "captions_sha256": file_hash(captions),
        }
        sources.append(source_info)
        with sf.SoundFile(decoded) as audio:
            for clip in selected:
                uid = f"{lecture.id}-{round(clip.start * 1000):07d}"
                ctx, previous = preceding_context(lecture, cues, clip.start)
                targets = terms_in(clip.text)
                relative = f"audio/{uid}.wav"
                output = root / relative
                output.parent.mkdir(exist_ok=True)
                audio.seek(round(clip.start * 16000))
                samples = audio.read(round((clip.end - clip.start) * 16000), dtype="int16")
                if len(samples) != round((clip.end - clip.start) * 16000):
                    raise ValueError("Caption clip extends beyond source audio")
                sf.write(output, samples, 16000, subtype="PCM_16")
                write_json(root / "contexts" / f"{uid}.json", ctx)
                rows.append({
                    "id": uid, "audio": relative, "text": clip.text, "spoken": "",
                    "context_id": uid, "target_terms": targets, "source": lecture.id,
                    "speaker": lecture.speaker, "split": lecture.split,
                })
                context_terms = {t["text"] for t in ctx["terms"]}
                records.append({
                    "id": uid, "source_id": lecture.id, "start_s": clip.start,
                    "end_s": clip.end, "duration_s": len(samples) / 16000,
                    "context_prior_start_s": previous[0].start if previous else None,
                    "context_prior_end_s": previous[-1].end if previous else None,
                    "covered_targets": [t for t in targets if t in context_terms],
                    "missing_targets": [t for t in targets if t not in context_terms],
                    "audio_sha256": file_hash(output),
                })
        decoded.unlink()
        # Small original captions stay with attribution for reference checking.
        (root / "sources").mkdir(exist_ok=True)
        shutil.copyfile(captions, root / "sources" / captions.name)
    write_jsonl(root / "manifest.jsonl", rows)
    write_jsonl(root / "records.jsonl", records)
    summary = {
        "dataset": "MIT OCW real human computing lecture subset",
        "license": "CC-BY-NC-SA-4.0", "license_url": LICENSE_URL,
        "terms_url": TERMS_URL, "sources": sources, "synthetic_audio": False,
        "attribution": "MIT OpenCourseWare; Ana Bell (6.0001, Fall 2016); "
                       "Srini Devadas (6.006, Fall 2011). No endorsement implied.",
        "changes": "Sentence grouping, excerpting, mono 16 kHz PCM16 conversion; "
                   "caption markup/whitespace normalization only; no spelling edits.",
        "context_policy": "Paraphrased publisher abstract and complete preceding caption "
                          "cues within 180s; no current/future utterance or target injection.",
        "target_policy": "Fixed TECH_TERMS vocabulary; exact caption spelling. Missing "
                         "context targets retained in denominator; longest overlap wins.",
        "selection": "SHA256(source ID:start ms) order, 80% technical positives and "
                     "20% negatives per source; 4-20s sentence groups after first 120s.",
        "split_policy": "Dev: Python/Ana Bell. Test: algorithms/Srini Devadas. Sources and "
                        "named lecturer disjoint; audience identities not diarized.",
        "reference_limitations": "Publisher captions, not independently listened/verified; "
                                 "timing is caption-level. Lecture speech is not dictation.",
        "training_limitations": "MIT terms require noncommercial use, attribution and "
                                "ShareAlike for derivative trained models. Research only.",
        "asr_quality": "not measured", "llm_spend_usd": 0,
        "manifest_sha256": file_hash(root / "manifest.jsonl"),
        **validate_tech_human(root),
    }
    write_json(root / "provenance.json", summary)
    (root / "ATTRIBUTION.md").write_text(
        f"# MIT OCW computing lecture excerpts\n\n{summary['attribution']}\n\n"
        f"License: CC BY-NC-SA 4.0 ({LICENSE_URL}). Research/noncommercial use only.\n\n"
        f"MIT terms: {TERMS_URL}\n\nChanges: {summary['changes']}\n\n"
        + "\n".join(f"- {s.page}\n  Media: {s.media}\n  Captions: {s.captions}" for s in SOURCES)
        + "\n", encoding="utf-8",
    )
    return summary


def validate_tech_human(root: Path) -> dict:
    """Validate evaluator compatibility, WAV headers, split independence, coverage."""
    import soundfile as sf

    dataset = load_manifest(root / "manifest.jsonl")
    splits, speakers, sources = Counter(), {}, {}
    targets = covered = seconds = negative = 0
    for row in dataset:
        ctx = load_context(row.context_path)
        info = sf.info(row.audio_path)
        if info.samplerate != 16000 or info.channels != 1 or info.subtype != "PCM_16":
            raise ValueError("Audio must be mono PCM16 16 kHz")
        if not 4 <= info.duration <= 20.001:
            raise ValueError("Unexpected clip duration")
        for groups, key in ((speakers, row.speaker), (sources, row.source)):
            if key in groups and groups[key] != row.split:
                raise ValueError("Speaker/source leaks across splits")
            groups[key] = row.split
        # Context terms MUST be evidenced in context, never supplied from targets.
        evidence = ctx.summary + " " + " ".join(ctx.snippets)
        if any(not contains_term(evidence, t.text) for t in ctx.terms):
            raise ValueError("Unevidenced context term")
        context_terms = {t.text for t in ctx.terms}
        targets += len(row.target_terms)
        covered += sum(t in context_terms for t in row.target_terms)
        negative += not row.target_terms
        seconds += info.duration
        splits[row.split] += 1
    return {"clips": len(dataset), "splits": dict(splits), "speakers": len(speakers),
            "audio_seconds": seconds, "target_entries": targets,
            "covered_target_entries": covered, "negative_clips": negative}


def write_ready(root: Path, marker: Path) -> None:
    """Publish a tiny discovery marker only after validating the complete corpus."""
    summary = validate_tech_human(root)
    marker.parent.mkdir(parents=True, exist_ok=True)
    part = marker.with_suffix(".json.part")
    part.write_text(json.dumps({
        "status": "ready", "manifest": str((root / "manifest.jsonl").resolve()),
        "manifest_path": str((root / "manifest.jsonl").resolve()),
        "manifest_sha256": file_hash(root / "manifest.jsonl"),
        "provenance": str((root / "provenance.json").resolve()),
        "real_human_audio": True, "license": "CC-BY-NC-SA-4.0", **summary,
    }, indent=2) + "\n", encoding="utf-8")
    part.replace(marker)
