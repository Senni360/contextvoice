"""Large cached AMI human-speech mining pool; no ASR, GPU, or paid calls."""

from __future__ import annotations

import bisect
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from contextvoice.data.public import (
    atomic_build,
    contains_term,
    context,
    converted_record,
    file_hash,
    finish,
    manifest_row,
    read_jsonl,
    slug,
    unique_keys,
    write_json,
)
from contextvoice.data.tech_secondary import (
    AMI_REVISION,
    ANNOTATIONS_URL,
    TECH_TERMS,
    ManualWords,
)

# Frozen before acoustic mining. EN2002 discusses annotation/search software;
# the other families perform AMI's remote-control product-design task.
FAMILY_SPLITS = {"EN2002": "dev", "IS1009": "dev", "ES2004": "test", "TS3003": "test"}
RARE_TERMS = (
    "LCD",
    "PCB",
    "PCBs",
    "LED",
    "LEDs",
    "GUI",
    "API",
    "XML",
    "HTML",
    "XSL",
    "XSLT",
    "PDF",
    "PDFs",
    "TFIDF",
    "NXT",
    "NITE",
    "NOM",
    "AMI",
    "RSI",
    "IR",
    "HCI",
    "DVD",
    "DVDs",
    "VCR",
    "SMS",
    "Java",
    "JavaDoc",
    "Linux",
    "Windows",
    "thermoplastic",
    "thermoplastics",
    "elastomer",
    "elastomers",
    "piezoelectric",
    "capacitive",
    "capacitance",
    "impedance",
    "semiconductor",
    "semiconductors",
    "microcontroller",
    "microcontrollers",
    "microprocessor",
    "microprocessors",
    "microchip",
    "microchips",
    "infrared",
    "ergonomic",
    "ergonomics",
    "touchscreen",
    "touchscreens",
    "transducer",
    "transducers",
    "annotation",
    "annotations",
    "ontology",
    "ontologies",
    "metadata",
    "hyperlink",
    "hyperlinks",
    "stylesheet",
    "stylesheets",
    "serialization",
    "tokenization",
    "indexing",
    "query",
    "queries",
    "syntax",
    "corpus",
    "corpora",
    "parser",
    "parsers",
    "retrieval",
    "rechargeable",
    "titanium",
    "teletext",
    "acupressure",
    "kinetic",
)
FIXED_TERMS = tuple(dict.fromkeys((*RARE_TERMS, *TECH_TERMS, "TV", "TVs")))
# These spellings alone do not admit a target: a completed, verified previous
# turn must already have introduced the name. No current/future turn is consulted.
PRIOR_NAMES = (
    "Steve",
    "Jean",
    "Jonathan",
    "Michael",
    "Mike",
    "Pernilla",
    "Ray",
    "Rena",
    "Zoe",
    "Manning",
    "Schutz",
    "Sarah",
    "William",
    "Milan",
    "Rex",
    "Betsy",
    "Betty",
    "Eileen",
    "Francina",
    "Francine",
    "Jana",
    "John",
    "Reece",
    "Bart",
    "Frank",
    "Freek",
    "Richard",
    "Ponnen",
    "Sony",
    "Nokia",
    "Microsoft",
    "Mozilla",
    "Google",
    "Photoshop",
    "PowerPoint",
    "Excel",
    "Play-Doh",
    "SMARTboard",
    "Telewest",
    "Videoplus",
    "Carphone",
    "Buccleuch",
    "Edinburgh",
)
LICENSE_URL = "https://groups.inf.ed.ac.uk/ami/corpus/license.shtml"


def written_reference(text: str) -> str:
    """Canonicalise written acronyms without treating publisher capitals as errors."""
    text = re.sub(r"\b(?:[A-Z]_){2,}", lambda m: m[0].replace("_", ""), text)
    for term in sorted(FIXED_TERMS, key=len, reverse=True):
        text = re.sub(r"(?<!\w)" + re.escape(term) + r"(?!\w)", term, text, flags=re.IGNORECASE)
    return text


def manual_caption(manual: ManualWords, row: dict[str, Any]) -> dict[str, Any] | None:
    """Reuse secondary's lexical check, while retaining exact XML word references."""
    checked = manual.reference(row)
    if checked is None:
        return None
    key = row["meeting_id"], row["speaker_id"]
    start, end = row["begin_time"], row["end_time"]
    words = [
        {"start": s, "end": e, "text": t, "word_index": i}
        for i, (s, e, t) in enumerate(manual.cache[key])
        if start - 0.001 <= (s + e) / 2 <= end + 0.001
    ]
    raw = " ".join(w["text"] for w in words)
    return {
        "text": written_reference(raw),
        "manual_text": raw,
        "words": words,
        "xml_member": f"words/{key[0]}.{manual.agents[key]}.words.xml",
    }


def scan_turns(parquets: list[Path], annotations: Path, family_splits: dict[str, str]):
    """Read metadata only and assign whole families before duration/term selection."""
    import pyarrow.parquet as pq

    turns, speakers = [], {}
    alignment = Counter()
    manual = ManualWords(annotations)
    try:
        for path in parquets:
            source = pq.ParquetFile(path)
            columns = [n for n in source.schema_arrow.names if n != "audio"]
            for batch in source.iter_batches(columns=columns, batch_size=256):
                for row in batch.to_pylist():
                    family = row["meeting_id"][:6]
                    if family not in family_splits:
                        continue
                    split = family_splits[family]
                    if split not in {"dev", "test"}:
                        raise ValueError("Family roles must be dev or test")
                    prior = speakers.setdefault(row["speaker_id"], split)
                    if prior != split:
                        raise ValueError("Speaker appears in both splits")
                    start, end = row["begin_time"], row["end_time"]
                    if not all(math.isfinite(t) for t in (start, end)) or not 0 <= start < end:
                        raise ValueError("Invalid AMI timestamps")
                    caption = manual_caption(manual, row)
                    alignment["matched" if caption else "mismatched"] += 1
                    if caption is None:
                        continue  # Neither targets nor dialogue may use an unmatched caption.
                    row.update(
                        split=split,
                        family=family,
                        caption=caption,
                        written_text=caption["text"],
                        source_parquet=str(path),
                    )
                    turns.append(row)
    finally:
        manual.close()
    unique_keys((r["audio_id"] for r in turns), "source audio ID")
    return turns, dict(alignment)


class History:
    """All completed manually verified same-meeting history, indexed by end time."""

    def __init__(self, turns):
        self.meetings = defaultdict(list)
        for row in turns:
            self.meetings[row["meeting_id"]].append(row)
        self.ends = {}
        self.name_mentions = {}
        for meeting, rows in self.meetings.items():
            rows.sort(key=lambda r: (r["end_time"], r["begin_time"], r["audio_id"]))
            self.ends[meeting] = [r["end_time"] for r in rows]
            names = {}
            for row in rows:
                for name in PRIOR_NAMES:
                    if name not in names and contains_term(row["written_text"], name):
                        names[name] = row
            self.name_mentions[meeting] = names

    def previous(self, row):
        count = bisect.bisect_right(self.ends[row["meeting_id"]], row["begin_time"] - 0.05)
        return self.meetings[row["meeting_id"]][:count]

    def names_before(self, row):
        return {
            name: turn["audio_id"]
            for name, turn in self.name_mentions[row["meeting_id"]].items()
            if turn["end_time"] <= row["begin_time"] - 0.05
        }


def clip_context(row, previous, *, name_evidence=None):
    """Frozen task vocabulary plus names actually available in prior dialogue."""
    evidence = {} if name_evidence is None else dict(name_evidence)
    if name_evidence is None:
        for turn in previous:
            for name in PRIOR_NAMES:
                if name not in evidence and contains_term(turn["written_text"], name):
                    evidence[name] = turn["audio_id"]
    names = list(evidence)
    vocabulary = [*FIXED_TERMS, *names]
    targets = [term for term in vocabulary if contains_term(row["written_text"], term)]
    rare = [term for term in (*RARE_TERMS, *names) if term in targets]
    abstract = (
        "AMI real human meeting. The team discusses corpus annotation, search, and software tools."
        if row["family"] == "EN2002"
        else "AMI real human meeting. A product team designs a remote control, including "
        "its user interface, industrial design, electronics, and market requirements."
    )
    bundle = context(
        vocabulary,
        summary=abstract,
        snippets=[f"{r['speaker_id']}: {r['written_text']}" for r in previous],
        source="AMI:fixed-task-vocabulary-and-prior-manual-history",
        kind="jargon",
    )
    return bundle, targets, rare, evidence


def select_pool(turns, limit: int | None = None):
    """All 4–20s rows, or a deterministic family/speaker-spread subset."""
    if limit is not None and (isinstance(limit, bool) or limit < 1):
        raise ValueError("limit must be positive or None")
    buckets = defaultdict(list)
    for row in turns:
        if 4 <= row["end_time"] - row["begin_time"] <= 20:
            buckets[(row["split"], row["family"], row["speaker_id"])].append(row)
    for rows in buckets.values():
        rows.sort(key=lambda r: (r["meeting_id"], r["begin_time"], r["audio_id"]))
    selected = []
    while any(buckets.values()) and (limit is None or len(selected) < limit):
        for key in sorted(buckets):
            if buckets[key] and (limit is None or len(selected) < limit):
                selected.append(buckets[key].pop(0))
    return sorted(
        selected, key=lambda r: (r["split"], r["meeting_id"], r["begin_time"], r["audio_id"])
    )


@atomic_build
def build_ami_pool(
    root: Path,
    parquets: list[Path],
    annotations: Path,
    *,
    limit: int | None = None,
    family_splits: dict[str, str] | None = None,
    exposed_manifests: list[Path] = (),
) -> dict[str, Any]:
    """Publish immutable, architecture-compatible WAVs, captions, and contexts."""
    import pyarrow.parquet as pq

    roles = FAMILY_SPLITS if family_splits is None else family_splits
    turns, alignment = scan_turns(parquets, annotations, roles)
    selected = select_pool(turns, limit)
    history = History(turns)
    exposed = defaultdict(set)
    exposed_audio = defaultdict(set)
    for manifest in exposed_manifests:
        for row in read_jsonl(manifest):
            exposed[row["speaker"]].add(str(manifest))
            for prefix in ("ami-secondary-", "ami-pool-", "ami-"):
                if row["id"].startswith(prefix):
                    exposed_audio[row["id"][len(prefix) :]].add(str(manifest))
                    break
    hashes = {str(p): file_hash(p) for p in parquets}
    metadata = {r["audio_id"]: r for r in selected}
    outputs, records, priority = {}, {}, []
    root.mkdir(parents=True, exist_ok=True)
    for path in parquets:
        source = pq.ParquetFile(path)
        for batch in source.iter_batches(columns=["audio_id", "audio"], batch_size=16):
            for audio_row in batch.to_pylist():
                row = metadata.get(audio_row["audio_id"])
                if row is None:
                    continue
                uid = "ami-pool-" + slug(row["audio_id"])
                previous = history.previous(row)
                bundle, targets, rare, names = clip_context(
                    row, previous, name_evidence=history.names_before(row)
                )
                write_json(root / f"contexts/{uid}.json", bundle)
                blob = audio_row["audio"]
                if not blob.get("bytes"):
                    raise ValueError("AMI parquet must embed audio bytes")
                conversion = converted_record(blob["bytes"], root / f"audio/{uid}.wav")
                if not 3.95 <= conversion["duration_seconds"] <= 20.05:
                    raise ValueError("Decoded duration differs from eligible source window")
                output = manifest_row(
                    uid,
                    row["written_text"],
                    uid,
                    targets,
                    "ami-ihm-derived-stress-diagnostic",
                    row["speaker_id"],
                )
                output["split"] = row["split"]
                outputs[row["audio_id"]] = output
                records[row["audio_id"]] = {
                    "id": uid,
                    "family": row["family"],
                    "split": row["split"],
                    "upstream": {
                        k: row[k]
                        for k in (
                            "audio_id",
                            "meeting_id",
                            "speaker_id",
                            "begin_time",
                            "end_time",
                            "text",
                        )
                    },
                    "source_split": "test",
                    "source_parquet": str(path),
                    "source_parquet_sha256": hashes[str(path)],
                    "source_audio_path": blob["path"],
                    "license": "CC-BY-4.0",
                    "license_url": LICENSE_URL,
                    "caption_reference": row["caption"],
                    "previous_turns": [
                        {k: r[k] for k in ("audio_id", "speaker_id", "begin_time", "end_time")}
                        for r in previous
                    ],
                    "prior_name_evidence": names,
                    "rare_target_terms": rare,
                    "prior_exposed_speaker_sources": sorted(exposed[row["speaker_id"]]),
                    "prior_exposed_audio_sources": sorted(exposed_audio[slug(row["audio_id"])]),
                    "error_policy": "Lexical errors headline; case-only differences formatting.",
                    **conversion,
                }
                priority.append(
                    {
                        "id": uid,
                        "split": row["split"],
                        "rare_target_terms": rare,
                        "target_terms": targets,
                        "priority": 0 if rare else 1 if targets else 2,
                    }
                )
    if set(outputs) != set(metadata):
        raise ValueError("Missing source audio for selected rows")
    ordered = [outputs[r["audio_id"]] for r in selected]
    details = [records[r["audio_id"]] for r in selected]
    write_json(root / "mining_order.json", sorted(priority, key=lambda r: (r["priority"], r["id"])))
    write_json(
        root / "vocabulary.json",
        {
            "fixed_task_terms": FIXED_TERMS,
            "rare_task_terms": RARE_TERMS,
            "prior_name_candidates": PRIOR_NAMES,
            "name_policy": "Admit only after a completed verified previous turn.",
        },
    )
    return finish(
        root,
        ordered,
        details,
        {
            "dataset": "AMI real-human technical meeting mining pool",
            "url": "https://groups.inf.ed.ac.uk/ami/corpus/",
            "revision": AMI_REVISION,
            "mirror": "https://huggingface.co/datasets/edinburghcstr/ami",
            "license": "CC-BY-4.0",
            "license_url": LICENSE_URL,
            "attribution": "AMI project consortium; Jean Carletta et al., The AMI Meeting Corpus.",
            "annotations_url": ANNOTATIONS_URL,
            "annotations_sha256": file_hash(annotations),
            "parquet_sha256": hashes,
            "synthetic_audio": False,
            "family_splits": roles,
            "family_counts": dict(Counter(r["family"] for r in selected)),
            "evidence_role": "derived stress diagnostic; not an official or blind benchmark",
            "split_policy": "Whole meeting families and speakers disjoint before selection. "
            "All sources are upstream AMI test; families overlap earlier diagnostics.",
            "reference_policy": "Manual word midpoint; lexical match to parquet; manual casing "
            "and explicit acronym notation, no invented caption words.",
            "context_policy": "Fixed task abstract/vocabulary plus ALL completed manually verified "
            "same-meeting turns ending <= clip start - 0.05s; names require prior mention.",
            "selection": {
                "duration_seconds": [4, 20],
                "limit": limit,
                "order": "family/speaker round robin",
            },
            "fixed_vocabulary": FIXED_TERMS,
            "manual_alignment": alignment,
            "eligible_rows": len(select_pool(turns)),
            "scanned_verified_rows": len(turns),
            "clips_with_targets": sum(bool(r["target_terms"]) for r in ordered),
            "clips_with_rare_targets": sum(bool(r["rare_target_terms"]) for r in details),
            "rare_target_occurrences": sum(len(r["rare_target_terms"]) for r in details),
            "clips_with_previous_context": sum(bool(r["previous_turns"]) for r in details),
            "exposed_manifests": [str(p) for p in exposed_manifests],
            "clips_with_exposed_audio": sum(
                bool(r["prior_exposed_audio_sources"]) for r in details
            ),
            "asr_quality": "unmeasured; term-bearing clips are candidates, not confirmed hard errors",
            "error_policy": "Case-only differences are formatting; only lexical errors are headline.",
            "spend_usd": 0,
        },
    )
