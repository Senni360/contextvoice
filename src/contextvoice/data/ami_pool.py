"""Large cached AMI human-speech mining pool; no ASR, GPU, or paid calls."""

from __future__ import annotations

import bisect
import hashlib
import io
import math
import os
import re
import shutil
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


@atomic_build
def positive_subset(root: Path, source_pool: Path) -> dict[str, Any]:
    """Immutable positive-only increment; reuse exact frozen captions/context/audio."""
    import json

    source_rows = list(read_jsonl(source_pool / "manifest.jsonl"))
    source_records = {r["id"]: r for r in read_jsonl(source_pool / "records.jsonl")}
    rows = [r for r in source_rows if r["target_terms"]]
    rows.sort(key=lambda r: (not bool(source_records[r["id"]]["rare_target_terms"]), r["id"]))
    records = [source_records[r["id"]] for r in rows]
    for row in rows:
        for relative in (row["audio"], f"contexts/{row['context_id']}.json"):
            destination = root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source_pool / relative, destination)
            except OSError:
                shutil.copy2(source_pool / relative, destination)
    shutil.copy2(source_pool / "vocabulary.json", root / "vocabulary.json")
    write_json(
        root / "mining_order.json",
        [
            {
                "id": r["id"],
                "split": r["split"],
                "target_terms": r["target_terms"],
                "rare_target_terms": source_records[r["id"]]["rare_target_terms"],
                "priority": 0 if source_records[r["id"]]["rare_target_terms"] else 1,
            }
            for r in rows
        ],
    )
    provenance = json.loads((source_pool / "provenance.json").read_text())
    provenance.update(
        dataset="AMI positive-only v2 first increment",
        source_pool=str(source_pool),
        family_counts=dict(Counter(r["family"] for r in records)),
        clips_with_targets=len(rows),
        clips_with_rare_targets=sum(bool(r["rare_target_terms"]) for r in records),
        rare_target_occurrences=sum(len(r["rare_target_terms"]) for r in records),
        clips_with_exposed_audio=sum(bool(r.get("prior_exposed_audio_sources")) for r in records),
        clips_with_previous_context=sum(bool(r["previous_turns"]) for r in records),
        selection={"policy": "All positive rows only; rare targets first; no controls."},
        controls_manifest=str(source_pool / "manifest.jsonl"),
    )
    return finish(root, rows, records, provenance)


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


def positive_groups(turns, history):
    """Recover short positive turns and split long ones using literal manual words.

    Groups use consecutive same-speaker clips, gaps <=2s and a source span <=20s.
    There is one shortest feasible group per short anchor, not sliding duplicates.
    """
    buckets = defaultdict(list)
    for row in turns:
        buckets[(row["meeting_id"], row["speaker_id"])].append(row)
    output, seen = [], set()

    def admit(anchor, members, start=None, end=None):
        start = members[0]["begin_time"] if start is None else start
        end = members[-1]["end_time"] if end is None else end
        parts, words = [], []
        for member in members:
            left, right = max(start, member["begin_time"]), min(end, member["end_time"])
            if left >= right:
                continue
            parts.append(
                {
                    "audio_id": member["audio_id"],
                    "source_parquet": member["source_parquet"],
                    "source_begin": member["begin_time"],
                    "begin_time": left,
                    "end_time": right,
                }
            )
            words.extend(
                w
                for w in member["caption"]["words"]
                if left - 0.001 <= (w["start"] + w["end"]) / 2 <= right + 0.001
            )
        duration = sum(p["end_time"] - p["begin_time"] for p in parts)
        if not 4 <= duration <= 20 or end - start > 20.001:
            return
        identity = tuple((p["audio_id"], p["begin_time"], p["end_time"]) for p in parts)
        if identity in seen:
            return
        raw = " ".join(w["text"] for w in words)
        key = hashlib.sha256(repr(identity).encode()).hexdigest()[:16]
        row = {
            **anchor,
            "audio_id": "group-" + key,
            "begin_time": start,
            "end_time": end,
            "written_text": written_reference(raw),
            "text": raw,
            "caption": {
                "text": written_reference(raw),
                "manual_text": raw,
                "words": words,
                "xml_member": anchor["caption"]["xml_member"],
            },
            "components": parts,
            "anchor_audio_id": anchor["audio_id"],
            "group_kind": "short-turn-group" if len(parts) > 1 else "long-turn-segment",
        }
        _, targets, _, _ = clip_context(row, [], name_evidence=history.names_before(row))
        _, anchor_targets, _, _ = clip_context(
            anchor, [], name_evidence=history.names_before(anchor)
        )
        if not set(targets).intersection(anchor_targets):
            return  # The anchor must still be independently contextualised before group start.
        seen.add(identity)
        output.append(row)

    for rows in buckets.values():
        rows.sort(key=lambda r: (r["begin_time"], r["end_time"], r["audio_id"]))
        for index, row in enumerate(rows):
            _, targets, _, _ = clip_context(row, [], name_evidence=history.names_before(row))
            if not targets:
                continue
            duration = row["end_time"] - row["begin_time"]
            if duration > 20:
                left = row["begin_time"]
                while left < row["end_time"]:
                    right = min(left + 12, row["end_time"])
                    if row["end_time"] - right < 4:
                        right = row["end_time"]
                    admit(row, [row], left, right)
                    left = right
            elif duration < 4:
                # Prefer following turns, so prior name evidence stays outside the group.
                for direction in (1, -1):
                    members, position, total = [row], index, duration
                    while total < 4 and 0 <= position + direction < len(rows):
                        next_row = rows[position + direction]
                        previous = members[-1] if direction == 1 else members[0]
                        gap = (
                            next_row["begin_time"] - previous["end_time"]
                            if direction == 1
                            else previous["begin_time"] - next_row["end_time"]
                        )
                        if not -0.001 <= gap <= 2:
                            break
                        if direction == 1:
                            members.append(next_row)
                        else:
                            members.insert(0, next_row)
                        total += next_row["end_time"] - next_row["begin_time"]
                        position += direction
                    before = len(output)
                    admit(row, members)
                    if len(output) > before:
                        break
    return output


@atomic_build
def build_positive_groups(root: Path, source_pool: Path, parquets: list[Path], annotations: Path):
    """Positive-only v2 with original positives and recovered literal-caption groups."""
    import json

    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf

    from contextvoice.data.public import write_jsonl

    turns, alignment = scan_turns(parquets, annotations, FAMILY_SPLITS)
    history = History(turns)
    groups = positive_groups(turns, history)
    # Reuse exact frozen v2-first context and audio; only the supplemental groups are new.
    rows = list(read_jsonl(source_pool / "manifest.jsonl"))
    records = list(read_jsonl(source_pool / "records.jsonl"))
    if any(not row["target_terms"] for row in rows):
        raise ValueError("Base group pool must be positive-only")
    root.mkdir(parents=True, exist_ok=True)
    for row in rows:
        for relative in (row["audio"], f"contexts/{row['context_id']}.json"):
            destination = root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source_pool / relative, destination)
            except OSError:
                shutil.copy2(source_pool / relative, destination)
    needed = {p["audio_id"] for group in groups for p in group["components"]}
    blobs = {}
    for path in parquets:
        for batch in pq.ParquetFile(path).iter_batches(
            columns=["audio_id", "audio"], batch_size=16
        ):
            for row in batch.to_pylist():
                if row["audio_id"] in needed:
                    blobs[row["audio_id"]] = row["audio"]["bytes"]
    if set(blobs) != needed:
        raise ValueError("Missing cached source for a group")
    for group in groups:
        uid = "ami-pool-" + group["audio_id"]
        previous = history.previous(group)
        bundle, targets, rare, names = clip_context(
            group, previous, name_evidence=history.names_before(group)
        )
        write_json(root / f"contexts/{uid}.json", bundle)
        audio, components = [], []
        for part in group["components"]:
            blob = blobs[part["audio_id"]]
            samples, rate = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
            if rate != 16000:
                raise ValueError("Cached AMI group audio must be 16kHz")
            left = round((part["begin_time"] - part["source_begin"]) * rate)
            right = round((part["end_time"] - part["source_begin"]) * rate)
            audio.append(samples[left:right].mean(axis=1))
            components.append({**part, "source_audio_sha256": hashlib.sha256(blob).hexdigest()})
        joined = np.concatenate(audio)
        wav = io.BytesIO()
        sf.write(wav, joined, 16000, format="WAV", subtype="PCM_16")
        conversion = converted_record(wav.getvalue(), root / f"audio/{uid}.wav")
        if not 3.99 <= conversion["duration_seconds"] <= 20.01:
            raise ValueError("Group audio outside 4–20s")
        row = manifest_row(
            uid,
            group["written_text"],
            uid,
            targets,
            "ami-ihm-derived-stress-diagnostic-group",
            group["speaker_id"],
        )
        row["split"] = group["split"]
        rows.append(row)
        records.append(
            {
                "id": uid,
                "family": group["family"],
                "split": group["split"],
                "upstream": {
                    k: group[k]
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
                "license": "CC-BY-4.0",
                "license_url": LICENSE_URL,
                "caption_reference": group["caption"],
                "components": components,
                "anchor_audio_id": group["anchor_audio_id"],
                "group_kind": group["group_kind"],
                "previous_turns": [
                    {k: r[k] for k in ("audio_id", "speaker_id", "begin_time", "end_time")}
                    for r in previous
                ],
                "prior_name_evidence": names,
                "rare_target_terms": rare,
                "error_policy": "Lexical errors only; case-only is formatting; deduplicate source word spans.",
                "audio_policy": "Literal cached same-speaker clips, trimmed at source time and joined; intervening gaps removed; no generated speech.",
                **conversion,
            }
        )
    pairs = sorted(
        zip(rows, records), key=lambda pair: (not bool(pair[1]["rare_target_terms"]), pair[0]["id"])
    )
    rows, records = map(list, zip(*pairs))
    write_json(
        root / "mining_order.json",
        [
            {
                "id": r["id"],
                "split": r["split"],
                "target_terms": r["target_terms"],
                "rare_target_terms": rec["rare_target_terms"],
                "source_audio_ids": [p["audio_id"] for p in rec.get("components", [])]
                or [rec["upstream"]["audio_id"]],
                "priority": 0 if rec["rare_target_terms"] else 1,
            }
            for r, rec in zip(rows, records)
        ],
    )
    shutil.copy2(source_pool / "vocabulary.json", root / "vocabulary.json")
    write_jsonl(root / "new_groups.jsonl", [r for r in records if "components" in r])
    provenance = json.loads((source_pool / "provenance.json").read_text())
    provenance.update(
        dataset="AMI positive-only v2 with short-turn groups and long-turn segments",
        source_pool=str(source_pool),
        family_counts=dict(Counter(r["family"] for r in records)),
        manual_alignment=alignment,
        clips_with_targets=len(rows),
        clips_with_rare_targets=sum(bool(r["rare_target_terms"]) for r in records),
        rare_target_occurrences=sum(len(r["rare_target_terms"]) for r in records),
        clips_with_previous_context=sum(bool(r["previous_turns"]) for r in records),
        supplemental_groups=len(groups),
        group_types=dict(Counter(g["group_kind"] for g in groups)),
        unique_group_anchors=len({g["anchor_audio_id"] for g in groups}),
        source_overlap_policy="Groups can overlap originals or each other; count lexical source word spans once, not every group variant.",
        selection={
            "policy": "Positive-only; originals plus shortest feasible adjacent same-speaker groups and nonoverlapping <=16s long-turn cuts; no controls."
        },
    )
    return finish(root, rows, records, provenance)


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
