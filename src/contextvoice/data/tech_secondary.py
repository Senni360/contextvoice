"""Small AMI real-speech diagnostic with strictly previous dialogue context.

No inference, downloads, or target-derived vocabulary. Reuses cached AMI IHM
test shards; the derived dev/test split is by whole meeting family and speaker,
not an official AMI benchmark split. References use verified manual word casing.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
import zipfile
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

AMI_REVISION = "46f28f2503e2ec48f8867a84eef356c70476beab"
ANNOTATIONS_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
# Frozen task vocabulary: chosen from the remote-control product-design task,
# independent of current targets. Avoid overlapping REMOTE/REMOTE CONTROL labels.
TECH_TERMS = (
    "remote control",
    "user interface",
    "interface",
    "LCD",
    "infrared",
    "prototype",
    "ergonomic",
    "ergonomics",
    "battery",
    "batteries",
    "circuit",
    "chip",
    "sensor",
    "speech recognition",
    "voice recognition",
    "touchscreen",
    "microchip",
    "microphone",
    "software",
    "hardware",
    "electronics",
    "functionality",
    "programming",
    "operating system",
)
FAMILY_SPLITS = {"IS1009": "dev", "TS3003": "test"}


def lexical_tokens(text: str) -> list[str]:
    """Compare lexical identity despite official T_V_ vs mirror T. V. notation."""
    return re.findall(r"[^\W_]+", text.casefold())


def written_case(text: str) -> str:
    """Keep manual casing; standardise fixed vocabulary/acronym notation only."""
    text = re.sub(r"\b(?:[A-Z]_){2,}", lambda m: m[0].replace("_", ""), text)
    for term in sorted(TECH_TERMS, key=len, reverse=True):
        text = re.sub(r"(?<!\w)" + re.escape(term) + r"(?!\w)", term, text, flags=re.IGNORECASE)
    return text


class ManualWords:
    """Read only selected XML members in-place; never extract the archive."""

    def __init__(self, path: Path):
        self.archive = zipfile.ZipFile(path)
        self.agents = {}
        self.cache = {}
        meetings = ET.fromstring(self.archive.read("corpusResources/meetings.xml"))
        for meeting in meetings:
            for speaker in meeting:
                self.agents[(meeting.attrib["observation"], speaker.attrib["global_name"])] = (
                    speaker.attrib["nxt_agent"]
                )

    def close(self):
        self.archive.close()

    def reference(self, row: dict[str, Any]) -> str | None:
        key = row["meeting_id"], row["speaker_id"]
        if key not in self.cache:
            agent = self.agents[key]
            member = f"words/{key[0]}.{agent}.words.xml"
            words = ET.fromstring(self.archive.read(member))
            self.cache[key] = [
                (float(w.attrib["starttime"]), float(w.attrib["endtime"]), w.text or "")
                for w in words
                if w.tag == "w" and "starttime" in w.attrib and "punc" not in w.attrib
            ]
        # Midpoint containment accommodates float32 parquet timestamp rounding.
        text = " ".join(
            text
            for start, end, text in self.cache[key]
            if row["begin_time"] - 0.001 <= (start + end) / 2 <= row["end_time"] + 0.001
        )
        if lexical_tokens(text) != lexical_tokens(row["text"]):
            return None  # Never invent/repair mismatched source words.
        return written_case(text)


def previous_dialogue(
    current: dict[str, Any],
    turns: list[dict[str, Any]],
    *,
    window: float = 60,
    max_turns: int = 6,
    max_chars: int = 1500,
) -> list[dict[str, Any]]:
    """Only completed same-meeting turns before the clip, with a 50ms guard."""
    boundary = current["begin_time"] - 0.05
    eligible = sorted(
        (
            r
            for r in turns
            if r["meeting_id"] == current["meeting_id"]
            and r["audio_id"] != current["audio_id"]
            and boundary - window <= r["end_time"] <= boundary
        ),
        key=lambda r: (r["end_time"], r["begin_time"], r["audio_id"]),
    )[-max_turns:]
    selected, size = [], 0
    for turn in reversed(eligible):
        rendered = f"{turn['speaker_id']}: {turn['written_text']}"
        if size + len(rendered) > max_chars:
            break
        selected.append(turn)
        size += len(rendered)
    return list(reversed(selected))


def select_clips(
    turns: list[dict[str, Any]],
    *,
    limit: int = 60,
    controls_per_split: int = 6,
) -> list[dict[str, Any]]:
    """Even dev/test quotas; spread deterministic selections across meetings/speakers."""
    if isinstance(limit, bool) or not 20 <= limit <= 100 or limit % 2:
        raise ValueError("limit must be an even integer from 20 to 100")
    if not 0 <= controls_per_split < limit // 2:
        raise ValueError("controls_per_split must be smaller than the split quota")
    selected = []
    for split in ("dev", "test"):
        for positive, quota in (
            (True, limit // 2 - controls_per_split),
            (False, controls_per_split),
        ):
            buckets = defaultdict(list)
            for row in turns:
                if (
                    row["split"] == split
                    and row["verified_manual"]
                    and 2 <= row["end_time"] - row["begin_time"] <= 12
                    and bool(row["targets"]) == positive
                ):
                    buckets[(row["meeting_id"], row["speaker_id"])].append(row)
            for bucket in buckets.values():
                bucket.sort(key=lambda r: (r["begin_time"], r["audio_id"]))
            picked = []
            while len(picked) < quota:
                progress = False
                for key in sorted(buckets):
                    if buckets[key] and len(picked) < quota:
                        picked.append(buckets[key].pop(0))
                        progress = True
                if not progress:
                    raise ValueError(f"Not enough eligible {split} clips (positive={positive})")
            selected.extend(picked)
    return sorted(
        selected, key=lambda r: (r["split"], r["meeting_id"], r["begin_time"], r["audio_id"])
    )


@atomic_build
def build_tech_secondary(
    root: Path,
    parquets: list[Path],
    annotations: Path,
    *,
    limit: int = 60,
    controls_per_split: int = 6,
    exclude_manifest: Path | None = None,
) -> dict[str, Any]:
    """Build a ready-to-evaluate dataset without changing cached source files."""
    import pyarrow.parquet as pq

    manual = ManualWords(annotations)
    turns, owners = [], {}
    excluded_speakers, excluded_ids = set(), set()
    if exclude_manifest:
        for row in read_jsonl(exclude_manifest):
            excluded_speakers.add(row["speaker"])
            excluded_ids.add(row["id"])
    try:
        for path in parquets:
            source = pq.ParquetFile(path)
            for batch in source.iter_batches(
                columns=[n for n in source.schema_arrow.names if n != "audio"], batch_size=256
            ):
                for row in batch.to_pylist():
                    family = row["meeting_id"][:6]
                    if family not in FAMILY_SPLITS:
                        continue
                    start, end = row["begin_time"], row["end_time"]
                    if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end:
                        raise ValueError("Invalid AMI timestamps")
                    row["split"] = FAMILY_SPLITS[family]
                    if row["speaker_id"] in excluded_speakers:
                        raise ValueError("Selected source family overlaps excluded speakers")
                    uid = "ami-secondary-" + slug(row["audio_id"])
                    if uid in excluded_ids or "ami-" + slug(row["audio_id"]) in excluded_ids:
                        raise ValueError("Selected source overlaps excluded audio")
                    prior_split = owners.setdefault(row["speaker_id"], row["split"])
                    if prior_split != row["split"]:
                        raise ValueError("Speaker appears in both splits")
                    reference = manual.reference(row)
                    row["verified_manual"] = reference is not None
                    row["written_text"] = reference if reference is not None else row["text"]
                    row["targets"] = [
                        t for t in TECH_TERMS if contains_term(row["written_text"], t)
                    ]
                    row["source_parquet"] = str(path)
                    turns.append(row)
    finally:
        manual.close()
    unique_keys((r["audio_id"] for r in turns), "source audio ID")
    selected = select_clips(turns, limit=limit, controls_per_split=controls_per_split)
    root.mkdir(parents=True, exist_ok=True)
    hashes = {str(p): file_hash(p) for p in parquets}
    selected_ids = {r["audio_id"] for r in selected}
    audio = {}
    for path in parquets:
        for batch in pq.ParquetFile(path).iter_batches(
            columns=["audio_id", "audio"], batch_size=16
        ):
            for row in batch.to_pylist():
                if row["audio_id"] in selected_ids:
                    audio[row["audio_id"]] = row["audio"]
    rows, records = [], []
    for row in selected:
        uid = "ami-secondary-" + slug(row["audio_id"])
        previous = previous_dialogue(row, turns)
        write_json(
            root / f"contexts/{uid}.json",
            context(
                TECH_TERMS,
                summary="A product design team is designing a remote control.",
                snippets=[f"{r['speaker_id']}: {r['written_text']}" for r in previous],
                source="AMI:fixed-task-vocabulary",
                kind="jargon",
            ),
        )
        blob = audio[row["audio_id"]]
        if not blob.get("bytes"):
            raise ValueError("AMI parquet must embed audio bytes")
        conversion = converted_record(blob["bytes"], root / f"audio/{uid}.wav")
        output = manifest_row(
            uid,
            row["written_text"],
            uid,
            row["targets"],
            "ami-ihm-secondary-diagnostic",
            row["speaker_id"],
        )
        output["split"] = row["split"]
        rows.append(output)
        records.append(
            {
                "id": uid,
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
                "source_audio_path": blob["path"],
                "source_parquet": row["source_parquet"],
                "source_parquet_sha256": hashes[row["source_parquet"]],
                "previous_turns": [
                    {k: r[k] for k in ("audio_id", "speaker_id", "begin_time", "end_time")}
                    for r in previous
                ],
                **conversion,
            }
        )
    return finish(
        root,
        rows,
        records,
        {
            "dataset": "AMI secondary real technical speech existing-source diagnostic",
            "url": "https://groups.inf.ed.ac.uk/ami/corpus/",
            "mirror": "https://huggingface.co/datasets/edinburghcstr/ami",
            "revision": AMI_REVISION,
            "license": "CC-BY-4.0",
            "license_url": "https://groups.inf.ed.ac.uk/ami/corpus/license.shtml",
            "attribution": "AMI project consortium; Jean Carletta et al., The AMI Meeting Corpus.",
            "annotations_url": ANNOTATIONS_URL,
            "annotations_sha256": file_hash(annotations),
            "parquet_sha256": hashes,
            "synthetic_audio": False,
            "evidence_role": "existing-source diagnostic; not a new corpus or blind benchmark",
            "family_splits": FAMILY_SPLITS,
            "split_policy": (
                "Derived dev IS1009 / test TS3003; whole families and speakers disjoint. "
                "Both originate in upstream AMI test. Dev use is diagnostic, not official scoring."
            ),
            "selection": {
                "limit": limit,
                "controls_per_split": controls_per_split,
                "duration_seconds": [2, 12],
                "order": "meeting/speaker round robin",
            },
            "fixed_vocabulary": TECH_TERMS,
            "reference_policy": (
                "Manual word midpoint in clip; lexical sequence must match mirror text. "
                "Manual casing retained; acronym underscores removed and fixed jargon casing normalised. "
                "No punctuation reconstruction or invented words. Original reference in records."
            ),
            "context_policy": (
                "Same-meeting completed previous turns only; end <= start-0.05s, 60s window, "
                "last six turns, 1500 chars. All fixed terms in every context, independent of targets."
            ),
            "excluded_manifest": str(exclude_manifest) if exclude_manifest else None,
            "excluded_manifest_sha256": file_hash(exclude_manifest) if exclude_manifest else None,
            "manual_alignment": dict(Counter(str(r["verified_manual"]) for r in turns)),
            "clips_with_previous_context": sum(bool(r["previous_turns"]) for r in records),
            "asr_quality": "unmeasured",
        },
    )
