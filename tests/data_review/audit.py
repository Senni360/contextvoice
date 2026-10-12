"""Read-only artifact audit. CLI output is restricted to the review run directory."""

from __future__ import annotations

import hashlib
import io
import json
import re
import tarfile
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from contextvoice.eval.manifest import load_context, load_manifest, strict_json
from contextvoice.eval.metrics import contains_term

DATA = Path("D:/contextvoice-data/datasets")
OUTPUT = Path("D:/contextvoice-data/runs/review-eval-data2/inventory.json")
PUBLIC = (
    "librispeech-test-clean",
    "ami-technical-test",
    "contextasr-english",
    "hearincontext-english",
)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rows(path):
    return [strict_json(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def pcm_matches(source, destination):
    """Compare actual decoded source signal after the documented conversion."""
    import math

    signal, rate = sf.read(source, dtype="float32", always_2d=True)
    signal = signal.mean(axis=1)
    if rate != 16000:
        factor = math.gcd(rate, 16000)
        signal = resample_poly(signal, 16000 // factor, rate // factor)
    encoded = io.BytesIO()
    sf.write(encoded, signal, 16000, format="WAV", subtype="PCM_16")
    encoded.seek(0)
    expected, _ = sf.read(encoded, dtype="int16")
    actual, _ = sf.read(destination, dtype="int16")
    return np.array_equal(expected, actual)


def inspect_dataset(root):
    """Take a manifest snapshot and validate all contexts and referenced audio."""
    manifest = root / "manifest.jsonl"
    before = digest(manifest)
    result = {"manifest_sha256": before, "issues": []}
    result["observed_at"] = datetime.now(UTC).isoformat()
    if not manifest.stat().st_size:
        return {**result, "records": 0, "status": "empty/in-progress"}
    dataset = load_manifest(manifest)
    result["manifest_sha256"] = dataset.sha256
    contexts, audio = {}, {}
    targets, split_contexts, refs = Counter(), defaultdict(set), defaultdict(list)
    for row in dataset:
        if row.context_id not in contexts:
            contexts[row.context_id] = load_context(row.context_path)
        ctx = contexts[row.context_id]
        names = {t.text for t in ctx.terms}
        for term in row.target_terms:
            if term not in names:
                result["issues"].append([row.id, "target absent context", term])
        targets.update(row.target_terms)
        split_contexts[row.context_id].add(row.split)
        refs[row.text].append(row.id)
        if row.audio not in audio:
            info = sf.info(row.audio_path)
            signal, _ = sf.read(row.audio_path)
            if (
                (info.samplerate, info.channels, info.format, info.subtype)
                != (16000, 1, "WAV", "PCM_16")
                or not info.frames
                or not np.isfinite(signal).all()
                or not np.any(signal)
            ):
                result["issues"].append([row.id, "audio format/nonfinite/silence"])
            audio[row.audio] = {"seconds": info.duration, "sha256": digest(row.audio_path)}
        if row.text in "\n".join([ctx.summary, *ctx.snippets]):
            result["issues"].append([row.id, "full reference exposed in context"])
    result.update(
        records=len(dataset),
        unique_audio_paths=len(audio),
        unique_audio_hashes=len({v["sha256"] for v in audio.values()}),
        unique_seconds=sum(v["seconds"] for v in audio.values()),
        record_seconds=sum(audio[r.audio]["seconds"] for r in dataset),
        contexts=len(contexts),
        speakers=dict(Counter(r.speaker for r in dataset)),
        sources=dict(Counter(r.source for r in dataset)),
        splits=dict(Counter(r.split for r in dataset)),
        targets=sum(targets.values()),
        unique_targets=len(targets),
        contexts_crossing_splits={k: sorted(v) for k, v in split_contexts.items() if len(v) > 1},
        repeated_reference_groups=sum(len(v) > 1 for v in refs.values()),
        stable_manifest=dataset.sha256 == digest(manifest),
        strict_loader="passed (manifest + all contexts)",
    )
    provenance = strict_json((root / "provenance.json").read_text(encoding="utf-8"))
    if "manifest_sha256" in provenance:
        result["provenance_manifest_matches"] = dataset.sha256 == provenance["manifest_sha256"]
    if root.name in PUBLIC:
        from contextvoice.data.public import validate

        result["builder_validator"] = validate(root)
        records = rows(root / "records.jsonl")
        side = {r["id"]: r for r in records}
        result["sidecar_ids_match"] = len(side) == len(records) == len(dataset) and set(side) == {
            r.id for r in dataset
        }
        result["sidecar_duration_mismatches"] = sum(
            abs(side[r.id]["duration_seconds"] - audio[r.audio]["seconds"]) > 1 / 16000
            for r in dataset
        )
        result["provenance"] = {
            k: provenance.get(k) for k in ("license", "license_url", "revision", "synthetic_audio")
        }
    else:
        repos = {"repo-" + r["name"]: r for r in provenance["repos"]}
        result["repository_split_mismatches"] = [
            r.id for r in dataset if repos[r.context_id]["split"] != r.split
        ]
        result["repo_counts"] = dict(Counter(r.context_id for r in dataset))
        result["missing_term_source_files"] = [
            [cid, t.text, t.source]
            for cid, ctx in contexts.items()
            for t in ctx.terms
            if t.source.startswith("repo:")
            and not (Path(repos[cid]["path"]) / t.source.removeprefix("repo:")).is_file()
        ]
        conditions, voice_modes, mismatches = Counter(), defaultdict(set), []
        spoken_mismatches, target_omissions, unmapped_spoken = [], [], []
        for row in dataset:
            recipe = strict_json((root / "recipes" / (row.id + ".json")).read_text())
            conditions[recipe["mode"]] += 1
            voice_modes[row.speaker].add(recipe["mode"])
            if recipe["sha256"] != audio[row.audio]["sha256"]:
                mismatches.append(row.id)
            terms = {t.text: t for t in contexts[row.context_id].terms}
            present = sorted(
                (t for t in terms if contains_term(row.text, t)), key=lambda t: (-len(t), t)
            )
            if set(present) != set(row.target_terms):
                target_omissions.append(row.id)
            if any(not terms[t].spoken_forms for t in present):
                unmapped_spoken.append(row.id)
            elif present:
                pattern = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, present)) + r")(?!\w)")
                expected = pattern.sub(
                    lambda m, terms=terms: terms[m.group()].spoken_forms[0], row.text
                )
                if expected.replace("`", "").replace("_", " ").strip() != row.spoken:
                    spoken_mismatches.append(row.id)
        terms_by_split = defaultdict(set)
        for row in dataset:
            terms_by_split[row.split].update(row.target_terms)
        result.update(
            conditions=dict(conditions),
            voice_conditions={k: sorted(v) for k, v in voice_modes.items()},
            recipe_hash_mismatches=mismatches,
            written_spoken_mismatches=spoken_mismatches,
            spoken_map_unavailable=unmapped_spoken,
            present_context_targets_omitted=target_omissions,
            dev_test_target_overlap=sorted(terms_by_split["dev"] & terms_by_split["test"]),
            context_backend=strict_json((root / "build.json").read_text())["context_backend"],
        )
        fingerprint_path = root / "fingerprints.json"
        result["frozen_fingerprints_present"] = fingerprint_path.is_file()
        if fingerprint_path.is_file():
            fingerprints = strict_json(fingerprint_path.read_text())
            result["frozen_fingerprint_mismatches"] = [
                relative
                for relative, expected in fingerprints["files"].items()
                if digest(root / relative) != expected
            ]
    return result


def verify_sources():
    """Local source-to-output checks; no network, ASR, or synthesized fixtures."""
    sources = DATA / "_public_sources"
    report = {}
    root = DATA / PUBLIC[0]
    selected = {r["archive_member"]: r for r in rows(root / "records.jsonl")}
    manifest = {r.id: r for r in load_manifest(root / "manifest.jsonl")}
    transcripts, verified, issues = {}, 0, []
    with tarfile.open(sources / "librispeech-test-clean.tar.gz", "r:gz") as archive:
        for member in archive:
            if member.name.endswith(".trans.txt"):
                for line in archive.extractfile(member).read().decode().splitlines():
                    uid, text = line.split(" ", 1)
                    transcripts[uid] = text
            if member.name in selected:
                record = selected[member.name]
                row = manifest[record["id"]]
                if not pcm_matches(io.BytesIO(archive.extractfile(member).read()), row.audio_path):
                    issues.append([row.id, "PCM mismatch"])
                verified += 1
    issues.extend(
        [r.id, "reference mismatch"]
        for r in manifest.values()
        if r.text != transcripts[r.id.removeprefix("libri-")]
    )
    report[PUBLIC[0]] = {
        "source_pcm_verified": verified,
        "source_text_verified": len(manifest),
        "issues": issues,
    }

    import pyarrow.parquet as pq

    root = DATA / PUBLIC[1]
    manifest = {r.id.removeprefix("ami-"): r for r in load_manifest(root / "manifest.jsonl")}
    verified, issues, meetings = 0, [], Counter()
    for path in sorted(sources.glob("ami-ihm-test-[01].parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
            for source in batch.to_pylist():
                if source["audio_id"] not in manifest:
                    continue
                row = manifest[source["audio_id"]]
                meetings[source["meeting_id"]] += 1
                if source["text"] != row.text or source["speaker_id"] != row.speaker:
                    issues.append([row.id, "reference/speaker mismatch"])
                if not pcm_matches(io.BytesIO(source["audio"]["bytes"]), row.audio_path):
                    issues.append([row.id, "PCM mismatch"])
                verified += 1
    report[PUBLIC[1]] = {
        "source_pcm_verified": verified,
        "source_text_verified": verified,
        "issues": issues,
        "meetings": dict(meetings),
        "overlapping_remote_targets": sum(
            "REMOTE" in r.target_terms and "REMOTE CONTROL" in r.target_terms
            for r in manifest.values()
        ),
    }

    root = DATA / PUBLIC[2]
    source = {r["uniq_id"]: r for r in rows(sources / "contextasr-english.jsonl")}
    records, issues, domains = rows(root / "records.jsonl"), [], Counter()
    for row in load_manifest(root / "manifest.jsonl"):
        up = source[row.id.removeprefix("contextasr-")]
        ctx = load_context(row.context_path)
        if row.text != up["text"] or [t.text for t in ctx.terms] != list(
            dict.fromkeys(up["entity_list"])
        ):
            issues.append([row.id, "reference/entities mismatch"])
        domains[up["domain_label"]] += 1
    source_basenames = Counter(Path(r["audio"]).name for r in source.values())
    report[PUBLIC[2]] = {
        "source_text_verified": len(records),
        "source_pcm_verified": 0,
        "audio_verification_limit": "Remote TAR not cached; archive-member basename/ID checked only.",
        "archive_name_mismatches": sum(
            Path(r["archive_member"]).name != Path(r["upstream"]["audio"]).name for r in records
        ),
        "duplicate_metadata_basenames": sum(n > 1 for n in source_basenames.values()),
        "domains": dict(domains),
        "issues": issues,
        "source_id_prefixes": dict(
            Counter(r["upstream"]["uniq_id"].split("-")[0] for r in records)
        ),
    }

    root = DATA / PUBLIC[3]
    source = {r["example_id"]: r for r in rows(sources / "hearincontext-test.jsonl")}
    records = rows(root / "records.jsonl")
    manifest = {r.id: r for r in load_manifest(root / "manifest.jsonl")}
    verified, issues, groups = set(), [], defaultdict(list)
    conditions, labels_in_implicit, missing_branches, c3_without_targets = Counter(), [], [], []
    source_splits, relations = Counter(), Counter()
    missing_branch_casefold, incomplete_parents = [], set()
    for record in records:
        up, row = record["upstream"], manifest[record["id"]]
        ctx = load_context(row.context_path)
        if up != source[up["example_id"]] or row.text != up["reference_text"]:
            issues.append([row.id, "upstream/reference mismatch"])
        if ctx.snippets != ([up["context"]] if up["context"] else []):
            issues.append([row.id, "history mismatch"])
        conditions[up["condition"]] += 1
        source_splits[up.get("source_split", "not supplied")] += 1
        relations[up["context_relation"]] += 1
        groups[up["parent_id"]].append(up)
        if not contains_term(row.text, up["branch_word"]):
            missing_branches.append(row.id)
        if not contains_term(row.text.casefold(), up["branch_word"].casefold()):
            missing_branch_casefold.append(row.id)
        if up["condition"] == "C3" and not row.target_terms:
            c3_without_targets.append(
                {
                    "id": row.id,
                    "branch": up["branch_word"],
                    "reference": row.text,
                    "exact_branch_in_history": contains_term(up["context"], up["branch_word"]),
                    "casefold_branch_in_history": contains_term(
                        up["context"].casefold(), up["branch_word"].casefold()
                    ),
                }
            )
            incomplete_parents.add(up["parent_id"])
        if up["condition"] in {"C0", "C1", "U"}:
            if ctx.terms or row.target_terms:
                issues.append([row.id, "implicit terms/targets"])
            for candidate in up["all_group_candidates"]:
                if contains_term(up["context"].casefold(), candidate.casefold()):
                    labels_in_implicit.append([row.id, candidate])
        if up["audio"] not in verified:
            path = sources / "hearincontext-audio" / up["audio"]
            if digest(path) != up["audio_sha256"] or not pcm_matches(path, row.audio_path):
                issues.append([row.id, "source hash/PCM mismatch"])
            verified.add(up["audio"])
    report[PUBLIC[3]] = {
        "source_pcm_verified": len(verified),
        "source_text_verified": len(records),
        "issues": issues,
        "conditions": dict(conditions),
        "parent_groups": len(groups),
        "group_record_counts": dict(Counter(len(v) for v in groups.values())),
        "implicit_candidate_exposures_casefold": labels_in_implicit,
        "branch_absent_reference": missing_branches,
        "c3_without_generic_targets": c3_without_targets,
        "branch_absent_reference_casefold": missing_branch_casefold,
        "complete_exact_c3_parent_groups": len(set(groups) - incomplete_parents),
        "source_splits": dict(source_splits),
        "context_relations": dict(relations),
        "domains": dict(Counter(r["upstream"]["domain"] for r in records)),
    }
    return report


def main():
    inventory = {
        "observed_at": datetime.now(UTC).isoformat(),
        "reviewer_spend_usd": 0,
        "datasets": {},
        "sources": verify_sources(),
    }
    for name in (*PUBLIC, "synth-coding-pilot", "synth-coding"):
        inventory["datasets"][name] = inspect_dataset(DATA / name)
    source_names = {
        PUBLIC[0]: {"archive_sha256": "librispeech-test-clean.tar.gz"},
        PUBLIC[2]: {"metadata_sha256": "contextasr-english.jsonl"},
        PUBLIC[3]: {"metadata_sha256": "hearincontext-test.jsonl"},
    }
    inventory["declared_source_hash_mismatches"] = []
    for name in PUBLIC:
        provenance = strict_json((DATA / name / "provenance.json").read_text())
        mappings = {
            provenance[key]: filename for key, filename in source_names.get(name, {}).items()
        }
        mappings.update(
            {
                expected: filename
                for filename, expected in provenance.get("parquet_sha256", {}).items()
            }
        )
        for expected, filename in mappings.items():
            if digest(DATA / "_public_sources" / filename) != expected:
                inventory["declared_source_hash_mismatches"].append(filename)
    pilot = rows(DATA / "synth-coding-pilot/manifest.jsonl")
    full = rows(DATA / "synth-coding/manifest.jsonl")
    full_refs = {r["text"] for r in full}
    inventory["pilot_full_shared_reference_texts"] = sum(r["text"] in full_refs for r in pilot)
    inventory["retained_license_evidence_sha256"] = {
        name: digest(DATA / "_public_sources" / name)
        for name in ("contextasr-readme.md", "hearincontext-readme.md", "hearincontext-LICENSE")
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(inventory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(inventory, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
