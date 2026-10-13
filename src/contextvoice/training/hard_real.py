"""CPU-only hard-human consumption, support gates and frozen matched replay."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from contextvoice.data.hard_human import difficulty
from contextvoice.eval.metrics import score_text
from contextvoice.types import ContextBundle, Term, Transcript, WordHyp

from .data import Utterance, evaluate_text, make_examples
from .features import FEATURE_NAMES
from .fit import fit_model, operating_metrics, probability_metrics
from .model import DecisionModel
from contextvoice.fusion import fuse_no_phones


def digest(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def snapshot_inputs(paths: list[Path], output: Path) -> list[dict]:
    """Retain complete flushed JSONL lines from active caches; never follow appends."""
    output.mkdir(parents=True, exist_ok=False)
    inputs = []
    for i, path in enumerate(paths):
        data = path.read_bytes()
        # A miner writes newline-terminated rows. Ignore only an unfinished last row.
        complete = data[:data.rfind(b"\n") + 1] if data else b""
        dest = output / f"input-{i:02d}.jsonl"
        dest.write_bytes(complete)
        inputs.append({"original": str(path), "snapshot": str(dest),
                       "sha256": hashlib.sha256(complete).hexdigest(),
                       "bytes": len(complete), "unfinished_bytes_ignored": len(data)-len(complete)})
    return inputs


def load_hard_rows(inputs: list[dict], *, split: str) -> tuple[list[Utterance], dict]:
    """DEV filtering precedes all context/reference/feature access."""
    result, skipped, seen = [], Counter(), {}
    for item in inputs:
        data = Path(item["snapshot"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError("snapshot bytes changed")
        for line in data.decode("utf-8-sig").splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            if item.get("dev_source_roles") is not None:
                source = raw.get("source_group") or raw.get("source")
                if item.get("balanced_source_ids"):
                    meeting = raw.get("record", {}).get("upstream", {}).get("meeting_id")
                    if not meeting:
                        match = re.search(r"AMI_([A-Z]{2}\d{4}[a-z])", raw.get("id", ""))
                        meeting = match.group(1) if match else None
                    source = f"ami:{meeting}" if meeting else source.split(":")[0]
                    raw["source"] = source
                    raw["source_group"] = source
                # Source assignments from the NEW balanced publication override
                # historical raw-cache splits. Only newly assigned DEV may enter.
                if source not in item["dev_source_roles"]:
                    skipped["outside_balanced_dev_sources"] += 1
                    continue
                raw["split"] = "dev"
            if raw.get("split") != split:
                skipped["other_split"] += 1
                continue
            if item.get("controls_only") and (split != "dev" or raw.get("cohort") != "negative_control"):
                skipped["not_dev_negative_control"] += 1
                continue
            if item.get("dev_source_roles") is not None:
                expected_speakers = item["dev_source_roles"][source]
                if raw.get("speaker") not in expected_speakers:
                    skipped["outside_balanced_dev_speakers"] += 1
                    continue
            if raw.get("status") != "ok":
                skipped["failed_asr"] += 1
                continue
            if raw.get("reference_flag"):
                skipped["reference_flag"] += 1
                continue
            if raw.get("backend") != "whisper":
                raise ValueError("hard-real experiment requires cached raw Whisper")
            context = raw["context"]
            if digest(context) != raw["context_sha256"]:
                raise ValueError("frozen context hash mismatch")
            source = raw.get("source_group") or raw["source"]
            speaker = raw["speaker"]
            if not source or not speaker:
                raise ValueError("source and speaker required")
            uid = raw.get("record", {}).get("id") or raw["id"]
            identity = (source, uid)
            if identity in seen:
                if seen[identity] != (raw["context_sha256"], raw.get("audio_sha256"), speaker):
                    raise ValueError("duplicate source clip has different frozen inputs")
                skipped["duplicate_source_clip"] += 1
                continue
            seen[identity] = (raw["context_sha256"], raw.get("audio_sha256"), speaker)
            base = raw.get("transcript")
            if base:
                transcript = Transcript(base["text"], [WordHyp(**w) for w in base.get("words", [])],
                                        engine=base.get("engine", "whisper"))
            elif isinstance(raw.get("heard_text"), str):
                transcript = Transcript(raw["heard_text"], engine="whisper")
            else:
                raise ValueError("successful raw Whisper row needs transcript")
            reference = raw["reference"]
            if item.get("require_zero_wer") and score_text(reference, transcript.text).word_errors:
                skipped["raw_control_not_zero_wer"] += 1
                continue
            if raw.get("cohort") is not None:
                # The publisher screens compound formatting and minor inflections.
                # Preserve that version's admission labels rather than reclassifying
                # its frozen examples with an older mining implementation.
                cohort = {name: raw[name] for name in
                          ("cohort", "lexical_misses", "formatting_misses", "raw_correct")}
                if raw["cohort"] not in {"lexical", "formatting", "negative_control", "minor_inflection"}:
                    raise ValueError("unknown published cohort")
                if any(t not in raw["target_terms"] for t in cohort["lexical_misses"]):
                    raise ValueError("published lexical misses must be scoring targets")
            else:
                cohort = difficulty(reference, transcript.text, raw["target_terms"])
            row = {**raw, "id": uid, "publication_id": raw["id"],
                   "supplemental_raw_control": bool(item.get("controls_only")),
                   "text": reference, **cohort, "asr_failed": False}
            ctx = ContextBundle(terms=[Term(**t) for t in context["terms"]],
                                summary=context.get("summary", ""),
                                snippets=context.get("snippets", []))
            result.append(Utterance(f"{source}:{uid}", row, transcript, ctx, source, speaker))
    return result, {"loaded": len(result), "skipped": dict(skipped),
                    "sources": sorted({u.source_group for u in result}),
                    "speakers": sorted({u.speaker for u in result}),
                    "cohorts": dict(Counter(u.row["cohort"] for u in result)),
                    "supplemental_raw_dev_controls": sum(u.row["supplemental_raw_control"] for u in result),
                    "scope": "eligible successful raw-ASR stress rows; failures/flagged references excluded"}


def partition_connected(utterances: list[Utterance]) -> tuple[dict, dict]:
    """Keep linked sources/speakers together, without using targets or ASR features."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    for u in utterances:
        a, b = find(("source", u.source_group)), find(("speaker", u.speaker))
        parent[b] = a
    components = defaultdict(list)
    for u in utterances:
        components[find(("source", u.source_group))].append(u)
    groups = sorted(components.values(), key=lambda rows: sorted({u.source_group for u in rows}))
    roles = ("train", "calibration", "validation")
    partitions = {role: [] for role in roles}
    assignments = []
    for i, rows in enumerate(groups):
        role = roles[i % 3]
        partitions[role].extend(rows)
        assignments.append({"role": role, "sources": sorted({u.source_group for u in rows}),
                            "speakers": sorted({u.speaker for u in rows}), "utterances": len(rows)})
    return partitions, {"policy": "lexicographically sorted source/speaker connected components, round robin",
                        "independent_components": len(groups), "assignments": assignments}


def identities(rows: list[Utterance]) -> dict:
    return {"sources": sorted({u.source_group for u in rows}),
            "speakers": sorted({u.speaker for u in rows}),
            "clips": sorted({u.key for u in rows}),
            "audio_sha256": sorted({u.row["audio_sha256"] for u in rows if u.row.get("audio_sha256")})}


def require_heldout(rows: list[Utterance], dev_identities: dict, *, allowed_speaker_overlap=()) -> None:
    for field, values in identities(rows).items():
        overlap = set(values) & set(dev_identities[field])
        if field == "speakers":
            overlap -= set(allowed_speaker_overlap)
        if overlap:
            raise ValueError(f"DEV/TEST {field} overlap")


def support(rows: list[Utterance], examples: list[dict]) -> dict:
    lexical_ids = {f"{u.row.get('source', '')}:{u.row['id']}" for u in rows if u.row["cohort"] == "lexical"}
    lexical_examples = [e for e in examples if e["utterance_id"] in lexical_ids]
    return {**identities(rows), "source_group_count": len({u.source_group for u in rows}),
            "speaker_count": len({u.speaker for u in rows}), "utterances": len(rows),
            "lexical_clips": sum(u.row["cohort"] == "lexical" for u in rows),
            "candidate_examples": len(examples), "safe_examples": sum(e["label"] for e in examples),
            "unsafe_examples": sum(not e["label"] for e in examples),
            "lexical_candidate_examples": len(lexical_examples),
            "lexical_safe_examples": sum(e["label"] for e in lexical_examples),
            "genuine_lexical_recovery_examples": sum(e.get("lexical_recovery", False) for e in examples),
            "lexical_opportunity_spans": len({e["span_id"] for e in lexical_examples}),
            "opportunity_spans": len({e["span_id"] for e in examples}),
            "opportunity_clips": len({e["utterance_id"] for e in examples})}


def fit_hard(rows: list[Utterance], *, proposal_builder=fuse_no_phones) -> tuple[DecisionModel, dict]:
    partitions, partition_report = partition_connected(rows)
    owners = {}
    for role, group in partitions.items():
        for u in group:
            audio_hash = u.row.get("audio_sha256")
            if audio_hash and audio_hash in owners and owners[audio_hash] != role:
                raise ValueError("audio overlap across DEV partitions")
            if audio_hash:
                owners[audio_hash] = role
    examples = {role: make_examples(group, proposal_builder=proposal_builder) for role, group in partitions.items()}
    supports = {role: support(partitions[role], group) for role, group in examples.items()}
    reasons = []
    if partition_report["independent_components"] < 3:
        reasons.append("need >=3 independent source/speaker components")
    for role, minimum in (("train", 20), ("calibration", 10), ("validation", 10)):
        if len(examples[role]) < minimum:
            reasons.append(f"{role} needs >={minimum} proposed candidate examples")
    if supports["train"]["safe_examples"] < 3 or supports["train"]["unsafe_examples"] < 3:
        reasons.append("train needs >=3 safe and >=3 unsafe examples")
    if supports["calibration"]["safe_examples"] < 3 or supports["calibration"]["unsafe_examples"] < 3:
        reasons.append("calibration needs >=3 safe and >=3 unsafe examples")
    for role in ("train", "calibration"):
        if supports[role]["genuine_lexical_recovery_examples"] < 3:
            reasons.append(f"{role} needs >=3 genuine lexical recovery examples")
    if reasons:
        model = DecisionModel([0.] * len(FEATURE_NAMES), [1.] * len(FEATURE_NAMES),
                              [0.] * len(FEATURE_NAMES), 0.)
        report = {"fit_performed": False, "gate_reasons": reasons,
                  "probabilities": "unavailable: disabled untrained policy is not a probability estimate"}
        model.metadata = {"training": "not fitted: insufficient hard-real support",
                          "auto_substitution_enabled": False, "gate_reasons": reasons}
    else:
        model, report = fit_model(examples["train"], examples["calibration"], examples["validation"])
        report.update(fit_performed=True, gate_reasons=[])
    report.update(partition=partition_report, support=supports, threshold=model.threshold,
                  scope="hard-real DEV CPU safe-substitution experiment; no TEST fitting/tuning",
                  label_policy="reference-safe existing fusion proposals; formatting is not a lexical win")
    model.metadata.update(dev_identities=identities(rows), partition=partition_report,
                          experiment="hard-real CPU safe-substitution")
    return model, report


def replay(rows: list[Utterance], model: DecisionModel, *, proposal_builder=fuse_no_phones) -> dict:
    examples = make_examples(rows, proposal_builder=proposal_builder)
    def evaluate(group):
        return evaluate_text(group, model, proposal_builder=proposal_builder) if group else None
    lexical = [u for u in rows if u.row["cohort"] == "lexical"]
    metrics = {"all": evaluate(rows), "genuine_lexical_miss_clips": evaluate(lexical)}
    # Count recovery only for originally lexically missing terms, rather than case gains.
    lexical_targets = [Utterance(u.key, {**u.row, "target_terms": u.row["lexical_misses"]},
                                u.transcript, u.context, u.source_group, u.speaker) for u in lexical]
    metrics["originally_lexically_missing_targets"] = (
        evaluate(lexical_targets))
    domain_metrics = {}
    for domain in ("technical", "public_names"):
        group = [u for u in lexical if u.row.get("evaluation_domain") == domain]
        targets = [u for u in lexical_targets if u.row.get("evaluation_domain") == domain]
        domain_metrics[domain] = {"clips": len(group), "clip_metrics": evaluate(group),
                                  "originally_missing_target_metrics": evaluate(targets)}
    fitted = model.metadata.get("training", "").startswith("regularized logistic")
    return {"text_metrics": metrics, "support": support(rows, examples),
            "probabilities": probability_metrics(examples, model) if fitted and examples else None,
            "operating_point": operating_metrics(examples, model) if examples else None,
            "lexical_domains": domain_metrics,
            "term_fa_inventory": "identical full frozen context terms for every policy",
            "limitations": "ASR-error-conditioned, publisher transcripts; not independently listened gold"}
