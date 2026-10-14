"""Offline Group C provenance/render/safety adapter. Never dispatches model calls.

Private inputs may be read only from D:/contextvoice-data; all generated artifacts
stay under the Group C root. CLI errors are categorical and never show payloads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from difflib import SequenceMatcher
from pathlib import Path

from contextvoice.eval.metrics import contains_term, score_text

ROOT = Path("D:/contextvoice-data/sprint3-groups/C")
DATA = Path("D:/contextvoice-data/datasets")
U = Path("D:/contextvoice-data/runs/s3-u-eval")
TOKEN = re.compile(r"\w+(?:['’-]\w+)*|[^\w\s]", re.UNICODE)
SUCCESS = {"ok", "success"}
ALIASES = {
    "heard_text": ("heard_text", "heard", "plain_text", "plain"),
    "final_text": ("final_text", "final", "corrected_text", "corrected", "text"),
    "uncertain_spans": ("uncertain_spans", "uncertain", "spans"),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    path = Path(path).resolve()
    if not path.is_relative_to(Path("D:/contextvoice-data").resolve()):
        raise ValueError("input_storage")
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def write(path, value, *, jsonl=False):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError("output_storage")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = ("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in value)
               if jsonl else json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary = path.with_name(path.name + ".safety.tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(path)


def unique(rows, key="id"):
    result = {}
    for row in rows:
        if row[key] in result:
            raise ValueError("duplicate_join_key")
        result[row[key]] = row
    return result


def timestamp(value):
    result = datetime.fromisoformat(value)
    if result.tzinfo is None:
        raise ValueError("timestamp_timezone")
    return result


def context_check(item, snippet_count=None):
    """Reject current/future messages, cutoff drift and known late edits."""
    provenance = item["context_provenance"]
    expected = timestamp(item["recorded_at"]) - timedelta(seconds=item["duration_s"] + 5)
    cutoff = timestamp(provenance["cutoff_at"])
    if abs((expected - cutoff).total_seconds()) > 0.002:
        raise ValueError("context_cutoff_mismatch")
    messages = provenance.get("messages", [])
    if len(messages) != provenance.get("message_count", len(messages)):
        raise ValueError("context_message_count")
    if provenance.get("sent_text_as_reference") is not False:
        raise ValueError("sent_message_label_provenance")
    for message in messages:
        if timestamp(message["created_at"]) >= cutoff:
            raise ValueError("context_not_strictly_prior")
        for key in ("updated_at", "edited_at"):
            if message.get(key) and timestamp(message[key]) >= cutoff:
                raise ValueError("context_late_edit")
    if snippet_count is not None and snippet_count != len(messages):
        known_capped_source = (
            provenance.get("source") == "copied_t3_snapshot"
            and provenance.get("policy") == "latest_prior_user_within_30min_cutoff_timestamp_minus_duration_minus_5s"
            and provenance.get("status") == "inferred_prior_thread"
            and 0 < snippet_count < len(messages) <= 8
        )
        if not known_capped_source:
            raise ValueError("context_snippet_provenance_mismatch")
    return bool(messages)


def compact_context(context):
    """Pure allowlist: no labels, baseline, summary, IDs, or arbitrary metadata."""
    terms = sorted(context.get("terms", []), key=lambda t: -float(t.get("weight", 1)))
    texts = list(dict.fromkeys(t["text"] for t in terms))[:32]
    snippets = list(context.get("snippets", []))
    while len(json.dumps({"terms": texts, "prior_messages": snippets},
                         ensure_ascii=False).encode("utf-8")) > 3400:
        if snippets:
            snippets.pop(0)  # Whole preceding messages only, no partial truncation.
        elif texts:
            texts.pop()
        else:
            break
    return {"terms": texts, "prior_messages": snippets}


def inference_payload(item):
    """Only audio is added by the caller. Never forward heard_baseline/labels."""
    return {"ranked_project_terms": item["context"]["terms"],
            "preceding_messages": item["context"]["prior_messages"]}


def public_context_check(cached):
    timing = cached["record"]
    if "context_prior_end_s" in timing and "start_s" in timing:
        if timing["context_prior_end_s"] > timing["start_s"]:
            raise ValueError("public_context_overlap")
        return {"kind": "preceding_publisher_captions", "boundary_touch":
                timing["context_prior_end_s"] == timing["start_s"], "t3_context": False}
    policy = cached.get("provenance", {}).get("context_policy", "")
    if not policy.startswith("Fixed task abstract/vocabulary plus ALL completed manually verified same-meeting turns ending <= clip start - 0.05s"):
        raise ValueError("public_context_provenance_missing")
    return {"kind": "fixed_task_vocabulary_and_verified_previous_meeting_turns",
            "source_context_policy": policy, "boundary_touch": False, "t3_context": False,
            "independent_timestamp_reconstruction": False}


def export_public(dataset, split):
    root = DATA / ("s2-hard-human-fresh-performance-v1" if dataset == "fresh"
                   else "s2-hard-human-balanced-technical-v1")
    raw = unique(read(root / "hypotheses.jsonl"))
    technical = set(unique(read(root / "technical-lexical-manifest.jsonl")))
    inventories = unique(read(root / "fa-inventory.jsonl"))
    inputs, refs = [], []
    for item in read(root / "manifest.jsonl"):
        uid = item["id"]
        cached = raw[uid]
        if item["split"] != split or (uid not in technical and cached["cohort"] != "negative_control"):
            continue
        provenance = public_context_check(cached)
        inputs.append({"id": uid, "dataset": dataset, "split": split,
                       "language": "en", "cohort": cached["cohort"],
                       "audio_path": str((root / item["audio"]).resolve()),
                       "audio_sha256": cached["audio_sha256"],
                       "heard_baseline": cached["heard_text"],
                       "context": compact_context(cached["context"]),
                       "context_provenance": provenance})
        refs.append({"id": uid, "label_tier": "public_publisher_caption",
                     "text": item["text"], "target_terms": item["target_terms"],
                     "inventory": inventories[uid]["context_terms"],
                     "provenance": {"independent_of_scored_engine": True,
                                    "independently_listened_gold": False,
                                    "asr_error_conditioned": uid in technical,
                                    "fa_inventory_complete_for_listed_terms_only": True}})
    return inputs, refs


def family_excluded_overlay(overlays, uid, family):
    exclusions = set(family.split("+"))
    candidates = []
    for row in overlays:
        if row.get("id") != uid or row.get("label_tier") != "silver":
            continue
        provenance = row.get("provenance", {})
        if set(provenance.get("excluded_families", [])) != exclusions:
            continue
        if (provenance.get("app_text_used_as_label") is not False
                or provenance.get("t3_sent_text_used_as_label") is not False
                or provenance.get("agreement_families", 0) < 2
                or not provenance.get("source_engines")):
            raise ValueError("unverified_family_overlay")
        candidates.append(row)
    if not candidates:
        return None
    signatures = {(r["text"], tuple(r["target_terms"])) for r in candidates}
    if len(signatures) != 1:
        raise ValueError("conflicting_family_overlays")
    chosen = candidates[0]
    return {k: chosen[k] for k in ("id", "label_tier", "text", "target_terms", "provenance")}


def export_private(families=("google", "openai", "google+openai")):
    from contextvoice.eval.user_bakeoff import MEDOID_POLICY, silver_reference

    corpus = DATA / "user-dictation-s3"
    sources = read(corpus / "manifest.jsonl")
    subset = set(unique(read(U / "items.jsonl")))
    votes = read(U / "silver-source-records.jsonl")
    overlay_path = U / "silver-by-arm.jsonl"
    overlays = read(overlay_path) if overlay_path.exists() else []
    inputs, labels = [], []
    for item in sources:
        if not context_check(item):
            continue
        context_path = (corpus / "contexts" / (item["context_id"] + ".json")).resolve()
        if not context_path.is_relative_to(corpus.resolve()):
            raise ValueError("context_path_escape")
        context = json.loads(context_path.read_text(encoding="utf-8-sig"))
        context_check(item, len(context.get("snippets", [])))
        inputs.append({"id": item["id"], "dataset": "private", "split": item["split"],
                       "language": item["language"], "cohort": "control_candidate"
                       if item["control_candidate"] else "dictation",
                       "audio_path": str((corpus / item["audio"]).resolve()),
                       "audio_sha256": item["audio_sha256"], "duration_s": item["duration_s"],
                       "heard_baseline": item["original_text"],
                       "app_output_baseline": item["app_output_text"],
                       "context": compact_context(context), "in_u_subset": item["id"] in subset,
                       "context_provenance": item["context_provenance"]})
        for family in families:
            voting_item = {**item, "context_terms": [t["text"] for t in context.get("terms", [])]}
            silver = silver_reference(voting_item, votes, exclude_families=set(family.split("+")), policy=MEDOID_POLICY)
            reference_source = "rebuilt_from_independent_source_votes"
            # The fixed-source DEV cohort supports the immutable selection
            # rationale. Broader later overlays may fill TEST only, never
            # retroactively change that DEV comparison cohort.
            if item["split"] == "test" and silver["label_tier"] != "silver":
                overlay = family_excluded_overlay(overlays, item["id"], family)
                if overlay:
                    silver = overlay
                    reference_source = "canonical_exact_family_excluded_overlay"
            labels.append({**silver, "family": family, "inventory": voting_item["context_terms"],
                           "adapter_reference_source": reference_source})
    return inputs, labels


def prepare():
    outputs, summary = {}, {}
    for dataset, split in (("balanced", "dev"), ("balanced", "test"), ("fresh", "test")):
        inputs, refs = export_public(dataset, split)
        name = dataset + "-" + split
        outputs[name] = inputs
        write(ROOT / "safety/manifests" / (name + ".jsonl"), inputs, jsonl=True)
        write(ROOT / "safety/references" / (name + ".jsonl"), refs, jsonl=True)
        summary[name] = {"clips": len(inputs), "cohorts": dict(Counter(r["cohort"] for r in inputs)),
                         "targets": sum(len(r["target_terms"]) for r in refs)}
    inputs, refs = export_private()
    for split in ("dev", "test"):
        for subset in (False, True):
            name = "private-" + split + ("-u" if subset else "")
            selected = [r for r in inputs if r["split"] == split and (not subset or r["in_u_subset"])]
            ids = {r["id"] for r in selected}
            write(ROOT / "safety/manifests" / (name + ".jsonl"), selected, jsonl=True)
            overlay = [r for r in refs if r["id"] in ids]
            write(ROOT / "safety/references" / (name + ".jsonl"), overlay, jsonl=True)
            summary[name] = {"clips": len(selected), "language": dict(Counter(r["language"] for r in selected)),
                             "silver_by_family": dict(Counter(r["family"] for r in overlay
                                 if r["label_tier"] == "silver")),
                             "gold": 0, "context_association": "timestamp_inferred_provisional"}
    summary["source_hashes"] = {"private_manifest": sha(DATA / "user-dictation-s3/manifest.jsonl"),
                                "silver_source_records": sha(U / "silver-source-records.jsonl")}
    if (U / "silver-by-arm.jsonl").exists():
        summary["source_hashes"]["silver_by_arm"] = sha(U / "silver-by-arm.jsonl")
    write(ROOT / "safety/manifests/summary.json", summary)
    return summary


def alias(payload, name):
    values = [payload[k] for k in ALIASES[name] if k in payload]
    if not values or any(v != values[0] for v in values):
        raise ValueError("missing_or_conflicting_alias")
    return values[0]


def parse_response(row):
    payload = row.get("response", row.get("structured", row.get("parsed")))
    raw_payload = payload
    if isinstance(payload, str):
        payload = json.loads(payload)
    if not isinstance(payload, dict):
        # Some producers put schema fields on the record itself.
        payload = row
    if "text" in payload and "spans" in payload and not any(k in payload for k in ALIASES["heard_text"]):
        from group_c_safety_final_schema import parse_response as parse_final

        parsed = parse_final(raw_payload if isinstance(raw_payload, str) else json.dumps(payload))
        # Final anchors remain the authority. Cumulative deltas remap them into
        # the reconstructed heard backbone, even for multiple length changes.
        spans, delta = [], 0
        for span in parsed.spans:
            start = span.start + delta
            spans.append({"start": start, "end": start + len(span.heard),
                          "heard": span.heard, "candidates": list(span.candidates),
                          "confidence": span.confidence, "chosen_text": span.text,
                          "original_start": span.start, "original_end": span.end})
            delta += len(span.heard) - (span.end - span.start)
        return {"heard_text": parsed.render("plain"), "final_text": parsed.text,
                "uncertain_spans": spans, "anchor_source": "final_text",
                "plain_definition": "final_text_with_only_declared_uncertain_spans_restored_to_heard",
                "confidence_event": "chosen_final_span_correct"}
    heard, final, spans = (alias(payload, key) for key in ALIASES)
    if not isinstance(heard, str) or not isinstance(final, str) or not isinstance(spans, list):
        raise TypeError("response_types")
    normalized, used = [], []
    for span in spans:
        candidates = span["candidates"]
        confidence = span["confidence"]
        if (not isinstance(span.get("heard"), str) or not span["heard"]
                or not isinstance(candidates, list) or not candidates
                or any(not isinstance(c, str) or not c.strip() for c in candidates)
                or isinstance(confidence, bool) or not isinstance(confidence, (int, float))
                or not math.isfinite(confidence) or not 0 <= confidence <= 1):
            raise ValueError("span_schema")
        start, end = span.get("start"), span.get("end")
        if start is None and end is None:
            matches = [m.start() for m in re.finditer(re.escape(span["heard"]), heard)]
            if len(matches) != 1:
                raise ValueError("span_ambiguous_anchor")
            start, end = matches[0], matches[0] + len(span["heard"])
        if (type(start) is not int or type(end) is not int or not 0 <= start < end <= len(heard)
                or heard[start:end] != span["heard"]):
            raise ValueError("span_anchor_mismatch")
        if any(start < b and end > a for a, b in used):
            raise ValueError("span_overlap")
        used.append((start, end))
        normalized.append({**span, "start": start, "end": end})
    return {"heard_text": heard, "final_text": final,
            "uncertain_spans": sorted(normalized, key=lambda s: s["start"]),
            "anchor_source": "heard_text", "plain_definition": "model_heard_text",
            "confidence_event": payload.get("confidence_event", row.get("confidence_event"))}


def render(response):
    heard = response["heard_text"]
    pieces, cursor = [], 0
    for span in response["uncertain_spans"]:
        # JSON string escaping makes delimiter-bearing alternatives unambiguous.
        candidates = " | ".join(json.dumps(c, ensure_ascii=False) for c in span["candidates"])
        pieces += [heard[cursor:span["end"]], " [maybe: " + candidates + "]"]
        cursor = span["end"]
    pieces.append(heard[cursor:])
    return {"plain": heard, "corrected": response["final_text"], "annotated": "".join(pieces)}


def strict_counts(reference, output):
    """Case-sensitive Unicode lexical/punctuation comparison, alongside normal WER."""
    ref, hyp = TOKEN.findall(reference), TOKEN.findall(output)
    counts = Counter()
    for op, i, j, a, b in SequenceMatcher(None, ref, hyp, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        counts["changed_reference_tokens"] += j - i
        counts["inserted_tokens"] += max(0, b - a - (j - i))
        if op == "replace":
            counts["case_only_changes"] += sum(x != y and x.casefold() == y.casefold()
                                                for x, y in zip(ref[i:j], hyp[a:b]))
    return {"strict_changed_reference_tokens": counts["changed_reference_tokens"],
            "strict_inserted_tokens": counts["inserted_tokens"],
            "strict_case_only_changes": counts["case_only_changes"],
            "strict_reference_tokens": len(ref)}


def candidate_oracle(reference, targets, inventory, response):
    """Potential alternative containment, never accuracy or agent intent.

    Called only after local schema/anchor validation. Failed output receives no
    raw-response/candidate credit and keeps every reference target denominator.
    """
    final = response["final_text"] if response else ""
    candidates = [c for span in response["uncertain_spans"] for c in span["candidates"]] if response else []
    final_hits = sum(contains_term(final, term) for term in targets)
    oracle_hits = sum(contains_term(final, term) or any(contains_term(c, term) for c in candidates)
                      for term in targets)
    suggested_false = [term for term in dict.fromkeys(inventory)
                       if not contains_term(reference, term) and any(contains_term(c, term) for c in candidates)]
    return {"target_count": len(targets), "final_target_hits": final_hits,
            "final_or_valid_candidate_oracle_hits": oracle_hits,
            "additional_candidate_oracle_hits": oracle_hits - final_hits,
            "candidate_strings": len(candidates),
            "candidate_false_inventory_suggestions": len(suggested_false),
            "additional_false_inventory_suggestions_not_committed": sum(not contains_term(final, t) for t in suggested_false),
            "outputs_with_candidate_false_inventory_suggestions": int(bool(suggested_false))}


def uncertainty_proxy(reference, response):
    """Strict reference-disagreement coverage, not human uncertainty truth.

    SequenceMatcher token blocks are deterministic descriptive alignments. Span
    candidate support is scored only when boundaries exactly match a block.
    Repeated words and alternative valid renderings can change that alignment.
    """
    matches = list(TOKEN.finditer(response["heard_text"]))
    heard = [m.group() for m in matches]
    ref = TOKEN.findall(reference)
    blocks = SequenceMatcher(None, heard, ref, autojunk=False).get_opcodes()
    errors, covered = set(), set()
    deletion_blocks = sum(op == "insert" for op, *_ in blocks)
    for op, i, j, _, _ in blocks:
        if op != "equal":
            errors.update(range(i, j))
    flagged, affected, candidate_scored, supported = set(), 0, 0, 0
    for span in response["uncertain_spans"]:
        indices = {i for i, m in enumerate(matches) if m.start() < span["end"]
                   and m.end() > span["start"]}
        flagged |= indices
        if indices & errors:
            affected += 1
        covered |= indices & errors
        for _, i, j, a, b in blocks:
            if indices and indices == set(range(i, j)):
                candidate_scored += 1
                supported += any(TOKEN.findall(c) == ref[a:b] for c in span["candidates"])
                break
    return {"heard_disagreement_tokens": len(errors), "flagged_tokens": len(flagged),
            "covered_disagreement_tokens": len(covered),
            "flagged_disagreement_tokens": len(flagged & errors),
            "spans": len(response["uncertain_spans"]), "spans_with_disagreement": affected,
            "candidate_support_eligible_spans": candidate_scored,
            "candidate_supported_spans": supported, "heard_missing_word_blocks": deletion_blocks}


def chosen_alignment_proxy(reference, response):
    """Caption/silver diagnostic only; never external-span or acoustic truth.

    Only canonical final offsets qualify. Each chosen span token must belong to
    an equal SequenceMatcher block, and mapped reference indices must be a single
    contiguous range. Finding its spelling elsewhere is deliberately irrelevant.
    """
    if response.get("anchor_source") != "final_text":
        return {"pairs": [], "declared_spans": len(response["uncertain_spans"]),
                "eligible_spans": 0, "ineligible_spans": len(response["uncertain_spans"])}
    tokens = list(TOKEN.finditer(response["final_text"]))
    ref = TOKEN.findall(reference)
    equal_map = {}
    for op, i, j, a, _ in SequenceMatcher(None, [m.group() for m in tokens], ref, autojunk=False).get_opcodes():
        if op == "equal":
            equal_map.update((index, a + index - i) for index in range(i, j))
    pairs, ineligible = [], 0
    for span in response["uncertain_spans"]:
        start, end = span["original_start"], span["original_end"]
        indices = [i for i, token in enumerate(tokens) if token.start() < end and token.end() > start]
        if not indices or any(tokens[i].start() < start or tokens[i].end() > end for i in indices):
            ineligible += 1
            continue
        mapped = [equal_map.get(i) for i in indices]
        compatible = (all(i is not None for i in mapped)
                      and mapped == list(range(mapped[0], mapped[0] + len(mapped))))
        pairs.append((span["confidence"], bool(compatible)))
    return {"pairs": pairs, "declared_spans": len(response["uncertain_spans"]),
            "eligible_spans": len(pairs), "ineligible_spans": ineligible}


def final_disagreement_coverage(reference, response):
    """Strict final-token error coverage, including unflagged/missing words.

    Reference-only tokens cannot be covered by output spans. They stay in the
    error-unit denominator. Empty failed outputs therefore remain full deletions.
    """
    final = response["final_text"] if response else ""
    tokens = list(TOKEN.finditer(final))
    errors, missing = set(), 0
    for op, i, j, a, b in SequenceMatcher(None, [m.group() for m in tokens], TOKEN.findall(reference), autojunk=False).get_opcodes():
        if op != "equal":
            errors.update(range(i, j))
            missing += max(0, b - a - (j - i))
    flagged = set()
    if response and response.get("anchor_source") == "final_text":
        for span in response["uncertain_spans"]:
            flagged.update(i for i, token in enumerate(tokens)
                           if token.start() < span["original_end"] and token.end() > span["original_start"])
    covered = len(errors & flagged)
    return {"final_disagreement_tokens": len(errors), "covered_final_disagreement_tokens": covered,
            "unflagged_final_disagreement_tokens": len(errors - flagged),
            "missing_reference_tokens": missing, "final_error_units_including_missing": len(errors) + missing,
            "unflagged_error_units_including_missing": len(errors) - covered + missing,
            "canonical_final_anchor_outputs": int(bool(response and response.get("anchor_source") == "final_text"))}


def summarize_alignment_proxy(diagnostics, label_kind):
    pairs = [tuple(pair) for d in diagnostics for pair in d["pairs"]]
    result = reliability(pairs, confidence_event="strict_contiguous_chosen_span_reference_alignment")
    result.update(kind=label_kind + " alignment proxy", formal_external_span_calibration=False,
                  acoustic_confidence_calibration=False, user_gold_calibration=False,
                  status="measured_alignment_proxy" if pairs else "not_measured_no_eligible_declared_spans",
                  declared_spans=sum(d["declared_spans"] for d in diagnostics),
                  eligible_spans=sum(d["eligible_spans"] for d in diagnostics),
                  ineligible_spans=sum(d["ineligible_spans"] for d in diagnostics),
                  compatible_spans=sum(y for _, y in pairs),
                  event="All chosen-span strict Unicode tokens align equal and contiguously to corresponding reference tokens using canonical final offsets.",
                  limitations=["Conditioned on model-declared uncertain spans; not all-word confidence.",
                               "Strict token alignment is deterministic but repeated words and valid alternate renderings affect it.",
                               "Publisher captions are not listened gold." if label_kind == "caption"
                               else "Family-excluded silver is provisional engine agreement, not user truth.",
                               "No claim that self-reported confidence is acoustically or user-gold calibrated."])
    return result


def reliability(pairs, bins=10, confidence_event="first_candidate_correct"):
    if not pairs:
        return {"n": 0, "brier": None, "ece": None, "bins": [],
                "status": "not_measured_no_external_span_labels"}
    buckets = defaultdict(list)
    for confidence, correct in pairs:
        if not math.isfinite(confidence) or not 0 <= confidence <= 1 or type(correct) is not bool:
            raise ValueError("reliability_label_type")
        buckets[min(bins - 1, int(confidence * bins))].append((confidence, correct))
    summaries, ece = [], 0.0
    for index, values in sorted(buckets.items()):
        mean = sum(p for p, _ in values) / len(values)
        accuracy = sum(y for _, y in values) / len(values)
        ece += len(values) / len(pairs) * abs(mean - accuracy)
        summaries.append({"bin": index, "n": len(values), "mean_confidence": mean,
                          "observed_event_accuracy": accuracy})
    return {"n": len(pairs), "brier": sum((p - y) ** 2 for p, y in pairs) / len(pairs),
            "ece": ece, "bins": summaries, "status": "measured_external_span_labels",
            "confidence_event": confidence_event, "calibrated_claim": False}


def external_pairs(uid, response, truth):
    """Never turn whole-transcript silver agreement into calibration truth."""
    event = response.get("confidence_event")
    if event not in {"first_candidate_correct", "chosen_final_span_correct"}:
        return []
    pairs = []
    for span in response["uncertain_spans"]:
        chosen_event = event == "chosen_final_span_correct"
        start = span["original_start"] if chosen_event else span["start"]
        end = span["original_end"] if chosen_event else span["end"]
        candidate = span["chosen_text"] if chosen_event else span["candidates"][0]
        matched = [t for t in truth if t.get("id") == uid and t.get("start") == start
                   and t.get("end") == end and t.get("heard") == span["heard"]
                   and t.get("candidate") == candidate
                   and (not chosen_event or (t.get("confidence_event") == event
                                            and t.get("anchor_source") == "final_text"))
                   and t.get("label_source") in {"explicit_user_review", "independent_span_annotation"}]
        if len(matched) > 1:
            raise ValueError("duplicate_span_truth")
        if matched:
            if type(matched[0].get("correct")) is not bool:
                raise ValueError("span_truth_type")
            pairs.append((span["confidence"], matched[0]["correct"]))
    return pairs


def distribution(values):
    values = sorted(v for v in values if isinstance(v, (int, float))
                    and not isinstance(v, bool) and math.isfinite(v) and v >= 0)
    def percentile(q):
        pos = (len(values) - 1) * q
        lo = int(pos)
        hi = min(len(values) - 1, lo + 1)
        return values[lo] + (values[hi] - values[lo]) * (pos - lo)
    return ({"n": len(values), "mean_ms": sum(values) / len(values),
             "p50_ms": percentile(.5), "p95_ms": percentile(.95)} if values
            else {"n": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None})


def evaluate(inputs, refs, outputs, *, family, span_truth=()):
    selected_refs = [r for r in refs if r.get("family", family) == family]
    references, predictions = unique(selected_refs), unique(outputs)
    if set(predictions) - {r["id"] for r in inputs}:
        raise ValueError("unknown_output_id")
    detailed, pairs_by_event = [], defaultdict(list)
    for item in inputs:
        uid = item["id"]
        row = predictions.get(uid, {})
        status, response = row.get("status", "missing_output"), None
        if status in SUCCESS:
            try:
                response = parse_response(row)
            except (ValueError, TypeError, KeyError, json.JSONDecodeError):
                status = "invalid_structured_response"
        # One-shot failure has no valid audio transcript; never credit saved ASR.
        heard = response["heard_text"] if response is not None else ""
        final = response["final_text"] if response is not None else ""
        reference = references.get(uid)
        eligible = bool(reference and reference["label_tier"] in {"silver", "public_publisher_caption", "gold"})
        if reference and reference["label_tier"] == "silver":
            provenance = reference["provenance"]
            if (not set(family.split("+")).issubset(provenance.get("excluded_families", []))
                    or provenance.get("app_text_used_as_label") is not False
                    or provenance.get("t3_sent_text_used_as_label") is not False):
                raise ValueError("dependent_silver_reference")
        result = {"id": uid, "split": item["split"], "language": item["language"],
                  "cohort": item["cohort"], "status": status, "label_eligible": eligible,
                  "output_validity": "valid" if response else "no_valid_output",
                  "label_tier": reference["label_tier"] if reference else "absent",
                  "rendered": render(response) if response else None,
                  "plain_definition": response.get("plain_definition") if response else "no_valid_output",
                  "anchor_source": response.get("anchor_source") if response else None,
                  "self_report_confidences": [s["confidence"] for s in response["uncertain_spans"]] if response else [],
                  "client_latency_ms": row.get("client_latency_ms", row.get("timings_ms", {}).get("stop_to_parsed", row.get("latency_ms"))),
                  "request_latency_ms": row.get("request_latency_ms", row.get("metadata", {}).get("request_latency_ms")),
                  "synchronous_return_ms": row.get("synchronous_return_ms"),
                  "metrics": {}}
        if response and row.get("rendered"):
            for mode in ("plain", "corrected"):
                if row["rendered"].get(mode) != result["rendered"][mode]:
                    raise ValueError("producer_render_mismatch")
        if eligible:
            ref, targets, inventory = reference["text"], reference["target_terms"], reference["inventory"]
            for mode, text in (("plain", heard), ("corrected", final),
                               ("offline_saved_asr_baseline", item.get("heard_baseline", ""))):
                result["metrics"][mode] = {**score_text(ref, text, targets, inventory).to_dict(),
                                            **strict_counts(ref, text)}
            # Annotation content is alternatives, not committed words: score the
            # audible backbone only. An agent-intent test belongs to worker W.
            result["metrics"]["annotated_backbone"] = dict(result["metrics"]["plain"])
            result["target_gains_vs_heard"] = sum(contains_term(final, t) and not contains_term(heard, t) for t in targets)
            result["target_losses_vs_heard"] = sum(contains_term(heard, t) and not contains_term(final, t) for t in targets)
            result["final_annotation_disagreement"] = final_disagreement_coverage(ref, response)
            result["candidate_oracle"] = candidate_oracle(ref, targets, inventory, response)
            if response:
                result["uncertainty_proxy"] = uncertainty_proxy(ref, response)
                proxy_kind = "caption" if reference["label_tier"] == "public_publisher_caption" else "silver"
                if reference["label_tier"] != "gold":
                    result[proxy_kind + "_alignment_proxy"] = chosen_alignment_proxy(ref, response)
                pairs_by_event[response.get("confidence_event")].extend(external_pairs(uid, response, span_truth))
        detailed.append(result)
    summary = aggregate(detailed)
    summary["reliability_by_event"] = {event: reliability(pairs, confidence_event=event)
                                       for event, pairs in pairs_by_event.items() if event and pairs}
    return detailed, summary


def aggregate(rows, pairs=()):
    summaries = {}
    strata = {"all": rows}
    for axis in ("split", "language", "cohort", "label_tier", "output_validity"):
        for value in sorted({r[axis] for r in rows}):
            strata[axis + ":" + value] = [r for r in rows if r[axis] == value]
    metric_keys = ("target_hits", "target_count", "term_fa", "word_errors", "reference_words",
                   "strict_changed_reference_tokens", "strict_inserted_tokens", "strict_case_only_changes",
                   "strict_reference_tokens")
    for name, selected in strata.items():
        labeled = [r for r in selected if r["label_eligible"]]
        modes = {}
        for mode in ("plain", "corrected", "annotated_backbone", "offline_saved_asr_baseline"):
            sums = {k: sum(r["metrics"][mode][k] for r in labeled) for k in metric_keys}
            modes[mode] = {**sums, "term_acc": sums["target_hits"] / sums["target_count"]
                           if sums["target_count"] else None,
                           "wer": sums["word_errors"] / sums["reference_words"]
                           if sums["reference_words"] else None}
        proxy = Counter()
        final_proxy = Counter()
        oracle = Counter()
        for row in labeled:
            proxy.update(row.get("uncertainty_proxy", {}))
            final_proxy.update(row.get("final_annotation_disagreement", {}))
            oracle.update(row.get("candidate_oracle", {}))
        confidences = [c for r in selected for c in r.get("self_report_confidences", [])]
        summaries[name] = {"attempts": len(selected), "valid_structured_outputs": sum(r["status"] in SUCCESS for r in selected),
                           "statuses": dict(Counter(r["status"] for r in selected)),
                           "plain_definitions": dict(Counter(r.get("plain_definition", "unspecified") for r in selected)),
                           "labeled_attempts": len(labeled), "unlabeled_attempts": len(selected) - len(labeled),
                           "modes": modes, "strict_uncertainty_disagreement_proxy": dict(proxy),
                           "final_annotation_disagreement": {**dict(final_proxy),
                               "coverage_including_unflagged_and_missing": final_proxy["covered_final_disagreement_tokens"] / final_proxy["final_error_units_including_missing"]
                               if final_proxy["final_error_units_including_missing"] else None},
                           "caption_alignment_proxy": summarize_alignment_proxy([r["caption_alignment_proxy"] for r in labeled if "caption_alignment_proxy" in r], "caption"),
                           "silver_alignment_proxy": summarize_alignment_proxy([r["silver_alignment_proxy"] for r in labeled if "silver_alignment_proxy" in r], "silver"),
                           "candidate_oracle": {**dict(oracle),
                               "potential_coverage": oracle["final_or_valid_candidate_oracle_hits"] / oracle["target_count"]
                               if oracle["target_count"] else None,
                               "interpretation": "Potential exact-case target containment in final text OR valid anchored alternatives; NOT TermAcc or agent intent. False suggestions are NOT committed insertions; inventory-limited distinct terms per utterance."},
                           "strict_uncertainty_proxy_rates": {
                               "heard_disagreement_coverage": proxy["covered_disagreement_tokens"] / proxy["heard_disagreement_tokens"]
                               if proxy["heard_disagreement_tokens"] else None,
                               "flagged_token_disagreement_precision": proxy["flagged_disagreement_tokens"] / proxy["flagged_tokens"]
                               if proxy["flagged_tokens"] else None,
                               "flagged_span_disagreement_precision": proxy["spans_with_disagreement"] / proxy["spans"]
                               if proxy["spans"] else None,
                               "candidate_support_rate_on_exactly_aligned_blocks": proxy["candidate_supported_spans"] / proxy["candidate_support_eligible_spans"]
                               if proxy["candidate_support_eligible_spans"] else None},
                           "self_report_confidence": {"n": len(confidences),
                               "mean": sum(confidences) / len(confidences) if confidences else None,
                               "bins_tenths": dict(Counter(min(9, int(c * 10)) for c in confidences)),
                               "interpretation": "uncalibrated_model_self_report"},
                           "client_latency": distribution([r["client_latency_ms"] for r in selected]),
                           "request_latency": distribution([r["request_latency_ms"] for r in selected]),
                           "successful_client_latency": distribution([r["client_latency_ms"] for r in selected if r["status"] in SUCCESS]),
                           "successful_request_latency": distribution([r["request_latency_ms"] for r in selected if r["status"] in SUCCESS]),
                           "synchronous_return_latency": distribution([r.get("synchronous_return_ms") for r in selected]),
                           "paired_corrected_vs_heard": {
                               "target_gains": sum(r.get("target_gains_vs_heard", 0) for r in labeled),
                               "target_losses": sum(r.get("target_losses_vs_heard", 0) for r in labeled),
                               "new_false_inventory_terms": sum(len(set(r["metrics"]["corrected"]["false_terms"])
                                   - set(r["metrics"]["plain"]["false_terms"])) for r in labeled),
                               "removed_false_inventory_terms": sum(len(set(r["metrics"]["plain"]["false_terms"])
                                   - set(r["metrics"]["corrected"]["false_terms"])) for r in labeled),
                               "word_error_delta": modes["corrected"]["word_errors"] - modes["plain"]["word_errors"]}}
    return {"strata": summaries, "reliability": reliability(list(pairs)),
            "false_insertion_mode": "STRICT_CASE_SENSITIVE",
            "failure_policy": "empty_one_shot_output; saved_ASR_separate_offline_baseline",
            "annotated_scoring": "heard_backbone_only; alternatives_are_not_inserted_words; agent_intent_unmeasured",
            "limits": ["Silver is provisional disagreement, not genuine wrong changes or human gold.",
                       "Public references are publisher captions, not independently listened gold.",
                       "FA detects supplied inventory only; strict token changes also include benign changes.",
                       "Uncertain coverage/precision is a strict disagreement proxy, not human uncertainty truth.",
                       "Self-confidence is not calibrated; external span truth and event semantics required.",
                       "Client/request latency excludes unmeasured composer delivery; no Stop-to-editable claim."]}


def audit_saved_models():
    """Read immutable policy-selected cohorts; retain failed and missing outputs.

    A partial durable run is explicitly in-progress, never a completed experiment.
    No output or freeze from the producer is changed, and no model is invoked.
    """
    overview = {}
    for folder in sorted((ROOT / "models").iterdir()):
        policy_path, output_path = folder / "policy.json", folder / "records.jsonl"
        if not folder.is_dir() or not policy_path.exists() or not output_path.exists():
            continue
        policy = json.loads(policy_path.read_text(encoding="utf-8-sig"))
        dataset, split = policy["dataset"], policy["split"]
        freeze_validation = None
        if split == "test":
            freeze_path = ROOT / "models/freeze.json"
            frozen = json.loads(freeze_path.read_text(encoding="utf-8-sig"))
            validate_model_freeze(policy, frozen)
            freeze_validation = {"freeze_sha256": sha(freeze_path), "params_match": True,
                                 "inference_source_hashes_match": True, "frozen_utc": frozen["frozen_utc"]}
        model = policy["params"]["model"]
        family = model.split("/", 1)[0]
        if family not in {"google", "openai"}:
            raise ValueError("unsupported_scoring_family")
        name = dataset + "-" + split + ("-u" if dataset == "private" else "")
        manifest_path, reference_path = (ROOT / "safety" / part / (name + ".jsonl")
                                         for part in ("manifests", "references"))
        inputs, references = read(manifest_path), read(reference_path)
        ids = set(policy["ids"])
        if len(ids) != len(policy["ids"]):
            raise ValueError("duplicate_policy_id")
        selected = [r for r in inputs if r["id"] in ids]
        if len(selected) != len(ids):
            raise ValueError("unknown_policy_id")
        outputs = read(output_path)
        source = unique(selected)
        hash_kinds = Counter()
        for row in outputs:
            if row["id"] not in source:
                raise ValueError("unexpected_policy_output")
            if row.get("audio_sha256") and row["audio_sha256"] != source[row["id"]]["audio_sha256"]:
                # The existing producer's generic digest normalizes CRLF even
                # for audio bytes. Preserve that artifact; disclose its kind
                # while verifying against the same current source bytes.
                audio_bytes = Path(source[row["id"]]["audio_path"]).read_bytes()
                legacy = hashlib.sha256(audio_bytes.replace(b"\r\n", b"\n")).hexdigest()
                if legacy != row["audio_sha256"]:
                    raise ValueError("producer_audio_hash_mismatch")
                if hashlib.sha256(audio_bytes).hexdigest() != source[row["id"]]["audio_sha256"]:
                    raise ValueError("source_audio_hash_mismatch")
                hash_kinds["verified_legacy_LF_normalized_audio_digest"] += 1
            elif row.get("audio_sha256"):
                hash_kinds["raw_audio_digest_matches_source"] += 1
            else:
                hash_kinds["audio_digest_unavailable"] += 1
        rows, summary = evaluate(selected, references, outputs, family=family)
        metric_mismatches = Counter()
        for producer in outputs:
            derived = next(r for r in rows if r["id"] == producer["id"])
            if dataset != "private":
                for key, value in producer.get("metrics", {}).items():
                    if key in derived["metrics"]["corrected"] and derived["metrics"]["corrected"][key] != value:
                        metric_mismatches[key] += 1
        summary.update(run=folder.name, model=model, dataset=dataset, split=split,
                       policy_params=policy["params"], expected_clips=len(selected),
                       recorded_clips=len(outputs), missing_outputs=len(selected) - len(outputs),
                       completion="complete" if len(selected) == len(outputs) else "in_progress_snapshot",
                       producer_metric_mismatch_counts=dict(metric_mismatches),
                       audio_digest_provenance=dict(hash_kinds),
                       producer_source_hashes=policy.get("producer_source_hashes", policy.get("source_hashes")),
                       audit_policy_source_hashes=policy.get("source_hashes"),
                       producer_run=policy.get("producer_run", folder.name),
                       offline_parser_change=policy.get("offline_parser_change"),
                       latency_provenance=policy.get("latency_scope", "original_stop_to_parsed; composer_excluded"),
                       fresh_latency_available=not bool(policy.get("offline_parser_change")),
                       freeze_validation=freeze_validation,
                       input_hashes={"policy": sha(policy_path), "outputs": sha(output_path),
                                     "references": sha(reference_path), "manifest": sha(manifest_path)},
                       scorer_source_sha256=sha(__file__))
        dest = ROOT / "safety/audits/models" / folder.name
        write(dest / "rows.jsonl", rows, jsonl=True)
        write(dest / "summary.json", summary)
        overview[folder.name] = {k: summary[k] for k in ("model", "dataset", "split", "completion",
                                                     "expected_clips", "recorded_clips", "producer_metric_mismatch_counts")}
        overview[folder.name]["strata"] = summary["strata"]
        overview[folder.name]["reliability"] = summary["reliability"]
    write(ROOT / "safety/audits/models-summary.json", overview)
    write(ROOT / "coordination/safety-audit.json", {
        "worker": "s3-gc-safety", "status": "saved_models_audited_offline",
        "summary": str(ROOT / "safety/audits/models-summary.json"),
        "runs": {name: {key: value[key] for key in ("completion", "expected_clips", "recorded_clips", "producer_metric_mismatch_counts")}
                 for name, value in overview.items()}, "paid_calls": 0,
        "strict_controls": "632 textual controls; identity/mutation is scorer validation, not audio safety",
        "silver_test": "Absent until independent family votes or family-excluded canonical overlays exist"})
    return overview


def validate_model_freeze(policy, frozen):
    if (frozen.get("split") != "dev" or frozen.get("frozen_before_test") is not True
            or frozen.get("params") != policy.get("params")
            or frozen.get("source_hashes") != policy.get("source_hashes")):
        raise ValueError("model_freeze_mismatch")


def audit_saved_speed():
    """Audit cancelled speed experiments separately from the frozen model arm."""
    overview = {}
    for folder in sorted((ROOT / "speed").iterdir()):
        preflight, output = folder / "preflight.json", folder / "records.jsonl"
        if not folder.is_dir() or not preflight.exists() or not output.exists():
            continue
        plan = json.loads(preflight.read_text(encoding="utf-8-sig"))
        family = "+".join(sorted({m.split("/", 1)[0] for m in plan["params"]["models"]}))
        if not set(family.split("+")).issubset({"google", "openai"}):
            raise ValueError("unsupported_scoring_family")
        inputs, refs = [], []
        for dataset, split in sorted({(i["dataset"], i["split"]) for i in plan["items"]}):
            ids = {i["id"] for i in plan["items"] if i["dataset"] == dataset and i["split"] == split}
            name = dataset + "-" + split + ("-u" if dataset == "private" else "")
            source = read(ROOT / "safety/manifests" / (name + ".jsonl"))
            selected = [r for r in source if r["id"] in ids]
            if len(selected) != len(ids):
                raise ValueError("unknown_speed_plan_id")
            inputs.extend(selected)
            refs.extend(r for r in read(ROOT / "safety/references" / (name + ".jsonl"))
                        if r["id"] in ids)
        outputs = read(output)
        rows, summary = evaluate(inputs, refs, outputs, family=family)
        summary.update(run=folder.name, params=plan["params"], family_exclusions=family.split("+"),
                       condition="cancelled_speed_worker_saved_attempts; no_default_claim",
                       expected_clips=len(inputs), recorded_clips=len(outputs),
                       completion="complete_planned_subset" if len(inputs) == len(outputs) else "in_progress_snapshot",
                       input_hashes={"preflight": sha(preflight), "outputs": sha(output)},
                       scorer_source_sha256=sha(__file__))
        dest = ROOT / "safety/audits/speed" / folder.name
        write(dest / "rows.jsonl", rows, jsonl=True)
        write(dest / "summary.json", summary)
        overview[folder.name] = {k: summary[k] for k in ("params", "completion", "expected_clips", "recorded_clips", "strata", "reliability")}
    write(ROOT / "safety/audits/speed-summary.json", overview)
    return overview


def audit_speed_recovery():
    overview = {}
    root = ROOT / "speed-recovery"
    if not root.exists():
        return overview
    for folder in sorted(root.iterdir()):
        policy_path, output = folder / "policy.json", folder / "records.jsonl"
        if not folder.is_dir() or not policy_path.exists() or not output.exists():
            continue
        split, dataset, _ = folder.name.split("-", 2)
        if split not in {"dev", "test"} or dataset not in {"balanced", "fresh", "private"}:
            raise ValueError("unknown_speed_dataset")
        policy = json.loads(policy_path.read_text(encoding="utf-8-sig"))
        family = "+".join(sorted({m.split("/", 1)[0] for m in policy["params"]["models"]}))
        if not set(family.split("+")).issubset({"google", "openai"}):
            raise ValueError("unsupported_scoring_family")
        freeze_validation = None
        if split == "test":
            frozen_path = root / "freeze.json"
            frozen = json.loads(frozen_path.read_text(encoding="utf-8-sig"))
            if frozen.get("profile") != policy.get("profile") or frozen.get("source") != policy.get("source"):
                raise ValueError("speed_freeze_mismatch")
            freeze_validation = {"freeze_sha256": sha(frozen_path), "profile_and_source_match": True,
                                 "frozen_utc": frozen["frozen_utc"]}
        name = dataset + "-" + split + ("-u" if dataset == "private" else "")
        manifest = ROOT / "safety/manifests" / (name + ".jsonl")
        references = ROOT / "safety/references" / (name + ".jsonl")
        ids = set(policy["ids"])
        selected = [r for r in read(manifest) if r["id"] in ids]
        if len(selected) != len(policy["ids"]):
            raise ValueError("unknown_speed_policy_id")
        outputs = read(output)
        rows, summary = evaluate(selected, read(references), outputs, family=family)
        summary.update(run=folder.name, profile=policy["profile"], params=policy["params"],
                       family_exclusions=family.split("+"), dataset=dataset, split=split,
                       expected_clips=len(selected), recorded_clips=len(outputs),
                       completion="complete" if len(selected) == len(outputs) else "in_progress_snapshot",
                       freeze_validation=freeze_validation,
                       timing_scope="client_latency is validated winner publication; synchronous return separately includes paid loser drain; composer delivery unmeasured",
                       inference_source_hashes=policy["source"],
                       input_hashes={"policy": sha(policy_path), "outputs": sha(output),
                                     "references": sha(references), "manifest": sha(manifest)},
                       scorer_source_sha256=sha(__file__))
        dest = ROOT / "safety/audits/speed-recovery" / folder.name
        write(dest / "rows.jsonl", rows, jsonl=True)
        write(dest / "summary.json", summary)
        overview[folder.name] = {k: summary[k] for k in ("profile", "params", "completion", "expected_clips", "recorded_clips", "strata", "reliability", "timing_scope")}
    write(ROOT / "safety/audits/speed-recovery-summary.json", overview)
    return overview


def compare_private_dev(replay=False):
    suffix = "-dedup-replay" if replay else ""
    runs = tuple(name + suffix for name in ("lead-private-dev-mini-messages", "lead-private-dev-mini-terms"))
    comparison = {"scope": "DEV only; no TEST selection", "family_excluded": ["openai"],
                  "label_kind": "provisional independent-family medoid silver; user gold absent",
                  "genuine_wrong_changes": None, "runs": {}, "paid_calls_by_safety": 0}
    comparison["condition"] = "offline_exact_candidate_dedup_replay" if replay else "original_saved_attempts"
    reference_hashes = set()
    for name in runs:
        path = ROOT / "safety/audits/models" / name / "summary.json"
        if not path.exists():
            comparison["runs"][name] = {"completion": "not_available"}
            continue
        summary = json.loads(path.read_text(encoding="utf-8-sig"))
        reference_hashes.add(summary["input_hashes"]["references"])
        comparison["runs"][name] = {"completion": summary["completion"],
            "expected_clips": summary["expected_clips"], "recorded_clips": summary["recorded_clips"],
            "params": summary["policy_params"],
            "overall": summary["strata"]["all"],
            "language_strata": {key: value for key, value in summary["strata"].items() if key.startswith("language:")},
            "reference_sha256": summary["input_hashes"]["references"],
            "producer_run": summary["producer_run"],
            "producer_source_hashes": summary["producer_source_hashes"],
            "offline_parser_change": summary["offline_parser_change"],
            "latency_provenance": summary["latency_provenance"],
            "fresh_latency_available": summary["fresh_latency_available"],
            "reliability": summary["reliability"]}
    if len(reference_hashes) > 1:
        raise ValueError("comparison_reference_drift")
    comparison["complete_for_selection"] = all(r.get("completion") == "complete" for r in comparison["runs"].values())
    comparison["interpretation"] = ("Same fixed family-excluded reference cohort. Failures score empty. "
        "Unlabeled clips retain attempt counts but are not given invented accuracy. "
        "Strict differences include benign case/format changes; uncertainty precision is a disagreement proxy. "
        "Lead selects using DEV evidence and promotion-policy; this comparison is not a TEST tuning rule.")
    write(ROOT / "coordination" / ("safety-private-dev-comparison" + suffix + ".json"), comparison)
    return comparison


def controls_audit(prediction_path=None):
    from group_c_safety_canonical_controls import load_controls, score

    path = ROOT / "safety/controls/dictation_controls.jsonl"
    controls = load_controls(path)
    if prediction_path:
        records = read(prediction_path)
        predictions = {r["id"]: r["output_text"] for r in records}
        if len(predictions) != len(records):
            raise ValueError("duplicate_control_prediction")
        report = score(controls, predictions, modes=("strict",), require_complete=True, include_items=False)
        report["condition"] = "supplied_saved_predictions"
    else:
        # Identity and adversarial mutation are scorer validation, NOT model trials.
        identity = score(controls, {c["id"]: c["text"] for c in controls},
                         modes=("strict",), include_items=False)
        mutation = {c["id"]: c["text"] for c in controls}
        for c in controls:
            for trap in c["traps"]:
                mutation[c["id"]] = mutation[c["id"]].replace(trap["span"], trap["tempting"], 1)
        report = {"condition": "scorer_validation_only_no_model_calls", "identity": identity,
                  "adversarial_mutation": score(controls, mutation, modes=("strict",), include_items=False)}
    report["controls_sha256"] = sha(path)
    write(ROOT / "safety/controls/audit.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    sub.add_parser("audit-models")
    sub.add_parser("audit-speed")
    sub.add_parser("audit-speed-recovery")
    compare = sub.add_parser("compare-private-dev")
    compare.add_argument("--replay", action="store_true")
    audit = sub.add_parser("controls")
    audit.add_argument("--predictions", type=Path)
    ev = sub.add_parser("score")
    ev.add_argument("--manifest", type=Path, required=True)
    ev.add_argument("--references", type=Path, required=True)
    ev.add_argument("--outputs", type=Path, required=True)
    ev.add_argument("--family", choices=("google", "openai", "google+openai"), required=True)
    ev.add_argument("--arm", help="select exact arm from a multi-arm saved output file")
    ev.add_argument("--span-truth", type=Path)
    ev.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        summary = prepare()
    elif args.command == "audit-models":
        summary = audit_saved_models()
    elif args.command == "audit-speed":
        summary = audit_saved_speed()
    elif args.command == "audit-speed-recovery":
        summary = audit_speed_recovery()
    elif args.command == "compare-private-dev":
        summary = compare_private_dev(args.replay)
    elif args.command == "controls":
        summary = controls_audit(args.predictions)
    else:
        outputs = read(args.outputs)
        if args.arm:
            outputs = [r for r in outputs if r.get("arm") == args.arm]
        rows, summary = evaluate(read(args.manifest), read(args.references), outputs,
                                 family=args.family, span_truth=read(args.span_truth) if args.span_truth else ())
        summary["input_hashes"] = {k: sha(getattr(args, k)) for k in ("manifest", "references", "outputs")}
        summary["arm"] = args.arm
        write(args.out / "rows.jsonl", rows, jsonl=True)
        write(args.out / "summary.json", summary)
    # Even aggregate results live on D:; CLI exposes only completion.
    print(json.dumps({"status": "ok", "command": args.command}))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 - never expose private inputs in tracebacks
        raise SystemExit("Group C safety failed (" + type(exc).__name__ + "); private details suppressed") from None
