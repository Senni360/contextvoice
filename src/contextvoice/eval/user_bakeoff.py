"""Private dictation bakeoff: independent silver agreement and later user gold.

No app/T3 output is a reference. Pure scoring functions accept synthetic objects;
CLI storage guards keep all private records on D:. Provider errors are never saved.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

from contextvoice.eval.metrics import contains_term, edit_distance, normalize_words

SCHEMA_VERSION = 1
TAG = "s3-u-eval"
MAX_BUDGET_USD = 7.0
SILVER_POLICY = "independent-family-normalized-exact-v1"
SUCCESS = {"ok", "success"}


def private_path(path: str | Path) -> Path:
    """Resolve a private artifact path and refuse the repo/installed-app drives."""
    result = Path(path).resolve()
    root = Path(r"D:\contextvoice-data").resolve()
    if not result.is_relative_to(root):
        raise ValueError("private artifacts must stay under D:/contextvoice-data")
    return result


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: str | Path, value: object) -> None:
    target = private_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(target)


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    target = private_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def language_stratum(item: dict) -> str:
    """Heuristic metadata, not a language gold label. ASR still autodetects."""
    supplied = item.get("language", item.get("language_heuristic", item.get("language_hint")))
    if isinstance(supplied, dict):
        supplied = supplied.get("language", supplied.get("label"))
    if isinstance(supplied, str):
        supplied = supplied.lower().replace("_", "-")
        if supplied in {"en", "english", "en-us", "en-gb"}:
            return "en"
        if supplied in {"nl", "dutch", "nl-nl"}:
            return "nl"
        if supplied in {"mixed", "nl-en", "en-nl", "dutch/mixed", "nl/mixed"}:
            return "mixed"
    words = normalize_words(item.get("transcription_text", item.get("original_text", "")))
    dutch = sum(w in {"ik", "jij", "het", "een", "niet", "deze", "dat", "met", "voor", "naar", "mijn", "graag", "zijn", "wordt"} for w in words)
    english = sum(w in {"the", "is", "to", "and", "that", "this", "with", "for", "please", "should", "want", "you", "it", "of"} for w in words)
    if dutch >= 2 and english >= 2:
        return "mixed"
    if dutch >= 2:
        return "nl"
    if english >= 2:
        return "en"
    return "unknown"


def _terms(item: dict) -> list[str]:
    values = item.get("context_terms", item.get("target_terms", []))
    return list(dict.fromkeys(t if isinstance(t, str) else t["text"] for t in values if t))


def _record_index(records: Iterable[dict]) -> dict[tuple[str, str], dict]:
    """Reject ambiguous duplicates rather than silently select a better retry."""
    index = {}
    for row in records:
        key = (str(row["id"]), str(row["arm"]))
        if key in index and index[key] != row:
            raise ValueError("conflicting duplicate saved output; choose one run explicitly")
        index[key] = row
    return index


def silver_reference(
    item: dict, records: Iterable[dict], *, exclude_families: Iterable[str] = (), min_families: int = 2
) -> dict:
    """Conservative unsupervised agreement; normalized full utterances must match.

    Families, not models/variants, vote. Within-family conflicting eligible outputs
    cause that family to abstain. Hinted outputs, app baselines and derived paths
    cannot vote. The winning group must have >=2 families and strict majority of
    all available family votes. Exact term spelling needs its own >=2-family vote.
    This confidence is agreement evidence, never a calibrated truth probability.
    """
    if min_families < 2:
        raise ValueError("silver requires at least two independent families")
    excluded = set(exclude_families) | {"app", "unknown"}
    eligible = defaultdict(list)
    for row in records:
        family = row.get("engine_family", "unknown")
        if (str(row.get("id")) != str(item["id"]) or family in excluded
                or row.get("status") not in SUCCESS or row.get("reference_vote") is not True
                or row.get("hints") is not False or row.get("derived", False)
                or not isinstance(row.get("text"), str) or not normalize_words(row["text"])):
            continue
        eligible[family].append(row)
    votes, conflicting = {}, []
    for family, rows in sorted(eligible.items()):
        if len({tuple(normalize_words(row["text"])) for row in rows}) != 1:
            conflicting.append(family)
        else:
            votes[family] = rows
    groups = defaultdict(list)
    for family, rows in votes.items():
        groups[tuple(normalize_words(rows[0]["text"]))].append(family)
    ordered = sorted(groups.items(), key=lambda pair: (-len(pair[1]), pair[0]))
    winning = ordered[0][1] if ordered else []
    accepted = len(winning) >= min_families and len(winning) > len(votes) / 2
    provenance = {
        "policy": SILVER_POLICY, "excluded_families": sorted(set(exclude_families)),
        "available_families": sorted(votes), "agreeing_families": winning if accepted else [],
        "conflicting_families": conflicting, "agreement_families": len(winning),
        "available_family_count": len(votes), "min_families": min_families,
        "confidence_kind": "observed_agreement_not_probability",
        "agreement_fraction": len(winning) / len(votes) if votes else None,
        "source_engines": sorted({r["arm"] for f in winning for r in votes[f]}) if accepted else [],
        "exclusion_reason": None if accepted else "insufficient_independent_full_utterance_agreement",
        "app_text_used_as_label": False, "t3_sent_text_used_as_label": False,
    }
    if not accepted:
        return {"id": item["id"], "label_tier": "pending_silver", "text": "",
                "target_terms": [], "provenance": provenance}
    # Pick deterministic representative maximizing independently agreed spelling.
    targets = [term for term in _terms(item)
               if sum(all(contains_term(r["text"], term) for r in votes[f]) for f in winning) >= min_families]
    candidates = [r for f in winning for r in votes[f]]
    representative = min(candidates, key=lambda r: (
        -sum(contains_term(r["text"], t) for t in targets), r["engine_family"], r["arm"]))
    targets = [term for term in targets if contains_term(representative["text"], term)]
    return {"id": item["id"], "label_tier": "silver", "text": representative["text"],
            "target_terms": targets, "provenance": provenance}


def excluded_families(row: dict) -> set[str]:
    """Derived paths must also exclude upstream source engines from their labels."""
    return set(row.get("reference_exclude_families", [])) | {row.get("engine_family", "unknown")}


def _percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    location = (len(values) - 1) * quantile
    low, high = math.floor(location), math.ceil(location)
    return values[low] + (values[high] - values[low]) * (location - low)


def _text_counts(reference: str, output: str, targets: list[str], terms: list[str]) -> dict:
    ref, hyp = normalize_words(reference), normalize_words(output)
    return {
        "target_hits": sum(contains_term(output, term) for term in targets),
        "target_count": len(targets), "word_errors": edit_distance(ref, hyp),
        "reference_words": len(ref), "silver_disagreement": ref != hyp,
        "inserted_context_terms": sum(contains_term(output, t) and not contains_term(reference, t) for t in terms),
    }


def summarize(items: list[dict], records: list[dict], *, gold: dict[str, dict] | None = None) -> tuple[dict, list[dict]]:
    """Failures remain in item/target/word denominators, scored as empty outputs.

    Silver uses per-arm leave-family-out references. Both varying-coverage and a
    common intersection are provided; different reference wording can still exist
    on the common cohort. Gold uses a single human reference for all paths.
    """
    index = _record_index(records)
    arms = sorted({arm for _, arm in index})
    by_id = {str(item["id"]): item for item in items}
    scored, coverage = [], defaultdict(set)
    for arm in arms:
        arm_rows = [r for (_, a), r in index.items() if a == arm]
        # Union dependencies across the whole arm avoids per-item selective labels.
        exclude = set().union(*(excluded_families(row) for row in arm_rows))
        for item_id, item in by_id.items():
            row = index.get((item_id, arm))
            ref = gold.get(item_id) if gold is not None else silver_reference(item, records, exclude_families=exclude)
            if not ref or ref.get("label_tier") not in {"silver", "gold"}:
                continue
            coverage[arm].add(item_id)
            ok = row is not None and row.get("status") in SUCCESS
            text = row.get("text", "") if ok else ""
            baseline = item.get("transcription_text", item.get("original_text", ""))
            counts = _text_counts(ref["text"], text, ref["target_terms"], _terms(item))
            scored.append({"id": item_id, "arm": arm, "split": item.get("split", "unknown"),
                           "language": language_stratum(item),
                           "label_tier": ref["label_tier"], "status": row.get("status", "missing") if row else "missing",
                           "counts": counts, "changed_from_app": text != baseline if ok else None,
                           "newchange_words_from_app": edit_distance(normalize_words(baseline), normalize_words(text)) if ok else None,
                           "reference_provenance": ref["provenance"]})
    common = set.intersection(*(coverage[a] for a in arms)) if arms else set()

    def aggregate(arm: str, subset: set[str] | None, split: str | None = None, language: str | None = None) -> dict:
        selected = [s for s in scored if s["arm"] == arm and (subset is None or s["id"] in subset)
                    and (split is None or s["split"] == split) and (language is None or s["language"] == language)]
        eligible_ids = {i for i, item in by_id.items() if (split is None or item.get("split", "unknown") == split)
                        and (language is None or language_stratum(item) == language)}
        saved = [r for (i, a), r in index.items() if a == arm and i in eligible_ids]
        totals = Counter()
        for s in selected:
            totals.update(s["counts"])
        success_latencies = [float(r["client_latency_ms"]) for r in saved
                             if r.get("status") in SUCCESS and isinstance(r.get("client_latency_ms"), (int, float))
                             and math.isfinite(r["client_latency_ms"]) and r["client_latency_ms"] >= 0]
        return {
            "eligible_items": len(eligible_ids), "saved_items": len(saved),
            "successes": sum(r.get("status") in SUCCESS for r in saved),
            "failures_or_missing": len(eligible_ids) - sum(r.get("status") in SUCCESS for r in saved),
            "scored_items": len(selected), "reference_excluded_items": len(eligible_ids) - len(selected),
            "scored_failures": sum(s["status"] not in SUCCESS for s in selected),
            **dict(totals),
            "term_acc": totals["target_hits"] / totals["target_count"] if totals["target_count"] else None,
            "wer": totals["word_errors"] / totals["reference_words"] if totals["reference_words"] else None,
            "changed_from_app_items": sum(s["changed_from_app"] is True for s in selected),
            "newchange_words_from_app": sum(s["newchange_words_from_app"] or 0 for s in selected),
            "all_success_changed_from_raw_items": sum(
                r.get("text", "") != by_id[str(r["id"])].get("transcription_text", by_id[str(r["id"])].get("original_text", ""))
                for r in saved if r.get("status") in SUCCESS),
            "genuine_wrong_changes": None,
            "latency_success_count": len(success_latencies),
            "client_latency_ms_p50": _percentile(success_latencies, .5),
            "client_latency_ms_p95": _percentile(success_latencies, .95),
            "latency_kinds": sorted({r.get("latency_kind", "unspecified") for r in saved}),
            "stop_to_editable_ms_p50": None, "stop_to_editable_ms_p95": None,
        }

    result = {
        "schema_version": SCHEMA_VERSION, "label_tier": "gold" if gold is not None else "silver",
        "reference_policy": "completed_user_review_only" if gold is not None else SILVER_POLICY,
        "genuine_wrong_changes": None, "genuine_wrong_note": "Semantic edit adjudication is not inferred from transcript differences.",
        "common_reference_items": len(common),
        "limitations": ["Silver is unsupervised engine agreement, not transcript truth.",
                        "Silver coverage and wording can differ by excluded source family, including on the common cohort.",
                        "TermAcc measures only prior-context terms independently supported with literal case-sensitive spelling.",
                        "Failures/missing outputs retain denominators wherever a reference exists.",
                        "Client ASR batch timing is not end-to-end Stop-to-editable latency."],
        "language_detection": "manifest language flag or unchecked-app-text function-word heuristic; not human language gold; all ASR autodetects",
        "cohort": {"items": len(items), "language": dict(Counter(language_stratum(i) for i in items)),
                   "context_bearing_items": sum(bool(i.get("has_prior_context")) for i in items)},
        "arms": {arm: {"all_references": aggregate(arm, None), "common_references": aggregate(arm, common),
                       "language_strata": {lang: aggregate(arm, None, language=lang) for lang in ("en", "nl", "mixed", "unknown")},
                       "splits": {split: aggregate(arm, None, split) for split in sorted({i.get("split", "unknown") for i in items})}}
                 for arm in arms},
    }
    return result, scored


def silver_gold_agreement(items: list[dict], records: list[dict], gold: dict[str, dict]) -> dict:
    """Audit frozen unsupervised agreement against future completed user answers."""
    comparisons = []
    for item in items:
        user = gold.get(str(item["id"]))
        silver = silver_reference(item, records)
        if user is None or silver["label_tier"] != "silver":
            continue
        counts = _text_counts(user["text"], silver["text"], user["target_terms"], _terms(item))
        comparisons.append({"language": language_stratum(item), **counts})

    def group(language=None):
        rows = [r for r in comparisons if language is None or r["language"] == language]
        totals = Counter()
        for row in rows:
            totals.update({k: v for k, v in row.items() if k != "language"})
        return {"compared_items": len(rows), "normalized_exact_items": sum(not r["silver_disagreement"] for r in rows),
                "word_errors": totals["word_errors"], "reference_words": totals["reference_words"],
                "wer": totals["word_errors"] / totals["reference_words"] if totals["reference_words"] else None,
                "target_hits": totals["target_hits"], "target_count": totals["target_count"],
                "term_acc": totals["target_hits"] / totals["target_count"] if totals["target_count"] else None}
    return {"completed_gold_items": len(gold), "silver_policy": SILVER_POLICY, "overall": group(),
            "language_strata": {lang: group(lang) for lang in ("en", "nl", "mixed", "unknown")}}


def gold_references(pack: dict, reviews: dict, items: list[dict]) -> dict[str, dict]:
    """Drafts/accept decisions alone are not transcript gold."""
    if pack.get("schema_version") != 1 or reviews.get("schema_version") != 1:
        raise ValueError("unsupported review schema")
    if not pack.get("pack_id") or reviews.get("pack_id") != pack["pack_id"]:
        raise ValueError("review pack identity mismatch")
    by_id = {str(item["id"]): item for item in items}
    result = {}
    for clip in pack.get("clips", []):
        clip_id = str(clip["id"])
        review = reviews.get("reviews", {}).get(clip_id, {})
        text = review.get("actual_said", "")
        if review.get("completed") is not True or not isinstance(text, str) or not text.strip():
            continue
        item = by_id.get(clip_id, {})
        terms = [t for t in _terms(item) if contains_term(text, t)]
        result[clip_id] = {"id": clip_id, "label_tier": "gold", "text": text.strip(),
                           "target_terms": terms, "provenance": {"kind": "explicit_completed_review_pack",
                           "pack_id": pack["pack_id"], "revision": reviews.get("revision"), "clip_id": clip_id}}
    return result


def select_items(items: list[dict], *, dev_count: int = 12, test_count: int = 24,
                 max_duration_s: float = 45, seed: str = "sprint3-bakeoff-v1") -> list[dict]:
    """Select without reading app text or labels; retain R's date split unchanged."""
    if len({str(i["id"]) for i in items}) != len(items):
        raise ValueError("duplicate manifest IDs")
    dates = {split: {i.get("date") for i in items if i.get("split") == split and i.get("date")}
             for split in ("dev", "test")}
    if dates["dev"] & dates["test"]:
        raise ValueError("dev/test recording dates overlap")
    if dates["dev"] and dates["test"] and max(dates["dev"]) >= min(dates["test"]):
        raise ValueError("test must hold out later recording dates")
    selected = []
    for split, count in (("dev", dev_count), ("test", test_count)):
        pool = [i for i in items if i.get("split") == split and i.get("audio")
                and 0 < float(i.get("duration_s") or 0) <= max_duration_s]
        pool.sort(key=lambda i: digest([seed, str(i["id"])]))
        controls = [i for i in pool if i.get("control_candidate") is True]
        chosen = controls[:max(1, count // 4)] if count else []
        chosen_ids = {str(i["id"]) for i in chosen}
        chosen += [i for i in pool if str(i["id"]) not in chosen_ids][:max(0, count - len(chosen))]
        selected.extend(chosen[:count])
    return selected


def validate_arms(arms: list[dict]) -> None:
    if not arms or len({a["name"] for a in arms}) != len(arms):
        raise ValueError("arms require unique names")
    for arm in arms:
        if arm.get("transport") not in {"openrouter", "whisper"}:
            raise ValueError("only OpenRouter cloud and local Whisper transports are permitted")
        if not arm.get("family") or arm["family"] in {"app", "unknown"}:
            raise ValueError("explicit independent engine family required")
        if arm.get("reference_vote") and arm.get("hints") is not False:
            raise ValueError("only unhinted source engines may generate silver references")
        if not isinstance(arm.get("options", {}), dict):
            raise ValueError("invalid engine options")
        if arm.get("options", {}).get("language") is not None:
            raise ValueError("the multilingual bakeoff requires language autodetection")
        # Do not permit arbitrary constructor kwargs that replace spend tags/caps.
        allowed = {"endpoint", "language", "max_keyterms", "max_context_chars", "max_audio_seconds",
                   "timeout_s", "max_tokens", "hint_policy", "device", "compute_type"}
        if set(arm.get("options", {})) - allowed:
            raise ValueError("unsupported engine option")


def load_item_context(item: dict, corpus_root: Path):
    from contextvoice.types import ContextBundle, Term
    context_id = item.get("context_id")
    if not context_id:
        return ContextBundle()
    target = private_path(corpus_root / "contexts" / f"{context_id}.json")
    if not target.is_relative_to(corpus_root.resolve()):
        raise ValueError("context path escapes corpus")
    payload = json.loads(target.read_text(encoding="utf-8-sig"))
    terms = [Term(**{k: v for k, v in term.items() if k in Term.__dataclass_fields__})
             for term in payload.get("terms", [])]
    return ContextBundle(terms=terms, summary=payload.get("summary", ""), snippets=payload.get("snippets", []))


def make_engine(arm: dict):
    if arm["transport"] == "openrouter":
        from contextvoice.asr.openrouter_transcribe import OpenRouterTranscribeEngine, HintPolicy
        options = {"language": None, **arm.get("options", {})}
        if isinstance(options.get("hint_policy"), dict):
            options["hint_policy"] = HintPolicy(**options["hint_policy"])
        return OpenRouterTranscribeEngine(model=arm["model"], tag=TAG, budget_usd=MAX_BUDGET_USD,
                                         allow_cloud=True, hints=arm.get("hints", False), **options)
    from contextvoice.asr.whisper import WhisperEngine
    return WhisperEngine(model=arm.get("model", "large-v3-turbo"), language=None, **{
        k: v for k, v in arm.get("options", {}).items() if k != "language"})


def run_arms(items: list[dict], arms: list[dict], corpus_root: Path, output: Path, *,
             allow_cloud: bool = False, engine_factory: Callable = make_engine) -> dict:
    """Resume append-only saved calls. No automatic retries and no raw exceptions."""
    from contextvoice.types import as_mono16k
    from contextvoice.util import gpu_lock
    from contextlib import nullcontext, ExitStack
    import soundfile as sf

    validate_arms(arms)
    if any(a["transport"] == "openrouter" for a in arms) and not allow_cloud:
        raise ValueError("cloud ASR requires --allow-cloud")
    corpus_root, output = private_path(corpus_root), private_path(output)
    output.mkdir(parents=True, exist_ok=True)
    records_path = output / "records.jsonl"
    saved = read_jsonl(records_path) if records_path.exists() else []
    index = _record_index(saved)

    def append(row):
        with records_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        index[(str(row["id"]), row["arm"])] = row

    for item in items:
        baselines = {"app-original": item.get("transcription_text", item.get("original_text", ""))}
        if isinstance(item.get("post_processed_text"), str) and item["post_processed_text"].strip():
            baselines["app-post-processed"] = item["post_processed_text"]
        for arm_name, text in baselines.items():
            if (str(item["id"]), arm_name) in index:
                continue
            append({"id": item["id"], "arm": arm_name, "split": item["split"],
                    "engine_family": "app", "reference_exclude_families": [],
                    "text": text, "status": "ok", "hints": False, "language": language_stratum(item),
                    "reference_vote": False, "latency_kind": "not_measured", "client_latency_ms": None})
    for arm in arms:
        pending = [item for item in items if (str(item["id"]), arm["name"]) not in index]
        if not pending:
            continue
        # GPU lock covers model creation, warm-up and every use; release afterward.
        with ExitStack() as stack:
            stack.enter_context(gpu_lock() if arm["transport"] == "whisper" else nullcontext())
            engine, init_error = None, None
            try:
                engine = engine_factory(arm)
                if arm["transport"] == "whisper" and hasattr(engine, "session"):
                    stack.enter_context(engine.session())
                    import numpy as np
                    engine.transcribe(np.zeros(16000, dtype=np.float32), None)
            except Exception as exc:
                engine = None
                init_error = type(exc).__name__
            for item in pending:
                row = {"id": item["id"], "arm": arm["name"], "engine_family": arm["family"],
                       "reference_exclude_families": [arm["family"]], "split": item["split"],
                       "model": arm.get("model", "local-whisper"), "hints": arm.get("hints", False),
                       "language": language_stratum(item), "language_mode": "autodetect",
                       "reference_vote": arm.get("reference_vote", False), "text": "", "status": "failed",
                       "latency_kind": "batch_upload_to_text" if arm["transport"] == "openrouter" else "local_asr_component",
                       "streaming": "not_measured", "client_latency_ms": None, "created_at": utc_now()}
                started = None
                try:
                    if engine is None:
                        row.update(status="skipped", error_kind=init_error)
                    elif arm.get("hints") and not item.get("has_prior_context"):
                        row.update(status="skipped", error_kind="NoPriorContext")
                    else:
                        audio_path = private_path(corpus_root / item["audio"])
                        audio, rate = sf.read(audio_path, dtype="float32", always_2d=False)
                        audio = as_mono16k(audio, rate)
                        context = load_item_context(item, corpus_root) if arm.get("hints") else None
                        started = time.perf_counter()
                        transcript = engine.transcribe(audio, context)
                        row["client_latency_ms"] = (time.perf_counter() - started) * 1000
                        if not isinstance(transcript.text, str) or not transcript.text.strip():
                            row["error_kind"] = "EmptyOutput"
                        else:
                            row.update(text=transcript.text.strip(), status="ok")
                            metadata = getattr(transcript, "metadata", {})
                            # Only allow aggregate metadata: arbitrary provider objects may echo inputs.
                            row["metadata"] = {key: metadata[key] for key in (
                                "endpoint", "provider", "service_tier", "cost_usd", "request_latency_ms",
                                "hints_supported", "hints_applied", "hint_status", "streaming_supported")
                                if isinstance(metadata, dict) and key in metadata
                                and isinstance(metadata[key], (str, int, float, bool, type(None)))}
                except Exception as exc:
                    row["error_kind"] = type(exc).__name__  # never str(exc), response or traceback
                    if started is not None:
                        row["client_latency_ms"] = (time.perf_counter() - started) * 1000
                append(row)
            if engine is not None and hasattr(engine, "close"):
                engine.close()
            del engine
    return {"records": len(index), "successes": sum(r["status"] in SUCCESS for r in index.values()),
            "failures_or_skips": sum(r["status"] not in SUCCESS for r in index.values())}
