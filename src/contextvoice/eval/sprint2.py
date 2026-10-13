"""Small paired speech evaluations: one heard hypothesis, multiple product policies.

Resolver calls require an explicitly injected policy. References are scoring-only.
GPU lifetime is limited to short ASR sessions; context processing happens afterward.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from uuid import uuid4

from contextvoice.types import ContextBundle, RichTranscript, Transcript, WordHyp

from .manifest import load_context, strict_json
from .metrics import contains_term, score_text
from .runner import _stats, load_audio

HYPOTHESIS_SCHEMA = "contextvoice.sprint2.hypothesis.v1"
RESULT_SCHEMA = "contextvoice.sprint2.result.v1"


@dataclass(frozen=True)
class PolicyOutput:
    text: str
    metadata: dict = field(default_factory=dict)


class ResolverDeadline(RuntimeError):
    """Paid call not admitted before the experiment's soft deadline."""


def choice_resolver(model, *, limits, controls, mode="fusion", min_similarity=.60,
                    deadline=None):
    """Inject the existing candidate-only resolver; no reference or target access.

    Fusion mode consumes supplied alternatives (e.g. heard-first repair.suggest).
    Lexical mode uses the existing context-only character shortlist. All models
    share one caller-supplied Limits object/tag; chat and spend guard stay in core.
    """
    def policy(rich, context):
        base = rich.base.text if rich.base is not None else "".join(s.heard for s in rich.spans)
        if mode == "lexical":
            evidence = controls.lexical_rich(base, context, config=controls.LexicalConfig(
                min_similarity=min_similarity))
        else:
            spans, ranges, support = [], [], []
            cursor = 0
            for span in rich.spans:
                start = base.find(span.heard, cursor)
                if start < 0:
                    raise ValueError("proposal spans must anchor in raw text")
                cursor = start + len(span.heard)
                if span.heard.strip() and any(c.text != span.heard for c in span.candidates):
                    spans.append(span)
                    ranges.append((start, cursor))
                    support.append(["heard_asr" if c.text == span.heard else
                                    "context_candidate_heuristic_no_acoustic_evidence"
                                    for c in span.candidates])
            evidence = controls.LexicalRich(
                RichTranscript(spans=spans, base=Transcript(base)), ranges, support,
                controls.LexicalConfig())
        if evidence.rich.spans and deadline is not None and time.monotonic() >= deadline:
            raise ResolverDeadline("experiment deadline reached before paid call")
        result = controls.resolve_choices(
            evidence, context, model, limits=limits, structured=True,
            reasoning={"effort": "low", "exclude": True}, temperature=None)
        return PolicyOutput(result.text, {
            "resolver_status": result.status, "candidate_slots": len(evidence.rich.spans),
            "llm_calls": int(result.status != "no_choices_no_call"),
            "cost_usd": result.cost_usd, "client_latency_ms": result.latency_ms,
            "choices": result.choices, "guarded_choices": result.guarded_choices,
            "model": model, "returned_model": result.returned_model,
            "candidate_evidence": "heuristic context/text candidates, no recognized acoustic phones",
        })
    return policy


def read_jsonl(path):
    return [strict_json(line) for line in Path(path).read_text(encoding="utf-8-sig").split("\n")
            if line.strip()]


def write_jsonl_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


def audio_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def failure(error):
    # Store type only: arbitrary backend exception strings can contain credentials.
    result = {"type": type(error).__name__}
    safe_reasons = {
        "LLM provider did not complete output; partial output discarded": "provider_output_incomplete",
        "LLM provider failed during generation; partial output discarded": "provider_generation_failed",
        "LLM provider returned unsupported non-text content": "provider_nontext_output",
    }
    if type(error) is RuntimeError and str(error) in safe_reasons:
        result["reason"] = safe_reasons[str(error)]
    return result


def hypothesis_row(dataset, utterance, backend):
    return {
        "schema": HYPOTHESIS_SCHEMA, "dataset": dataset, "id": utterance.id,
        "backend": backend, "reference": utterance.text, "ref": utterance.text,
        "context_id": utterance.context_id, "target_terms": list(utterance.target_terms),
        "speaker": utterance.speaker, "source": utterance.source, "split": utterance.split,
        "audio": str(utterance.audio_path), "status": "error", "heard_text": None,
        "transcript": None, "audio_sha256": None, "audio_duration_s": utterance.duration_s,
        "timings_ms": {}, "error": None,
        "latency_scope": "fresh retained-session ASR + audio load; excludes model load/GPU wait",
    }


def infer_hypotheses(dataset, utterances, backend, engine, *, batch_size=8,
                     session_seconds=120, audio_loader=load_audio, on_row=None,
                     asr_contexts=None):
    """Yield portable rows; release the engine before yielding/postprocessing.

    engine.session() acquires the shared gpu_lock and releases VRAM on exit.
    Limits are checked between calls; a single model load/utterance can overrun.
    Load audio before acquiring the lock, never fuse/score while holding it.
    Optional prebuilt asr_contexts maps IDs to frozen bundles for a separately
    named hinted backend. The default remains unhinted; never build/rank here.
    """
    if batch_size < 1 or not math.isfinite(session_seconds) or session_seconds <= 0:
        raise ValueError("batch_size/session_seconds must be positive")
    utterances = list(utterances)
    position = 0
    while position < len(utterances):
        prepared = []
        for utterance in utterances[position:position + batch_size]:
            row = hypothesis_row(dataset, utterance, backend)
            context = (asr_contexts or {}).get(utterance.id)
            row["asr_context"] = "provided" if context is not None else "none"
            if context is not None:
                row["asr_context_bundle"] = asdict(context)
            start = time.perf_counter()
            try:
                row["audio_sha256"] = audio_hash(utterance.audio_path)
                audio, duration = audio_loader(utterance.audio_path)
                row["audio_duration_s"] = duration
                row["timings_ms"]["audio_load"] = (time.perf_counter() - start) * 1000
                prepared.append((row, audio))
            except Exception as error:  # noqa: BLE001 - preserve every attempted outcome
                row["error"] = failure(error)
                prepared.append((row, None))
        completed = []
        consumed = 0
        cuda = getattr(engine, "effective_device", None) == "cuda"
        if cuda:
            from contextvoice.util import gpu_lock
            guard = gpu_lock(timeout=engine.lock_timeout)
        else:
            guard = nullcontext()
        wait_start = time.perf_counter()
        session_info = {"id": f"{dataset}/{backend}/{uuid4().hex[:12]}", "gpu_wait_ms": None,
                        "model_load_ms": None, "scope": "shared session, repeated on each row"}
        if any(audio is not None for _, audio in prepared):
            try:
                with guard:
                    admitted = time.perf_counter()
                    session_info["gpu_wait_ms"] = (admitted - wait_start) * 1000 if cuda else None
                    with engine.session():
                        session_start = time.perf_counter()
                        session_info["model_load_ms"] = (session_start - admitted) * 1000
                        for row, audio in prepared:
                            if consumed and time.perf_counter() - session_start >= session_seconds:
                                break
                            if audio is not None:
                                start = time.perf_counter()
                                try:
                                    context = (asr_contexts or {}).get(row["id"])
                                    transcript = engine.transcribe(audio, context)
                                    if not isinstance(transcript, Transcript):
                                        raise TypeError("ASR must return Transcript")
                                    if not isinstance(transcript.text, str):
                                        raise TypeError("ASR text must be str")
                                    row.update(status="ok", heard_text=transcript.text,
                                               transcript=asdict(transcript))
                                    if context is not None:
                                        diagnostics = getattr(engine, "hint_diagnostics", None)
                                        if diagnostics is not None:
                                            row["hint_diagnostics"] = deepcopy(diagnostics)
                                except Exception as error:  # noqa: BLE001 - keep ASR failures
                                    row["error"] = failure(error)
                                row["timings_ms"]["asr"] = (time.perf_counter() - start) * 1000
                            completed.append(row)
                            consumed += 1
            except Exception as error:  # noqa: BLE001 - preserve every attempted outcome
                if cuda and session_info["gpu_wait_ms"] is None:
                    session_info["gpu_wait_ms"] = (time.perf_counter() - wait_start) * 1000
                for row, _ in prepared[consumed:]:
                    row["error"] = failure(error)
                    completed.append(row)
                    consumed += 1
        else:
            completed = [row for row, _ in prepared]
            consumed = len(prepared)
        position += consumed
        for row in completed:
            row["session"] = dict(session_info)
            if on_row is not None:
                on_row(row)
            yield row


def index_hypotheses(rows):
    indexed = {}
    for row in rows:
        key = (row["dataset"], row["id"], row["backend"])
        if key in indexed:
            raise ValueError(f"duplicate hypothesis key: {key}")
        if row.get("status") not in {"ok", "error"}:
            raise ValueError("hypothesis status must be ok/error")
        if row["status"] == "ok" and not isinstance(row.get("heard_text"), str):
            raise ValueError("successful hypothesis needs heard_text")
        indexed[key] = row
    return indexed


def restored_transcript(row):
    data = row.get("transcript")
    if data is None:
        return Transcript(row["heard_text"], engine=row["backend"])
    if data["text"] != row["heard_text"]:
        raise ValueError("transcript text differs from heard_text")
    return Transcript(**{**data, "words": [WordHyp(**word) for word in data.get("words", [])]})


def context_views(utterance, directories, *, ranker=None, query=None, top_k=64):
    """Load independently supplied bundles; return errors instead of empty fallbacks."""
    views, errors = {}, {}
    for name, directory in directories.items():
        try:
            if utterance.context_id is None:
                views[name] = ContextBundle()
            else:
                path = (utterance.context_path if directory is None else
                        Path(directory) / f"{utterance.context_id}.json")
                views[name] = load_context(path)
        except Exception as error:  # noqa: BLE001 - preserve every attempted outcome
            errors[name] = failure(error)
    if ranker is not None:
        try:
            context = views.get("live", views.get("production"))
            if context is None:
                context = next(iter(views.values()))
            # Summary/snippets are independent context, never the scored reference.
            independent_query = query if query is not None else "\n".join(
                [context.summary, *context.snippets]).strip()
            if not independent_query:
                raise ValueError("ranking requires an independent context query")
            ranked = ranker(context, independent_query, top_k=top_k)
            if not isinstance(ranked, ContextBundle):
                raise TypeError("rank_context must return ContextBundle")
            views["ranked"] = ranked
        except Exception as error:  # noqa: BLE001 - preserve every attempted outcome
            errors["ranked"] = failure(error)
    return views, errors


def _output_text(value):
    if isinstance(value, PolicyOutput):
        if not isinstance(value.text, str):
            raise TypeError("PolicyOutput.text must be str")
        return value.text
    if isinstance(value, str):
        return value
    if isinstance(value, RichTranscript):
        return value.plain()
    raise TypeError("policy adapter must return str or RichTranscript")


def evaluate_pair(dataset, utterance, backend, hypothesis, views, context_errors=None,
                  *, decision=None, replay=False, fusion=None, fa_inventory=None,
                  fa_inventory_error=None):
    """Every requested cell is emitted, including missing ASR/context/policy failures."""
    if fusion is None:
        from contextvoice.fusion import fuse_no_phones
        fusion = fuse_no_phones
    context_errors = context_errors or {}
    decisions = {"on": decision} if callable(decision) else dict(decision or {})
    if any(not name or name == "off" or not callable(fn) for name, fn in decisions.items()):
        raise ValueError("decision variants need non-off names and callable adapters")
    inventory = (sorted(set(fa_inventory)) if fa_inventory is not None else
                 sorted({term.text for ctx in views.values() for term in ctx.terms}))
    inventory_complete = (fa_inventory_error is None if fa_inventory is not None else
                          not context_errors)
    settings = [("raw", "off")]
    for name in dict.fromkeys([*views, *context_errors]):
        settings.append((name, "off"))
        settings.extend((name, variant) for variant in decisions)
    actual_hash = None
    replay_error = None
    if replay and hypothesis is not None and hypothesis.get("audio_sha256"):
        try:
            actual_hash = audio_hash(utterance.audio_path)
            if actual_hash != hypothesis["audio_sha256"]:
                raise ValueError("saved hypothesis audio changed")
        except Exception as error:  # noqa: BLE001 - preserve every attempted outcome
            replay_error = failure(error)
    if hypothesis is not None and hypothesis.get("reference", utterance.text) != utterance.text:
        replay_error = {"type": "ReferenceMismatch"}
    for name, decision_mode in settings:
        start = time.perf_counter()
        status, text, error = "ok", "", None
        proposed_spans = 0
        policy_metadata = {}
        heard = None if hypothesis is None else hypothesis.get("heard_text")
        if hypothesis is None:
            status, error = "error", {"type": "MissingHypothesis"}
        elif hypothesis["status"] != "ok":
            status, error = "error", hypothesis.get("error") or {"type": "ASRFailure"}
        elif replay_error:
            status, error = "error", replay_error
        elif name in context_errors:
            status, error = "error", context_errors[name]
        else:
            try:
                if name == "raw":
                    text = heard
                else:
                    # Independent object per policy: decision cannot mutate off results.
                    context = deepcopy(views[name])
                    rich = fusion(restored_transcript(hypothesis), context)
                    proposed_spans = sum(any(candidate.text != span.heard
                                             for candidate in span.candidates)
                                         for span in rich.spans)
                    output = decisions[decision_mode](rich, context) if decision_mode != "off" else rich
                    text = _output_text(output)
                    if isinstance(output, PolicyOutput):
                        policy_metadata = dict(output.metadata)
                        proposed_spans = policy_metadata.get("candidate_slots", proposed_spans)
            except Exception as exc:  # noqa: BLE001 - policy failures stay in denominators
                status, text, error = "error", "", failure(exc)
        processing_ms = (time.perf_counter() - start) * 1000
        metrics = score_text(utterance.text, text, utterance.target_terms, inventory).to_dict()
        if status != "ok" or not inventory_complete:
            metrics["term_fa"] = None
            metrics["false_terms"] = None
        source_ms = (hypothesis or {}).get("timings_ms", {})
        fresh_ms = None
        if not replay and status == "ok" and "asr" in source_ms:
            fresh_ms = source_ms["asr"] + source_ms.get("audio_load", 0) + processing_ms
        yield {
            "schema": RESULT_SCHEMA, "dataset": dataset, "id": utterance.id,
            "backend": backend, "context": name, "decision": decision_mode,
            "status": status, "error": error, "reference": utterance.text,
            "target_terms": list(utterance.target_terms), "speaker": utterance.speaker,
            "source": utterance.source, "split": utterance.split,
            "cohort": (hypothesis or {}).get("cohort") or "unspecified",
            "context_id": utterance.context_id, "heard_text": heard, "text": text,
            "proposed_spans": proposed_spans,
            "policy_metadata": policy_metadata,
            "context_terms": inventory, "inventory_complete": inventory_complete,
            "fa_inventory_scope": "fixed supplied inventory" if fa_inventory is not None else
                "union of compared context views",
            "active_context_terms": [t.text for t in views[name].terms] if name in views else [],
            "target_coverage": (sum(t in {term.text for term in views[name].terms}
                                    for t in utterance.target_terms) if name in views else None),
            "metrics": metrics, "audio_sha256": actual_hash or
                (hypothesis or {}).get("audio_sha256"),
            "audio_duration_s": (hypothesis or {}).get("audio_duration_s",
                (hypothesis or {}).get("duration_s", utterance.duration_s)),
            "timings_ms": {"processing": processing_ms, "fresh_composed": fresh_ms},
            "saved_asr_timings_ms": source_ms,
            "session": (hypothesis or {}).get("session"),
            "latency_scope": ("CPU policy replay only; saved ASR excluded" if replay else
                              "warm ASR + audio load + policy; excludes model load/GPU wait/context preparation"),
        }


def _metric_totals(rows):
    hits = sum(r["metrics"]["target_hits"] for r in rows)
    targets = sum(r["metrics"]["target_count"] for r in rows)
    errors = sum(r["metrics"]["word_errors"] for r in rows)
    words = sum(r["metrics"]["reference_words"] for r in rows)
    known_fa = [r for r in rows if r["metrics"]["term_fa"] is not None]
    fa = sum(r["metrics"]["term_fa"] for r in known_fa)
    return {"target_hits": hits, "target_count": targets,
            "term_acc": hits / targets if targets else None,
            "word_errors": errors, "reference_words": words,
            "wer_micro": errors / words if words else None,
            "term_fa_total_observed": fa, "term_fa_scored_rows": len(known_fa),
            "term_fa_unknown_rows": len(rows) - len(known_fa),
            "term_fa_per_utterance": fa / len(known_fa) if known_fa else None}


def summarize(rows):
    groups = defaultdict(list)
    identities = set()
    baseline = {}
    for row in rows:
        key = tuple(row[k] for k in ("dataset", "backend", "context", "decision")) + (
            row["split"] or "unknown", row.get("cohort") or "unspecified")
        identity = (*key, row["id"])
        if identity in identities:
            raise ValueError(f"duplicate paired result: {identity}")
        identities.add(identity)
        groups[key].append(row)
        if key[2:4] == ("raw", "off"):
            baseline[(row["dataset"], row["backend"], row["id"])] = row
    result = []
    for key, items in sorted(groups.items()):
        successful = [r for r in items if r["status"] == "ok"]
        scopes = sorted({r["latency_scope"] for r in items})
        sessions = {r["session"]["id"]: r["session"] for r in items
                    if isinstance(r.get("session"), dict) and r["session"].get("id")}
        paired = [(baseline.get((r["dataset"], r["backend"], r["id"])), r)
                  for r in successful]
        paired = [(base, row) for base, row in paired if base and base["status"] == "ok"]
        gains = losses = added_fa = removed_fa = word_delta = 0
        fa_pairs = 0
        for base, row in paired:
            for term in row["target_terms"]:
                before, after = contains_term(base["text"], term), contains_term(row["text"], term)
                gains += int(after and not before)
                losses += int(before and not after)
            word_delta += row["metrics"]["word_errors"] - base["metrics"]["word_errors"]
            if row["metrics"]["false_terms"] is not None and base["metrics"]["false_terms"] is not None:
                before, after = set(base["metrics"]["false_terms"]), set(row["metrics"]["false_terms"])
                added_fa += len(after - before)
                removed_fa += len(before - after)
                fa_pairs += 1
        result.append({
            **dict(zip(("dataset", "backend", "context", "decision", "split", "cohort"),
                       key, strict=True)),
            "attempted": len(items), "successful": len(successful),
            "failed": len(items) - len(successful), "full_denominator": _metric_totals(items),
            "proposed_spans": sum(r.get("proposed_spans", 0) for r in successful),
            "policy_status_counts": dict(Counter(r.get("policy_metadata", {}).get(
                "resolver_status", "not a resolver") for r in items)),
            "llm_calls": sum(r.get("policy_metadata", {}).get("llm_calls", 0) for r in items),
            "successful_only": _metric_totals(successful),
            "acoustic_wer_micro_successful": _metric_totals(successful)["wer_micro"],
            "gpu_session_ms": {stage: _stats([s[stage] for s in sessions.values()
                                              if s.get(stage) is not None])
                               for stage in ("gpu_wait_ms", "model_load_ms")},
            "failure_policy": "zero target hits; empty-hypothesis deletion WER; FA unknown",
            "scope": {"split_counts": dict(Counter(r["split"] or "unknown" for r in items)),
                      "source_counts": dict(Counter(r["source"] or "unknown" for r in items)),
                      "speakers": sorted({r["speaker"] for r in items if r["speaker"]})},
            "paired_vs_raw": {"successful_pairs": len(paired), "target_gains": gains,
                              "target_losses": losses, "word_errors_delta": word_delta,
                              "fa_scored_pairs": fa_pairs, "new_false_terms": added_fa,
                              "removed_false_terms": removed_fa},
            "target_coverage": sum(r["target_coverage"] or 0 for r in items)
                if all(r["target_coverage"] is not None for r in items) else None,
            "latency_scope": scopes,
            "latency_ms": {stage: _stats([r["timings_ms"][stage] for r in successful
                                           if r["timings_ms"].get(stage) is not None])
                           for stage in ("processing", "fresh_composed")},
            "saved_asr_ms": _stats([r["saved_asr_timings_ms"]["asr"] for r in successful
                                    if "asr" in r["saved_asr_timings_ms"]]),
        })
    return {"schema": "contextvoice.sprint2.summary.v1", "groups": result,
            "spend_usd": 0, "comparison": "paired policies share unprompted raw ASR",
            "spend_scope": "this evaluator only; imported cloud hypotheses have separate producer cost",
            "timing_note": "composed warm request; not fresh HTTP E2E; no context collection/load/wait"}

