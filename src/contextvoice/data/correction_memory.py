"""Translate explicit review actions / completed R pack answers into memory.

No T3 sent messages, edit logs, app baselines or silver labels are ingested as
truth. Original app text is only the *heard* side of an explicitly reviewed edit.
"""

from __future__ import annotations

import hashlib
from difflib import SequenceMatcher
from typing import Mapping

from contextvoice.context.personal_memory import PersonalMemory, ReviewAction, timestamp


def _id(*parts: str) -> str:
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()


def correction_pairs(heard: str, intended: str) -> list[tuple[str, str]]:
    """Bounded replacement spans from a user-approved answer, never sent diffs.

    Pure insertion/deletion has no heard->term mapping, so is not learned.
    Long rewrites are skipped rather than turning prose into a lexicon entry.
    """
    left, right = heard.split(), intended.split()
    pairs = []
    for op, a, b, c, d in SequenceMatcher(None, left, right, autojunk=False).get_opcodes():
        if op != "replace" or max(b - a, d - c) > 8:
            continue
        old, new = " ".join(left[a:b]), " ".join(right[c:d])
        # Sentence punctuation is not part of the spelling evidence.
        old, new = old.strip(".,;:!?\"“”"), new.strip(".,;:!?\"“”")
        if old and new and old != new and max(len(old), len(new)) <= 512:
            pairs.append((old, new))
    return list(dict.fromkeys(pairs))


def ingest_review_pack(
    memory: PersonalMemory, pack: Mapping, reviews: Mapping,
) -> dict[str, int]:
    """Ingest R's pack.json + reviews.json v1, returning aggregate counts only.

    Only current accept/reject decisions and completed, nonblank actual_said
    answers qualify. Drafts/clear revoke earlier snapshot evidence. A completed
    answer supersedes positive variant decisions for that clip. Active explicit
    rejects continue to suppress suggestions conservatively.
    """
    if pack.get("schema_version") != 1 or reviews.get("schema_version") != 1:
        raise ValueError("unsupported review schema")
    pack_id = pack.get("pack_id")
    if not isinstance(pack_id, str) or not pack_id or reviews.get("pack_id") != pack_id:
        raise ValueError("review pack identity mismatch")
    revision = reviews.get("revision")
    states = reviews.get("reviews")
    clips = pack.get("clips")
    if not isinstance(states, Mapping) or not isinstance(clips, list):
        raise ValueError("invalid review snapshot")
    # A fresh empty export may have no update time; pack creation is sufficient
    # only when there are no actual decisions. Populated snapshots require time.
    updated_at = reviews.get("updated_at") or pack.get("created_at")
    now = timestamp(updated_at)
    events = reviews.get("events", [])
    if not isinstance(events, list):
        raise ValueError("invalid review event history")
    times: dict[tuple[str, str, str | None], str] = {}
    for event in events:
        if not isinstance(event, Mapping):
            raise ValueError("invalid review event history")
        clip_id, action = event.get("clip_id"), event.get("action")
        if action not in {"accept", "reject", "clear", "actual_said", "complete"}:
            continue
        at = timestamp(event.get("at"))
        if at > now:
            raise ValueError("review event is newer than snapshot")
        key = (clip_id, action, event.get("variant_id"))
        times[key] = max(times.get(key, at), at)
    actions = []
    gold_clips = accepted_clips = rejected_clips = 0
    seen_clips = set()
    for clip in clips:
        clip_id = clip.get("id")
        if not isinstance(clip_id, str) or clip_id in seen_clips:
            raise ValueError("invalid or duplicate review clip")
        seen_clips.add(clip_id)
        state = states.get(clip_id, {})
        if not isinstance(state, Mapping):
            raise ValueError("invalid clip review")
        heard = clip.get("original_text")
        if not isinstance(heard, str):
            raise ValueError("review clip has no heard text")
        context = clip.get("metadata", {}).get("memory_context", {})
        if not isinstance(context, Mapping):
            raise ValueError("invalid memory context")
        decisions = state.get("decisions", {})
        if not isinstance(decisions, Mapping):
            raise ValueError("invalid review decisions")
        variants = {v["id"]: v["text"] for v in clip.get("variants", [])}
        if set(decisions) - set(variants):
            raise ValueError("review refers to an unknown variant")
        actual = state.get("actual_said", "")
        if not isinstance(actual, str) or type(state.get("completed", False)) is not bool:
            raise ValueError("invalid gold completion state")
        gold = state.get("completed", False) and bool(actual.strip())
        # One clip contributes at most one vote for a particular heard->term.
        pairs: dict[tuple[str, str], tuple[str, str]] = {}
        for variant_id, decision in decisions.items():
            if decision not in {"accept", "reject", "clear"}:
                raise ValueError("unsupported explicit review decision")
            if decision == "clear" or (gold and decision == "accept"):
                continue
            if not isinstance(variants[variant_id], str):
                raise ValueError("invalid review variant")
            at = times.get((clip_id, decision, variant_id), now)
            for pair in correction_pairs(heard, variants[variant_id]):
                previous = pairs.get(pair)
                if previous is None or decision == "reject":
                    pairs[pair] = (decision, at)
        if gold:
            gold_clips += 1
            # Completion and latest answer edit must BOTH precede evaluation.
            at = max(times.get((clip_id, "complete", None), now), times.get((clip_id, "actual_said", None), now))
            for pair in correction_pairs(heard, actual):
                if pairs.get(pair, (None,))[0] != "reject":
                    pairs[pair] = ("accept", at)
        accepted_clips += any(value[0] == "accept" for value in pairs.values())
        rejected_clips += any(value[0] == "reject" for value in pairs.values())
        for (old, new), (decision, at) in pairs.items():
            slot = _id(clip_id, old, new)
            actions.append(ReviewAction(
                event_id=_id(pack_id, str(revision), slot, decision),
                review_id=slot, source="review_pack", action=decision,
                heard=old, intended=new, reviewed_at=at, context=context,
            ))
    if set(states) - seen_clips:
        raise ValueError("review contains unknown clips")
    result = memory.sync_review_pack(pack_id, revision, now, actions)
    return {**result, "gold_clips": gold_clips, "accepted_clips": accepted_clips, "rejected_clips": rejected_clips}
