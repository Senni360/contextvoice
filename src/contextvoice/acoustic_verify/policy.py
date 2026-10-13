"""Frozen s2-v1 compatibility policy and original-text span contract.

No labels, online calibration, term aliases, or LLM calls. The score is a
tokenization-sensitive heuristic; it is never a probability of correct speech.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from time import perf_counter
from typing import Literal

from contextvoice.fusion.code_suggestions import CodeSuggestionConfig, suggest
from contextvoice.phonetics.g2p import g2p, spoken_text
from contextvoice.phonetics.phones import phone_distance
from contextvoice.types import ContextBundle, Transcript

from .scorer import ForcedWhisperScorer, pair_evidence

POLICY_ID = "s2-acoustic-v1"
DEFAULT = CodeSuggestionConfig()
BROAD = CodeSuggestionConfig(
    min_lexical_similarity=0.25, max_proxy_distance=0.42, min_candidate_score=0.55
)


@dataclass(frozen=True)
class VerifiedSpan:
    start_char: int
    end_char: int
    heard: str
    selected_text: str
    outcome: Literal["candidate", "unresolved"]
    score: float
    policy_id: str = POLICY_ID
    confidence: None = None


@dataclass
class AcousticResult:
    heard: str
    proposals: list[dict]
    verified_spans: list[VerifiedSpan]
    timings_ms: dict[str, float] = field(default_factory=dict)

    def apply(self, local_text: str | None = None) -> str:
        """Preserve exact represented local choices and add accepted acoustic edits.

        Unknown local transformations fail closed rather than guessing offsets.
        Pipeline adapters should retain their existing output on ValueError.
        """
        local_text = self.heard if local_text is None else local_text
        chosen = local_edits(self.heard, local_text, self.proposals)
        for span in self.verified_spans:
            if span.outcome != "candidate":
                continue
            if not any(span.start_char < p["end"] and p["start"] < span.end_char for p in chosen):
                chosen.append(
                    {
                        "start": span.start_char,
                        "end": span.end_char,
                        "candidate": span.selected_text,
                    }
                )
        text = self.heard
        for p in sorted(chosen, key=lambda p: p["start"], reverse=True):
            text = text[: p["start"]] + p["candidate"] + text[p["end"] :]
        return text


def local_edits(heard, local_text, proposals):
    """Recover exact context-only saved/local choices at ORIGINAL character offsets."""
    starts = defaultdict(list)
    for p in proposals:
        starts[p["start"]].append(p)
    pending, visited = [(0, 0, [])], set()
    while pending:
        i, j, selected = pending.pop()
        if (i, j) in visited:
            continue
        visited.add((i, j))
        if i == len(heard) and j == len(local_text):
            return selected.copy()
        if i < len(heard) and j < len(local_text) and heard[i] == local_text[j]:
            pending.append((i + 1, j + 1, selected))
        for p in starts[i]:
            if local_text.startswith(p["candidate"], j):
                pending.append((p["end"], j + len(p["candidate"]), [*selected, p]))
    raise ValueError("local output contains changes outside exact context proposals")


def proposals(transcript: Transcript, ctx: ContextBundle) -> list[dict]:
    found = {}
    for name, cfg in (("default", DEFAULT), ("broad", BROAD)):
        offset = 0
        for span in suggest(transcript, ctx, config=cfg).spans:
            for c in span.candidates[1:]:
                key = offset, offset + len(span.heard), c.text
                if key not in found:
                    forms = list(
                        dict.fromkeys(
                            [c.term.text, spoken_text(c.term.text).lower(), *c.term.spoken_forms]
                        )
                    )[:3]
                    found[key] = {
                        "start": key[0],
                        "end": key[1],
                        "heard": span.heard,
                        "candidate": c.text,
                        "similarity": c.score,
                        "phone_distance": min(
                            phone_distance(g2p(span.heard), g2p(f)) for f in forms
                        ),
                        "generators": [],
                    }
                found[key]["generators"].append(name)
            offset += len(span.heard)
    return list(found.values())


def decision_records(heard: str, proposed: list[dict]) -> list[VerifiedSpan]:
    """Select nonoverlapping accepted spans; rejected alternatives stay unresolved."""
    accepted = []
    for p in sorted(proposed, key=lambda p: (-p["score"], p["start"], p["candidate"])):
        if p["score"] < -2 or p["phone_distance"] > 0.42 or "broad" not in p["generators"]:
            continue
        if not any(p["start"] < q["end"] and q["start"] < p["end"] for q in accepted):
            accepted.append(p)
    result = [
        VerifiedSpan(p["start"], p["end"], p["heard"], p["candidate"], "candidate", p["score"])
        for p in accepted
    ]
    unresolved = {}
    for p in proposed:
        if any(q["start"] <= p["start"] and p["end"] <= q["end"] for q in accepted):
            continue
        key = p["start"], p["end"]
        if key not in unresolved or p["score"] > unresolved[key]["score"]:
            unresolved[key] = p
    result.extend(
        VerifiedSpan(
            p["start"],
            p["end"],
            heard[p["start"] : p["end"]],
            heard[p["start"] : p["end"]],
            "unresolved",
            p["score"],
        )
        for p in unresolved.values()
    )
    return sorted(result, key=lambda s: (s.start_char, s.end_char, s.outcome))


def validated_accepted(transcript: Transcript, ctx: ContextBundle, spans) -> list[VerifiedSpan]:
    """Reject malformed/stale offsets or non-context spellings before suppressing cloud.

    The optional router must use the ORIGINAL transcript and suppress only fully
    contained uncertainty. Rejecting alternatives is never proof of heard text.
    """
    accepted = []
    terms = {t.text for t in ctx.terms}
    for s in spans:
        if (
            not isinstance(s, VerifiedSpan)
            or s.policy_id != POLICY_ID
            or s.outcome != "candidate"
            or type(s.start_char) is not int
            or type(s.end_char) is not int
            or not 0 <= s.start_char < s.end_char <= len(transcript.text)
            or transcript.text[s.start_char : s.end_char] != s.heard
            or s.selected_text not in terms
            or not math.isfinite(s.score)
            or s.score < -2
            or s.confidence is not None
        ):
            continue
        if not any(s.start_char < q.end_char and q.start_char < s.end_char for q in accepted):
            accepted.append(s)
    return accepted


def verify(
    audio, transcript: Transcript, ctx: ContextBundle, backend, *, proposed=None
) -> AcousticResult:
    """Borrow the loaded Whisper backend INSIDE its session; release before network."""
    start = perf_counter()
    proposed = proposals(transcript, ctx) if proposed is None else proposed
    proposal_ms = (perf_counter() - start) * 1000
    scoring_ms = 0.0
    if proposed:
        texts = [transcript.text]
        for p in proposed:
            p["rewrite"] = (
                transcript.text[: p["start"]] + p["candidate"] + transcript.text[p["end"] :]
            )
            texts.append(p["rewrite"])
        # Construct the borrower in this frame only: don't retain it past session().
        scored = ForcedWhisperScorer(backend).score(audio, texts, include_silence=False)
        scoring_ms = scored["latency_ms"]
        index = {s["text"]: s for s in scored["scores"]}
        for p in proposed:
            e = pair_evidence(index[transcript.text], index[p["rewrite"]])
            p["evidence"] = e
            p["score"] = (
                e["audio_mean_delta"] + 4 * (p["similarity"] - 0.68) - 4 * p["phone_distance"]
            )
    return AcousticResult(
        transcript.text,
        proposed,
        decision_records(transcript.text, proposed),
        {"proposals": proposal_ms, "scoring": scoring_ms},
    )
