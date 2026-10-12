"""Tiny synthetic regression report; not a real-audio accuracy benchmark."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from dataclasses import dataclass

from contextvoice.fusion import FusionConfig, fuse, fuse_no_phones
from contextvoice.fusion.adapters import fallback_phone_distance
from contextvoice.types import ContextBundle, Phone, PhoneSeq, Term, Transcript, WordHyp

_IPA = {
    "cloud": "k l aʊ d",
    "claude": "k l ɔ d",
    "clod": "k l ɔ d",
    "clawed": "k l ɔ d",
    "auth provider": "ɔ θ p r ə v aɪ d ə",
    "off provider": "ɔ f p r ə v aɪ d ə",
}


@dataclass
class Case:
    base: Transcript
    phones: PhoneSeq | None
    ctx: ContextBundle
    expected: str
    targets: list[str]


def _case(text, terms, expected, targets=(), ipa=None, start=0, end=1, confidence=0.25):
    words = [
        WordHyp(m.group(), i, i + 1, confidence) for i, m in enumerate(re.finditer(r"\S+", text))
    ]
    symbols = ipa.split() if ipa else []
    width = (end - start) / max(len(symbols), 1)
    audio = (
        PhoneSeq(
            [
                Phone(s, start + i * width, start + (i + 1) * width, 0.95)
                for i, s in enumerate(symbols)
            ]
        )
        if ipa
        else None
    )
    return Case(Transcript(text, words), audio, ContextBundle(terms), expected, list(targets))


def cases(context_size=0):
    state = Term("useState", ["use state"], kind="identifier")
    provider = Term("AuthProvider", ["auth provider"], kind="identifier")
    claude = Term("Claude", ["claude"], ipa=_IPA["claude"], kind="proper_noun")
    rows = [
        _case("use state", [state], "useState", ["useState"], confidence=1),
        _case("auth provider", [provider], "AuthProvider", ["AuthProvider"]),
        _case("cloud", [claude], "Claude", ["Claude"], _IPA["claude"]),
        _case(
            "off provider",
            [provider],
            "AuthProvider",
            ["AuthProvider"],
            _IPA["auth provider"],
            end=2,
        ),
        _case('  "use state", please!\n', [state], '  "useState", please!\n', ["useState"]),
        _case("useState()", [state], "useState()", ["useState"]),
        _case("cloud", [claude], "cloud", ipa=_IPA["claude"], confidence=1),
        _case("bring lunch", [provider], "bring lunch", ipa=_IPA["auth provider"], end=2),
        _case("clawed", [claude], "clawed", ipa=_IPA["claude"]),
        _case(
            "cloud",
            [claude, Term("Claud", ["clod"], ipa=_IPA["clod"])],
            "cloud",
            ipa=_IPA["claude"],
        ),
    ]
    for row in rows:
        row.ctx.terms.extend(
            Term(f"unrelatedContext{i}", [f"unrelated context item {i}"], 0.5)
            for i in range(context_size)
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument(
        "--context-size", type=int, default=0, help="Extra irrelevant synthetic terms"
    )
    parser.add_argument("--min-replace-score", type=float, default=0.82)
    parser.add_argument("--min-acoustic-gain", type=float, default=0.04)
    parser.add_argument(
        "--mode", choices=("conservative", "identifier_dictation"), default="conservative"
    )
    args = parser.parse_args()
    if args.repeat < 1 or args.context_size < 0:
        parser.error("repeat must be positive and context-size nonnegative")
    config = FusionConfig(
        min_replace_score=args.min_replace_score,
        min_acoustic_gain=args.min_acoustic_gain,
        mode=args.mode,
    )
    rows = cases(args.context_size)
    methods = {
        "asr": lambda row: row.base.text,
        "no_phones": lambda row: fuse_no_phones(row.base, row.ctx, config=config).plain(),
        "phonetic": lambda row: fuse(
            row.base,
            row.phones,
            row.ctx,
            config=config,
            g2p=lambda text: _IPA.get(text.casefold(), ""),
            distance=fallback_phone_distance,
        ).plain(),
    }
    report = {
        "real_audio": False,
        "mode": args.mode,
        "cases": len(rows),
        "extra_context_terms": args.context_size,
        "notes": "Fixed synthetic phones + injected G2P; no downloads, LLM, GPU or calibration.",
        "methods": {},
    }
    for name, method in methods.items():
        outputs = [method(row) for row in rows]
        timings = []
        for _ in range(args.repeat):
            for row in rows:
                begin = time.perf_counter()
                method(row)
                timings.append((time.perf_counter() - begin) * 1000)
        hits = sum(term in output for row, output in zip(rows, outputs) for term in row.targets)
        targets = sum(len(row.targets) for row in rows)
        false_terms = sum(
            term.text in output and term.text not in row.expected
            for row, output in zip(rows, outputs)
            for term in row.ctx.terms
        )
        report["methods"][name] = {
            "target_hits": hits,
            "target_total": targets,
            "term_accuracy": hits / targets,
            "exact_transcripts": sum(output == row.expected for row, output in zip(rows, outputs)),
            "false_terms_per_utterance": false_terms / len(rows),
            "median_latency_ms": round(statistics.median(timings), 3),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
