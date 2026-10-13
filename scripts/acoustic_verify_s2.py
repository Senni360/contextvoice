"""DEV collection/calibration and one frozen TEST acoustic verification replay.

No LLM calls. Saved Luna outputs are reused as the local comparator. No cloud
outputs are read. Heavy artifacts stay on D:. GPU sessions release every 60 s.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

from contextvoice.acoustic_verify import ForcedWhisperScorer, pair_evidence
from contextvoice.asr.whisper import WhisperEngine
from contextvoice.eval.metrics import score_text
from contextvoice.eval.runner import load_audio
from contextvoice.fusion.code_suggestions import CodeSuggestionConfig, suggest
from contextvoice.phonetics.g2p import g2p, spoken_text
from contextvoice.phonetics.phones import phone_distance
from contextvoice.types import ContextBundle, Term, Transcript, WordHyp

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("D:/contextvoice-data/datasets/s2-hard-human-balanced-technical-v1")
RUNS = Path("D:/contextvoice-data/runs/s2-x-acoustic")
CONFIGS = {
    "default": CodeSuggestionConfig(),
    "broad": CodeSuggestionConfig(
        min_lexical_similarity=0.25, max_proxy_distance=0.42, min_candidate_score=0.55
    ),
}


def rows(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8-sig").splitlines() if l]


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def identity(split):
    files = [
        "scripts/acoustic_verify_s2.py",
        "src/contextvoice/acoustic_verify/scorer.py",
        "src/contextvoice/fusion/code_suggestions.py",
        "src/contextvoice/fusion/suggestions.py",
        "src/contextvoice/phonetics/g2p.py",
        "src/contextvoice/phonetics/phones.py",
    ]
    return {
        "source": {p: sha(ROOT / p) for p in files},
        "dataset": {
            p: sha(DATA / p) for p in ("manifest.jsonl", "hypotheses.jsonl", "fa-inventory.jsonl")
        },
        "baseline": sha(baseline_path(split)),
        "configs": {name: asdict(cfg) for name, cfg in CONFIGS.items()},
    }


def baseline_path(split):
    return Path(
        f"D:/contextvoice-data/runs/s2-eval/balanced-tech-{split}-code-v3-luna-v1/paired.jsonl"
    )


def inputs(split):
    manifest = {r["id"]: r for r in rows(DATA / "manifest.jsonl") if r["split"] == split}
    inventory = {r["id"]: r["context_terms"] for r in rows(DATA / "fa-inventory.jsonl")}
    local = {
        r["id"]: r
        for r in rows(baseline_path(split))
        if r["context"] == "production" and r["decision"] == "luna"
    }
    result = []
    for saved in rows(DATA / "hypotheses.jsonl"):
        if saved["id"] not in manifest:
            continue
        item = manifest[saved["id"]]
        assert saved["status"] == "ok" and local[item["id"]]["status"] == "ok"
        assert saved["heard_text"] == local[item["id"]]["heard_text"]
        assert saved["audio_sha256"] == local[item["id"]]["audio_sha256"]
        context = saved["context"]
        ctx = ContextBundle(
            terms=[Term(**t) for t in context["terms"]],
            summary=context.get("summary", ""),
            snippets=context.get("snippets", []),
        )
        assert set(inventory[item["id"]]) == {t.text for t in ctx.terms}
        base = saved["transcript"]
        transcript = Transcript(base["text"], [WordHyp(**w) for w in base.get("words", [])])
        tick = time.perf_counter()
        proposals = {}
        for name, cfg in CONFIGS.items():
            rich = suggest(transcript, ctx, config=cfg)
            offset = 0
            for span in rich.spans:
                for candidate in span.candidates[1:]:
                    key = (offset, offset + len(span.heard), candidate.text)
                    if key not in proposals:
                        term = candidate.term
                        forms = list(
                            dict.fromkeys(
                                [term.text, spoken_text(term.text).lower(), *term.spoken_forms]
                            )
                        )[:3]
                        proposals[key] = {
                            "start": key[0],
                            "end": key[1],
                            "heard": span.heard,
                            "candidate": candidate.text,
                            "similarity": candidate.score,
                            "weight": term.weight,
                            "generators": [],
                            "forms": forms,
                            "phone_distance": min(
                                phone_distance(g2p(span.heard), g2p(f)) for f in forms
                            ),
                        }
                    proposals[key]["generators"].append(name)
                offset += len(span.heard)
        proposal_ms = (time.perf_counter() - tick) * 1000
        # Match saved local output to available proposals without reference labels.
        heard, local_text = transcript.text, local[item["id"]]["text"]
        mark_local_edits(heard, local_text, list(proposals.values()))
        result.append(
            {
                "id": item["id"],
                "split": split,
                "cohort": saved["cohort"],
                "heard": heard,
                "local_text": local_text,
                "reference": item["text"],
                "target_terms": item["target_terms"],
                "inventory": inventory[item["id"]],
                "audio": str(DATA / item["audio"]),
                "audio_sha256": saved["audio_sha256"],
                "proposals": list(proposals.values()),
                "proposal_ms": proposal_ms,
            }
        )
    assert len(result) == len(manifest)
    return result


def mark_local_edits(heard, local_text, proposals):
    """Recover any number of exact saved resolver choices without target labels."""
    starts = defaultdict(list)
    for index, proposal in enumerate(proposals):
        starts[proposal["start"]].append((index, proposal))
        proposal["local_selected"] = False
    pending, visited = [(0, 0, ())], set()
    while pending:
        i, j, selected = pending.pop()
        if (i, j) in visited:
            continue
        visited.add((i, j))
        if i == len(heard) and j == len(local_text):
            for index in selected:
                proposals[index]["local_selected"] = True
            return
        if i < len(heard) and j < len(local_text) and heard[i] == local_text[j]:
            pending.append((i + 1, j + 1, selected))
        for index, proposal in starts[i]:
            if local_text.startswith(proposal["candidate"], j):
                pending.append(
                    (proposal["end"], j + len(proposal["candidate"]), (*selected, index))
                )
    raise ValueError("saved local output is not a sequence of supplied exact proposals")


def collect(split, output, limit=None, collection=None):
    if output.exists():
        raise ValueError("use a new output directory")
    output.mkdir(parents=True)
    before = identity(split)
    prepared = inputs(split)
    if limit:
        prepared = [r for r in prepared if r["proposals"]][:limit]
    write(output / "identity.json", before)
    engine = WhisperEngine(local_files_only=True, lock_timeout=-1)
    # CUDA DLL discovery outside the lock; allocations only inside session().
    import torch  # noqa: F401

    cursor = 0
    with (output / "evidence.jsonl").open("w", encoding="utf-8") as file:
        while cursor < len(prepared):
            if not prepared[cursor]["proposals"]:
                record = prepared[cursor]
                record["scoring_ms"] = 0.0
                record["score_timings_ms"] = {}
                file.write(json.dumps(record) + "\n")
                file.flush()
                cursor += 1
                continue
            session_tick = time.perf_counter()
            with engine.session():
                admitted = time.perf_counter()
                while cursor < len(prepared) and time.perf_counter() - admitted < 60:
                    record = prepared[cursor]
                    if record["proposals"]:
                        audio, _ = load_audio(Path(record["audio"]))
                        assert (
                            hashlib.sha256(Path(record["audio"]).read_bytes()).hexdigest()
                            == record["audio_sha256"]
                        )
                        score_record(engine, record, audio, collection)
                    else:
                        record["scoring_ms"] = 0.0
                        record["score_timings_ms"] = {}
                    file.write(json.dumps(record, allow_nan=False) + "\n")
                    file.flush()
                    cursor += 1
            print(
                json.dumps(
                    {
                        "split": split,
                        "completed": cursor,
                        "total": len(prepared),
                        "session_seconds": time.perf_counter() - session_tick,
                    }
                ),
                flush=True,
            )
    if before != identity(split):
        raise ValueError("inputs/source changed during collection")
    write(output / "complete.json", {"split": split, "clips": len(prepared), "identity": before})


def score_record(engine, record, audio, collection=None):
    collection = collection or {"forms": "all", "include_silence": True}
    texts = [record["heard"]]
    for p in record["proposals"]:
        forms = p["forms"][:1] if collection["forms"] == "written" else p["forms"]
        p["rewrites"] = [
            record["heard"][: p["start"]] + f + record["heard"][p["end"] :] for f in forms
        ]
        texts.extend(p["rewrites"])
    scorer = ForcedWhisperScorer(engine._ensure_backend())
    scored = scorer.score(audio, texts, include_silence=collection["include_silence"])
    indexed = {r["text"]: r for r in scored["scores"]}
    for p in record["proposals"]:
        p["evidence"] = [pair_evidence(indexed[record["heard"]], indexed[t]) for t in p["rewrites"]]
    record["forced_scores"] = scored["scores"]
    record["scoring_ms"] = scored["latency_ms"]
    record["score_timings_ms"] = scored["timings_ms"]


def apply(record, policy):
    if policy["mode"] == "raw":
        return record["heard"]
    if policy["mode"] == "local":
        return record["local_text"]
    eligible = []
    for p in record["proposals"]:
        if policy["mode"] == "augment" and p["local_selected"]:
            eligible.append((1e12, p))
            continue
        if policy["generator"] not in p["generators"]:
            continue
        if policy["mode"] == "verify" and not p["local_selected"]:
            continue
        if p["phone_distance"] > policy["max_phone_distance"]:
            continue
        evidence = p["evidence"][:1] if policy["forms"] == "written" else p["evidence"]
        acoustic = max(e[policy["field"]] for e in evidence)
        combined = (
            acoustic
            + policy["similarity_weight"] * (p["similarity"] - 0.68)
            + policy["context_weight"] * np.log1p(p["weight"])
            - policy["phone_weight"] * p["phone_distance"]
        )
        if combined >= policy["threshold"]:
            eligible.append((float(combined), p))
    selected = []
    for _, p in sorted(
        eligible, key=lambda pair: (-pair[0], pair[1]["start"], pair[1]["candidate"])
    ):
        if not any(p["start"] < q["end"] and q["start"] < p["end"] for q in selected):
            selected.append(p)
    text = record["heard"]
    for p in sorted(selected, key=lambda p: p["start"], reverse=True):
        text = text[: p["start"]] + p["candidate"] + text[p["end"] :]
    return text


@lru_cache(maxsize=32768)
def cached_metrics(reference, text, targets, inventory):
    return score_text(reference, text, targets, inventory)


def evaluate(records, policy):
    groups = defaultdict(Counter)
    for r in records:
        text = apply(r, policy)
        targets, inventory = tuple(r["target_terms"]), tuple(r["inventory"])
        m = cached_metrics(r["reference"], text, targets, inventory)
        raw = cached_metrics(r["reference"], r["heard"], targets, inventory)
        counts = {
            "clips": 1,
            "hits": m.target_hits,
            "targets": m.target_count,
            "fa": m.term_fa,
            "word_errors": m.word_errors,
            "reference_words": m.reference_words,
            "changed": int(text != r["heard"]),
            "new_fa": len(set(m.false_terms) - set(raw.false_terms)),
            "removed_fa": len(set(raw.false_terms) - set(m.false_terms)),
        }
        for name in ("all", r["cohort"]):
            groups[name].update(counts)
    return {
        name: {
            **dict(c),
            "term_acc": c["hits"] / max(1, c["targets"]),
            "wer": c["word_errors"] / max(1, c["reference_words"]),
        }
        for name, c in groups.items()
    }


def grid(records):
    trials = []
    for mode in ("rescue", "verify", "augment"):
        for generator in ("default", "broad"):
            for field in (
                "audio_full_delta",
                "audio_local_delta",
                "audio_mean_delta",
                "cancelled_full_delta",
                "cancelled_local_delta",
                "cancelled_mean_delta",
            ):
                for forms in ("written", "all"):
                    for weights in ((0, 0, 0), (4, 0, 4), (0, 1, 2)):
                        for threshold in (-4, -2, -1, -0.5, 0, 0.5, 1, 2, 4, 8):
                            p = {
                                "mode": mode,
                                "generator": generator,
                                "field": field,
                                "forms": forms,
                                "similarity_weight": weights[0],
                                "context_weight": weights[1],
                                "phone_weight": weights[2],
                                "max_phone_distance": 0.42,
                                "threshold": threshold,
                            }
                            measured = evaluate(records, p)
                            trials.append({"policy": p, "metrics": measured})
    return trials


def calibrate(evidence, freeze):
    records = rows(evidence / "evidence.jsonl")
    assert records and all(r["split"] == "dev" for r in records)
    trials = grid(records)
    # Minimize added FA over raw, then maximize lexical hits, then minimize WER.
    raw = evaluate(records, {"mode": "raw"})
    selected = {}
    for mode in ("rescue", "verify", "augment"):
        candidates = [
            t
            for t in trials
            if t["policy"]["mode"] == mode
            and (mode != "verify" or t["policy"]["forms"] == "written")
        ]
        selected[mode] = min(
            candidates,
            key=lambda t: (
                t["metrics"]["all"]["new_fa"],
                -t["metrics"]["lexical"]["hits"],
                t["metrics"]["all"]["word_errors"],
                t["metrics"]["all"]["fa"],
                -t["policy"]["threshold"],
            ),
        )
    if freeze.exists():
        raise ValueError("freeze already exists")
    frozen = {
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "identity": identity("dev"),
        "dev_evidence_sha256": sha(evidence / "evidence.jsonl"),
        "selection_rule": "min new FA, max lexical hits, min word errors, min FA, strongest threshold",
        "selected": selected,
        "dev_raw": raw,
        "dev_local": evaluate(records, {"mode": "local"}),
        "test_once": True,
        "cost_usd": 0,
        "collection": {
            "forms": "all"
            if any(t["policy"]["forms"] == "all" for t in selected.values())
            else "written",
            "include_silence": any(
                t["policy"]["field"].startswith("cancelled") for t in selected.values()
            ),
        },
    }
    write(freeze, frozen)
    write(evidence / "calibration-grid.json", trials)
    print(json.dumps(frozen, indent=2))


def test(output, freeze):
    frozen = json.loads(freeze.read_text())
    current = identity("test")
    for key in ("source", "dataset", "configs"):
        assert current[key] == frozen["identity"][key], f"freeze mismatch: {key}"
    claim = freeze.with_suffix(".test-started.json")
    with claim.open("x") as file:
        json.dump({"started_at_utc": datetime.now(UTC).isoformat(), "output": str(output)}, file)
    collect("test", output, collection=frozen["collection"])
    records = rows(output / "evidence.jsonl")
    policies = {
        "raw": {"mode": "raw"},
        "local": {"mode": "local"},
        **{name: item["policy"] for name, item in frozen["selected"].items()},
    }
    summary = {
        "metrics": {name: evaluate(records, p) for name, p in policies.items()},
        "policies": policies,
        "freeze_sha256": sha(freeze),
        "cost_usd": 0,
        "scope": "balanced technical source-disjoint replay, not blind generalization",
        "latency_ms": {
            name: stats([r[name] for r in records]) for name in ("proposal_ms", "scoring_ms")
        },
        "active_scoring_ms": stats([r["scoring_ms"] for r in records if r["proposals"]]),
    }
    write(output / "summary.json", summary)
    with (output / "outputs.jsonl").open("w", encoding="utf-8") as file:
        for r in records:
            file.write(
                json.dumps({"id": r["id"], **{n: apply(r, p) for n, p in policies.items()}}) + "\n"
            )
    print(json.dumps(summary, indent=2))


def stats(values):
    return {
        "count": len(values),
        "mean": float(np.mean(values)) if values else None,
        "p50": float(np.percentile(values, 50)) if values else None,
        "p95": float(np.percentile(values, 95)) if values else None,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["dev", "calibrate", "test"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--freeze", type=Path)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if args.output.resolve().drive.upper() != "D:":
        p.error("outputs must be on D:")
    if args.command == "dev":
        collect("dev", args.output, args.limit)
    elif args.command == "calibrate":
        calibrate(args.output, args.freeze)
    else:
        test(args.output, args.freeze)


if __name__ == "__main__":
    main()
