"""Labelled fixtures or real manifest evaluation, with JSON artifacts only on D:.

Fixtures: --fixtures [--model mock|ollama/qwen2.5:3b|openai/gpt-4o-mini]
Recorded ASR/phones: --manifest FILE --hypotheses FILE [--model MODEL]
Live CPU/GPU Whisper: --manifest FILE --backend whisper-logits [--asr-model tiny.en]

Hypothesis JSONL rows: {"id", "transcript": {text, words, nbest, engine},
                      "phones": [{symbol,start,end,prob}], "rich": optional spans}.
Reference text and targets are used ONLY for reporting; never sent to a decoder.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path
from types import SimpleNamespace

from contextvoice.decoder import ConstrainedSpanDecoder, NBestRescorer
from contextvoice.decoder._chat import decoder_spent_usd
from contextvoice.types import (
    Candidate,
    ContextBundle,
    Phone,
    PhoneSeq,
    RichTranscript,
    Span,
    Term,
    Transcript,
    WordHyp,
)


def mock_reply(choice: int):
    def chat(messages, **kwargs):
        payload = json.loads(messages[-1]["content"])
        if "hypotheses" in payload:
            answer = {
                "scores": [
                    {"id": item["id"], "score": 0.95 if item["id"] == choice else 0.1}
                    for item in payload["hypotheses"]
                ]
            }
        else:
            answer = {
                "choices": [
                    {"span_id": span["span_id"], "candidate_id": choice}
                    for span in payload["spans"]
                ]
            }
        return SimpleNamespace(text=json.dumps(answer))

    return chat


def fixture_inputs(row):
    join = lambda text: " ".join([row["prefix"], text, row["suffix"]]).strip()
    base, alternative = join(row["heard"]), join(row["candidate"])
    term = Term(row["candidate"], ipa=row["ipa"], kind="identifier")
    ctx = ContextBundle([term], summary=row["summary"])
    transcript = Transcript(
        base, engine="hand-authored-fixture", nbest=[(base, -0.4), (alternative, -0.5)]
    )
    symbols = row["observed"].split()
    phones = PhoneSeq(
        [
            Phone(
                s,
                1 + i / len(symbols),
                1 + (i + 1) / len(symbols),
                row.get("phone_confidence", 0.9),
            )
            for i, s in enumerate(symbols)
        ],
        engine="hand-authored-fixture",
    )
    spans = [
        Span(row["prefix"], 0, 1, [Candidate(row["prefix"], 1)]),
        Span(
            row["heard"], 1, 2, [Candidate(row["heard"], 0.4), Candidate(term.text, 0.8, term=term)]
        ),
        Span(row["suffix"], 2, 3, [Candidate(row["suffix"], 1)]),
    ]
    return transcript, phones, ctx, RichTranscript(spans, base=transcript, phones=phones)


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def parse_record(row):
    data = row["transcript"]
    transcript = Transcript(
        text=data["text"],
        words=[WordHyp(**w) for w in data.get("words", [])],
        nbest=[tuple(p) for p in data.get("nbest", [])],
        engine=data.get("engine", "recorded"),
    )
    phones = PhoneSeq([Phone(**p) for p in row["phones"]]) if row.get("phones") else None
    rich = None
    if "rich" in row:
        spans = []
        for raw_span in row["rich"]:
            candidates = []
            for raw_candidate in raw_span.get("candidates", []):
                candidate = dict(raw_candidate)
                if isinstance(candidate.get("term"), dict):
                    candidate["term"] = Term(**candidate["term"])
                candidates.append(Candidate(**candidate))
            spans.append(Span(raw_span["heard"], raw_span["start"], raw_span["end"], candidates))
        rich = RichTranscript(spans, base=transcript, phones=phones)
    return transcript, phones, rich


def load_context(dataset, context_id):
    # Never derive context from reference/target_terms. Prevent path traversal.
    root = (dataset / "contexts").resolve()
    path = (root / f"{context_id}.json").resolve()
    if not path.is_relative_to(root):
        raise ValueError("context_id escapes contexts directory")
    if not path.exists():
        return ContextBundle()
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    return ContextBundle(
        terms=[Term(**t) for t in raw.get("terms", [])],
        snippets=raw.get("snippets", []),
        summary=raw.get("summary", ""),
    )


def word_errors(reference, prediction):
    norm = lambda text: re.sub(r"[^\w\s]", "", text.lower()).split()
    a, b = norm(reference), norm(prediction)
    costs = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        next_costs = [i]
        for j, right in enumerate(b, 1):
            next_costs.append(min(next_costs[-1] + 1, costs[j] + 1, costs[j - 1] + (left != right)))
        costs = next_costs
    return costs[-1], len(a)


def summarize(rows, field):
    errors = words = hits = targets = false_alarms = 0
    latency = []
    for row in rows:
        prediction = row[field]["text"]
        e, n = word_errors(row["reference"], prediction)
        errors += e
        words += n
        targets += len(row["target_terms"])
        hits += sum(t in prediction for t in row["target_terms"])
        false_alarms += sum(
            t in prediction and t not in row["reference"] for t in set(row["context_terms"])
        )
        latency.append(row[field].get("latency_ms", 0))
    return {
        "utterances": len(rows),
        "term_hits": hits,
        "term_targets": targets,
        "term_accuracy": hits / targets if targets else None,
        "term_fa_per_utterance": false_alarms / len(rows) if rows else None,
        "word_errors": errors,
        "reference_words": words,
        "wer": errors / words if words else None,
        "median_stage_latency_ms": statistics.median(latency) if latency else None,
    }


def evaluate(row, transcript, phones, ctx, rich, model, *, fixture=False):
    chat = mock_reply(row.get("choice", 0)) if model == "mock" else None
    nbest = NBestRescorer(model, chat_fn=chat).rescore(transcript, ctx)
    # Fixture IPA was deliberately authored; never pretend this is recognized audio.
    options = {"g2p": lambda _: ""} if fixture else {}
    span_engine = ConstrainedSpanDecoder(model, chat_fn=chat, **options)
    span_result = (
        span_engine.decode(rich, ctx) if rich else span_engine.transcribe(transcript, phones, ctx)
    )
    return {
        "id": row["id"],
        "reference": row.get("reference", row.get("text", "")),
        "target_terms": row.get("target_terms", []),
        "context_terms": [t.text for t in ctx.terms],
        "baseline": {"text": transcript.text, "latency_ms": transcript.latency_ms},
        "nbest": {
            "text": nbest.transcript.text,
            "status": nbest.status,
            "latency_ms": nbest.latency_ms,
            "scores": nbest.scores,
        },
        "span": {
            "text": span_result.rich.plain(),
            "status": span_result.status,
            "latency_ms": span_result.latency_ms,
            "decisions": span_result.decisions,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", action="store_true")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--hypotheses", type=Path)
    parser.add_argument("--model", default="mock")
    parser.add_argument("--backend", choices=["whisper-logits", "faster-whisper-nbest"])
    parser.add_argument("--asr-model", default="tiny.en")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--split", choices=["dev", "test", "train"])
    parser.add_argument(
        "--output", type=Path, default=Path("D:/contextvoice-data/runs/decoder/fixtures-mock.json")
    )
    args = parser.parse_args()
    if args.limit < 1 or bool(args.fixtures) == bool(args.manifest):
        parser.error("choose --fixtures or --manifest, and a positive limit")
    if not args.output.resolve().is_relative_to(Path("D:/contextvoice-data").resolve()):
        parser.error("evaluation artifacts must be under D:/contextvoice-data")
    if not args.fixtures and args.model == "mock":
        parser.error("real manifest runs require an explicit real --model")
    if not args.fixtures and bool(args.hypotheses) == bool(args.backend):
        parser.error("manifest requires exactly one of --hypotheses or --backend")
    rows, failures = [], []
    spend_before = decoder_spent_usd() if args.model != "mock" else 0
    if args.fixtures:
        fixtures = Path(__file__).resolve().parents[1] / "tests/decoder/fixtures.json"
        for row in json.loads(fixtures.read_text(encoding="utf-8"))[: args.limit]:
            transcript, phones, ctx, rich = fixture_inputs(row)
            rows.append(evaluate(row, transcript, phones, ctx, rich, args.model, fixture=True))
        label = (
            "hand-authored-fixtures/scripted-mock"
            if args.model == "mock"
            else "hand-authored-fixtures/real-LLM"
        )
    else:
        records = {r["id"]: r for r in read_jsonl(args.hypotheses)} if args.hypotheses else {}
        dataset = args.manifest.parent
        engine = None
        biased = None
        if args.backend == "whisper-logits":
            from contextvoice.decoder.whisper_adapter import WhisperLogitsAdapter

            engine = WhisperLogitsAdapter(args.asr_model, device=args.device, strength=0)
            biased = WhisperLogitsAdapter(args.asr_model, device=args.device, strength=2)
        elif args.backend == "faster-whisper-nbest":
            from contextvoice.decoder.ct2_adapter import CTranslate2NBestAdapter

            engine = CTranslate2NBestAdapter(args.asr_model, device=args.device)
        try:
            selected = [
                r
                for r in read_jsonl(args.manifest)
                if not args.split or r.get("split") == args.split
            ][: args.limit]
            for row in selected:
                try:
                    ctx = load_context(dataset, row.get("context_id", ""))
                    if engine:
                        import soundfile as sf

                        from contextvoice.types import as_mono16k

                        audio, sample_rate = sf.read(dataset / row["audio"], dtype="float32")
                        audio = as_mono16k(audio, sample_rate)
                        transcript, phones, rich = engine.transcribe(audio), None, None
                    else:
                        transcript, phones, rich = parse_record(records[row["id"]])
                    result = evaluate(row, transcript, phones, ctx, rich, args.model)
                    if biased:
                        # Reuse the same model, avoiding two simultaneously resident GPU copies.
                        biased._model = engine._model
                        output = biased.transcribe(audio, ctx)
                        result["trie"] = {"text": output.text, "latency_ms": output.latency_ms}
                    rows.append(result)
                except Exception as exc:  # noqa: BLE001 -- report per-record failures safely.
                    failures.append({"id": row["id"], "error": type(exc).__name__})
        finally:
            if biased:
                biased._model = None
            if engine:
                engine.close()
        label = "real-manifest/live-whisper" if engine else "real-manifest/recorded-ASR"
    report = {
        "label": label,
        "model": args.model,
        "manifest": str(args.manifest) if args.manifest else None,
        "split": args.split,
        "selection": "first N in source order; no reference-based selection",
        "metrics_definition": "micro TermAcc; substring TermFA per utterance; lowercase punctuation-stripped micro WER",
        "spend_delta_usd": decoder_spent_usd() - spend_before if args.model != "mock" else 0,
        "summary": {field: summarize(rows, field) for field in ("baseline", "nbest", "span")},
        "rows": rows,
        "failures": failures,
    }
    if rows and "trie" in rows[0]:
        report["summary"]["trie"] = summarize(rows, "trie")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "label": label,
                "summary": report["summary"],
                "spend_delta_usd": report["spend_delta_usd"],
                "failures": failures,
                "output": str(args.output),
            },
            indent=2,
        )
    )
    return 1 if failures or not rows else 0


if __name__ == "__main__":
    raise SystemExit(main())
