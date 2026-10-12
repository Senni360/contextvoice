"""Independent saved-evidence audit. No acoustic inference or live chat is available."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
import unicodedata
from dataclasses import asdict
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from decoder_controls_protocol import restore_config
from decoder_matched_protocol import app_replay

from contextvoice.decoder.controls import matched_fusion
from contextvoice.decoder.matched import common_candidates, select_common
from contextvoice.types import ContextBundle, Phone, PhoneSeq, Term, Transcript, WordHyp

ARTIFACTS = Path("D:/contextvoice-data/runs/decoder-controls")
REPORTS = {
    "matched-dev110-bounded-llm.json": (
        110,
        "e6d25df709a67216dba9d9c0407053fa9f51ff54bdda2da673eca789252d8d13",
    ),
    "matched-heldout171-llm-app.json": (
        171,
        "6ac1395bd846bd355c3b97f437690c27ae2747783f788cd7aca2de9058d4924d",
    ),
    "matched-controls69-llm-app.json": (
        69,
        "03a8cf35659f07bc5ce0f0deec546e920ec3e9ab67a55f3e80cf9d20ecec24a4",
    ),
}
FREEZES = {
    "matched-frozen-dev110.json": "680b9da45a137a29935fd8b181511d2862a825304e895537c9917c656d93236c",
    "matched-frozen-dev110-guarded-source.json": "6fc384f3d8d6f5f22676e228c235cec807ee0122939c6fffee1dfcd0c41b2a97",
    "matched-frozen-dev110-rebased-source.json": "1d813d68faf2c5e584061aea191be77d337a7111cd54b70a450f1b64f1d0187c",
}
FIELDS = ("baseline", "aliases", "common_no_phone_llm", "common_phone_llm")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def contains(text, term):
    # Independent literal matcher: explicitly examine neighboring Unicode word characters.
    for match in re.finditer(re.escape(term), text):
        left = text[match.start() - 1] if match.start() else ""
        right = text[match.end()] if match.end() < len(text) else ""
        if not re.match(r"\w", left) and not re.match(r"\w", right):
            return True
    return False


def words(text):
    normalized = unicodedata.normalize("NFKC", text).lower()
    return "".join(c for c in normalized if unicodedata.category(c)[0] != "P").split()


def independent_score(row, field):
    reference, output = row["reference"], row[field]["text"]
    targets, context = dict.fromkeys(row["target_terms"]), dict.fromkeys(row["context_terms"])
    assert all(contains(reference, term) for term in targets)
    ref, hyp = words(reference), words(output)
    # Full matrix recurrence, separate from the shared evaluator's rolling-row implementation.
    matrix = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref) + 1):
        matrix[i][0] = i
    for j in range(len(hyp) + 1):
        matrix[0][j] = j
    for i, a in enumerate(ref, 1):
        for j, b in enumerate(hyp, 1):
            matrix[i][j] = min(
                matrix[i - 1][j] + 1,
                matrix[i][j - 1] + 1,
                matrix[i - 1][j - 1] + (a != b),
            )
    return {
        "term_hits": sum(contains(output, t) for t in targets),
        "term_targets": len(targets),
        "false_terms": sum(contains(output, t) and not contains(reference, t) for t in context),
        "word_errors": matrix[-1][-1],
        "reference_words": len(ref),
    }


def totals(rows, field):
    scores = [independent_score(row, field) for row in rows]
    return {
        key: sum(score[key] for score in scores)
        for key in ("term_hits", "term_targets", "false_terms", "word_errors", "reference_words")
    }


def check_summary(report):
    for group, rows in (
        ("all", report["rows"]),
        ("positive", [r for r in report["rows"] if r["target_terms"]]),
        ("negative", [r for r in report["rows"] if not r["target_terms"]]),
    ):
        for field, saved in report["summary"][group].items():
            calculated = totals(rows, field)
            assert saved["utterances"] == len(rows)
            assert all(saved[key] == value for key, value in calculated.items()), (group, field)
            expected = calculated["word_errors"] / calculated["reference_words"] if rows else None
            assert saved["wer"] == expected
    return {field: totals(report["rows"], field) for field in FIELDS}


def prepared_rows(report):
    """Validate the original WAV/cache/label/context bindings before constructing inputs."""
    manifest, pairs = Path(report["manifest"]), Path(report["pairs"])
    assert digest(manifest) == report["manifest_sha256"]
    assert digest(pairs) == report["pairs_sha256"]
    labels = [r for r in jsonl(manifest) if r["split"] == report["split"]]
    pair_rows = jsonl(pairs)
    sources = {r["id"]: r for r in pair_rows}
    saved = {r["id"]: r for r in report["rows"]}
    assert len(sources) == len(pair_rows) == len(labels) == len(saved)
    assert set(sources) == set(saved) == {r["id"] for r in labels}
    result = []
    for label in labels:
        source, row = sources[label["id"]], saved[label["id"]]
        audio = manifest.parent / label["audio"]
        assert digest(audio) == source["audio_sha256"] == row["audio_sha256"]
        assert source["status"] == "ok" and source["split"] == label["split"] == row["split"]
        assert label["text"] == row["reference"]
        assert label.get("target_terms", []) == row["target_terms"]
        assert source["input_provenance"] == row["input_provenance"]
        for stage, payload in (
            ("asr", source["transcript"]),
            ("phones", source["recognized_phones"]["phones"]),
        ):
            provenance = source["input_provenance"][stage]
            path = Path(provenance["path"])
            envelope = read(path)
            key = envelope["key_inputs"]
            assert digest(path) == provenance["sha256"]
            assert envelope["schema"] == key["schema"] == 1
            assert canonical(key) == path.stem == provenance["key"]
            assert canonical(payload) == envelope["payload_sha256"]
            assert envelope["result"] == payload
            assert key["context"] is None and key["stage"] == stage
            assert key["audio_contract"] == "mono_float32_16000"
            assert key["audio_sha256"] == row["audio_sha256"]
            assert key["identity"] == provenance["identity"]
            assert key["identity"]["device"] == "cuda"
            assert key["identity"]["options"]["local_files_only"] is True
            assert key["identity"]["implementation"]
            if stage == "asr":
                assert key["identity"]["model"] == "large-v3-turbo" and payload["words"]
            else:
                assert key["identity"]["backend"] == "torch"
                assert "wav2vec2-xlsr-53-espeak-cv-ft" in key["identity"]["model"]
                assert payload["engine"].startswith("wav2vec2")
                previous = 0
                for phone in payload["phones"]:
                    assert previous <= phone["start"] < phone["end"]
                    assert math.isfinite(phone["prob"]) and 0 <= phone["prob"] <= 1
                    assert "confidence" not in phone
                    previous = phone["end"]
        raw = read(manifest.parent / "contexts" / (label["context_id"] + ".json"))
        ctx = ContextBundle(
            terms=[Term(**t) for t in raw.get("terms", [])],
            summary=raw.get("summary", ""),
            snippets=raw.get("snippets", []),
        )
        assert [t.text for t in ctx.terms] == row["context_terms"]
        transcript = Transcript(
            **{
                **source["transcript"],
                "words": [WordHyp(**w) for w in source["transcript"]["words"]],
                "nbest": [tuple(h) for h in source["transcript"].get("nbest", [])],
            }
        )
        assert transcript.text == row["baseline"]["text"]
        phones = PhoneSeq(
            **{
                **source["recognized_phones"]["phones"],
                "phones": [Phone(**p) for p in source["recognized_phones"]["phones"]["phones"]],
            }
        )
        assert source["recognized_phones"]["audio_sha256"] == row["audio_sha256"]
        assert (
            source["recognized_phones"]["model_id"]
            == source["input_provenance"]["phones"]["identity"]["model"]
        )
        result.append((label, source, transcript, phones, ctx, row))
    return result


def observed_window(phones, start, end, config, minimum):
    selected = [p for p in phones.phones if start <= (p.start + p.end) / 2 < end]
    assert len(selected) >= minimum and end > start
    assert sum(p.prob for p in selected) / len(selected) >= config.min_phone_confidence
    # Chronology/non-overlap was independently checked against the original cache above.
    coverage = sum(min(p.end, end) - max(p.start, start) for p in selected) / (end - start)
    assert coverage >= config.min_phone_coverage
    return " ".join(p.symbol for p in selected)


class ExactReplies:
    """Read-only cache: reconstruct the request hash and refuse every unknown request."""

    def __init__(self, directory):
        self.directory, self.keys, self.payloads = directory, [], []

    def __call__(self, messages, **kwargs):
        assert kwargs["tag"] == "decoder-controls" and kwargs["budget_usd"] == 2
        assert kwargs["model"] == "openai/gpt-4.1-mini"
        payload = json.loads(messages[-1]["content"])
        assert set(payload) == {"context", "utterance", "spans"}
        assert set(payload["context"]) <= {"summary", "snippets", "terms"}
        self.payloads.append(payload)
        key = canonical([messages, kwargs])
        record = read(self.directory / (key + ".json"))
        assert record["request_sha256"] == key
        assert canonical(record["response"]) == record["response_sha256"]
        assert record["response"]["model"] == kwargs["model"]
        self.keys.append(key)
        return SimpleNamespace(**record["response"])


def check_replay(report, prepared, cache):
    config = restore_config(report["config"])
    requests = {name: 0 for name in FIELDS[2:]}
    for label, _, transcript, phones, ctx, row in prepared:
        assert matched_fusion(transcript, None, ctx, config)[0].plain() == row["aliases"]["text"]
        common = common_candidates(transcript, ctx, config)
        snapshot = asdict(common)
        inventory = snapshot["spans"]
        assert inventory == row["common_inventory"], row["id"]
        assert "".join(span.heard for span in common.spans) == transcript.text
        assert common.phones is None
        for method, route in ((FIELDS[2], False), (FIELDS[3], True)):
            assert canonical(inventory) == row[method]["common_inventory_sha256"]
            start = len(cache.keys)
            decoded, local = select_common(
                common,
                phones,
                ctx,
                config,
                report["model"],
                phone_route=route,
                chat_fn=cache,
                tag="decoder-controls",
                budget_usd=2,
            )
            assert decoded.rich.plain() == row[method]["text"], (row["id"], method)
            assert decoded.decisions == row[method]["decisions"]
            assert decoded.status == row[method]["status"]
            assert local == row[method]["local_phone_audit"]
            assert cache.keys[start:] == [event["key"] for event in row[method]["chat_events"]]
            requests[method] += len(cache.keys) - start
            for payload in cache.payloads[start:]:
                assert payload["utterance"] == transcript.text
                for span in payload["spans"]:
                    original = inventory[span["span_id"]]
                    assert span["heard"] == original["heard"]
                    assert span["candidates"][0]["text"] == span["heard"]
                    assert [c["id"] for c in span["candidates"]] == list(
                        range(len(span["candidates"]))
                    )
                    candidates = [c["text"] for c in original["candidates"]]
                    selected = [c["text"] for c in span["candidates"]]
                    assert selected == [c for c in candidates if c in selected]
                    if not route:
                        assert "phones" not in span and selected == candidates
                    else:
                        assert span["phones"] == observed_window(
                            phones, original["start"], original["end"], config, 2
                        )
                        native = [
                            w
                            for w in transcript.words
                            if original["start"] <= w.start and w.end <= original["end"]
                        ]
                        assert native
                        for word in native:
                            observed_window(phones, word.start, word.end, config, 1)
                        assert all(
                            c["distance"] <= config.max_phone_distance
                            for c in span["candidates"][1:]
                        )
            start = len(cache.keys)
            replay = app_replay(
                Path(report["manifest"]).parent / label["audio"],
                transcript,
                phones,
                ctx,
                config,
                report["model"],
                cache,
                route,
            )
            assert replay["text"] == row["app_" + method]["text"] == decoded.rich.plain()
            assert cache.keys[start:] == [
                event["key"] for event in row["app_" + method]["chat_events"]
            ]
            assert asdict(common) == snapshot, "selector mutated the shared pre-filter inventory"
    return {"rows": len(prepared), "requests_per_direct_arm": requests, "fresh_calls": 0}


def check_freezes(artifacts, reports):
    original = read(artifacts / "matched-frozen-dev110.json")
    for name, sha in FREEZES.items():
        path = artifacts / name
        assert digest(path) == sha
        frozen = read(path)
        assert all(frozen[key] == value for key, value in original.items() if key != "code_sha256")
        if name != "matched-frozen-dev110.json":
            assert (
                digest(frozen["parent_frozen"])
                == frozen["parent_frozen_sha256"]
                == FREEZES["matched-frozen-dev110.json"]
            )
            assert (
                digest(frozen["inventory_equivalence_audit"])
                == frozen["inventory_equivalence_sha256"]
            )
    final = read(artifacts / "matched-frozen-dev110-rebased-source.json")
    for name, sha in final["code_sha256"].items():
        raw = (ROOT / name).read_bytes()
        lf = raw.replace(b"\r\n", b"\n")
        assert sha in {hashlib.sha256(b).hexdigest() for b in (raw, lf, lf.replace(b"\n", b"\r\n"))}
    cohort = read(artifacts / "matched-dev110/cohort.json")
    assert cohort["rows"] == 110 and cohort["positive"] == 64 and cohort["negative"] == 46
    for name, sha in cohort["context_sha256"].items():
        assert digest(artifacts / "matched-dev110/contexts" / name) == sha
    catalog = read(
        Path("D:/contextvoice-data/runs/baselines-real/coding-context-vocabulary-freeze.json")
    )
    assert datetime.fromisoformat(catalog["source_freeze_time"]) < datetime.fromisoformat(
        original["frozen_at_utc"]
    )
    for name, record in catalog["context_files"].items():
        assert digest(record["path"]) == record["file_sha256"]
        assert (
            digest(artifacts / "matched-dev110/contexts" / ("coding-" + name + ".json"))
            == record["file_sha256"]
        )
    dev = reports["matched-dev110-bounded-llm.json"]
    assert dev["manifest_sha256"] == original["manifest_sha256"] == cohort["manifest_sha256"]
    assert dev["pairs_sha256"] == original["pairs_sha256"] == cohort["pairs_sha256"]
    assert original["dev_ids"] == [r["id"] for r in dev["rows"]]
    assert original["dev_audio_sha256"] == [r["audio_sha256"] for r in dev["rows"]]
    best = None
    for index, trial in enumerate(original["trials"]):
        saved = read(artifacts / f"matched-dev110-bounded-llm.trial-{index}.json")
        assert [r["id"] for r in saved["rows"]] == original["dev_ids"]
        assert [r["audio_sha256"] for r in saved["rows"]] == original["dev_audio_sha256"]
        assert all(r["split"] == "dev" for r in saved["rows"])
        assert [(r["reference"], r["target_terms"]) for r in saved["rows"]] == [
            (r["reference"], r["target_terms"]) for r in dev["rows"]
        ]
        check_summary(saved)
        assert saved["summary"] == trial["summary"] and saved["failures"] == trial["failures"]
        negative = saved["summary"]["negative"]
        admissible = saved["state"] == "complete" and all(
            negative[method][metric] <= min(negative[baseline][metric] for baseline in FIELDS[:2])
            for method in FIELDS[2:]
            for metric in ("false_terms", "word_errors")
        )
        score = saved["summary"]["all"][FIELDS[3]]
        objective = [score["term_hits"] - 2 * score["false_terms"], -score["word_errors"]]
        assert trial["admissible"] == admissible and trial["objective"] == objective
        assert trial["config"]["min_phone_coverage"] == (0.5, 0.15, 0.05)[index // 2]
        assert trial["config"]["max_phone_distance"] == (0.2, 0.3)[index % 2]
        if admissible and (best is None or objective > best["objective"]):
            best = trial
    assert len(original["trials"]) == 6 and best["config"] == original["config"]
    for report in reports.values():
        assert report["config"] == original["config"]
        assert (
            digest(report["frozen"])
            == report["frozen_sha256"]
            == FREEZES["matched-frozen-dev110.json"]
        )
        for stage in ("asr", "phones"):
            observed = sorted(
                {canonical(r["input_provenance"][stage]["identity"]) for r in report["rows"]}
            )
            assert observed == original["identities"][stage]
        if report["split"] == "test":
            assert not set(original["dev_ids"]) & {r["id"] for r in report["rows"]}
            assert not set(original["dev_audio_sha256"]) & {
                r["audio_sha256"] for r in report["rows"]
            }
    return {
        "DEV_rows": 110,
        "grid_trials": 6,
        "original_freeze_utc": original["frozen_at_utc"],
        "settings_unchanged": True,
    }


def differences(report):
    phone_only, no_phone_only, changed = [], [], []
    for row in report["rows"]:
        a, b = row[FIELDS[2]]["text"], row[FIELDS[3]]["text"]
        if a != b:
            changed.append(row["id"])
        for term in dict.fromkeys(row["target_terms"]):
            if contains(b, term) and not contains(a, term):
                phone_only.append([row["id"], term])
            if contains(a, term) and not contains(b, term):
                no_phone_only.append([row["id"], term])
    return {
        "changed_rows": changed,
        "phone_only_targets": phone_only,
        "no_phone_only_targets": no_phone_only,
    }


def check_receipts(artifacts, reports):
    costs = []
    for path in (artifacts / "chat-cache").glob("*.json"):
        receipt = read(path)
        assert path.stem == receipt["request_sha256"]
        assert canonical(receipt["response"]) == receipt["response_sha256"]
        assert receipt["response"]["model"] == "openai/gpt-4.1-mini"
        costs.append(Decimal(str(receipt["response"]["cost_usd"])))
    assert len(costs) == 99 and sum(costs) == Decimal("0.0240312")
    for report in reports.values():
        for field in (FIELDS[2], FIELDS[3], "app_" + FIELDS[2], "app_" + FIELDS[3]):
            saved = report["summary"]["all"][field]
            events = [e for row in report["rows"] for e in row[field]["chat_events"]]
            assert saved["llm_requests"] == len(events)
            assert saved["cached_llm_requests"] == sum(e["cache_hit"] for e in events)
            times = {}
            for event in events:
                receipt = read(artifacts / "chat-cache" / (event["key"] + ".json"))
                times[event["key"]] = receipt["response"]["latency_ms"]
                assert times[event["key"]] == event.get(
                    "network_ms", event.get("historical_network_ms")
                )
            assert saved["unique_recorded_model_calls"] == len(times)
            assert saved["historical_network_p50_ms"] == (
                statistics.median(times.values()) if times else None
            )
            assert saved["median_stage_latency_ms"] == statistics.median(
                row[field]["latency_ms"] for row in report["rows"]
            )
    return {"completed_receipts": len(costs), "recorded_cost_usd": str(sum(costs))}


def run(artifacts=ARTIFACTS):
    reports = {}
    for name, (count, sha) in REPORTS.items():
        assert digest(artifacts / name) == sha
        report = read(artifacts / name)
        assert report["state"] == "complete" and report["failures"] == []
        assert len(report["rows"]) == count
        reports[name] = report
    result = {
        "protocol": check_freezes(artifacts, reports),
        "receipts": check_receipts(artifacts, reports),
        "reports": {},
    }
    cache = ExactReplies(artifacts / "chat-cache")
    for name, report in reports.items():
        prepared = prepared_rows(report)
        frozen = read(artifacts / "matched-frozen-dev110.json")
        assert {canonical(asdict(p[4])) for p in prepared} <= set(frozen["allowed_context_sha256"])
        result["reports"][name] = {
            "sha256": digest(artifacts / name),
            "independent_scores": check_summary(report),
            "replay": check_replay(report, prepared, cache),
            "differences": differences(report),
        }
    result["exact_request_keys_reconstructed"] = len(set(cache.keys))
    result["fresh_calls"] = 0
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.resolve().is_relative_to(
        Path("D:/contextvoice-data").resolve()
    ):
        parser.error("use a new output under D:/contextvoice-data")
    result = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
