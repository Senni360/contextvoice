"""Read and independently validate saved real predictions; never run a model."""

import base64
import hashlib
import json
import math
from importlib import metadata
from pathlib import Path
from statistics import median

from contextvoice.asr.whisper import budgeted_context_hints
from contextvoice.types import ContextBundle, Term

BASE = Path(r"D:\contextvoice-data")
RUN = BASE / "runs/phonetics-real"
OUTPUT = BASE / "runs/review-asr-phones2"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit_cache(kind):
    rows = [
        json.loads(line)
        for line in (RUN / f"{kind}-phones.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    ids, hashes, timings = set(), set(), []
    phone_count = 0
    for row in rows:
        assert row["id"] not in ids
        ids.add(row["id"])
        assert sha256(Path(row["audio"])) == row["audio_sha256"]
        hashes.add(row["audio_sha256"])
        previous = 0
        for phone in row["phones"]["phones"]:
            assert phone["symbol"].strip() and phone["symbol"] != "|"
            assert all(math.isfinite(phone[key]) for key in ("start", "end", "prob"))
            assert previous <= phone["start"] < phone["end"] <= row["duration_s"]
            assert 0 <= phone["prob"] <= 1
            previous = phone["end"]
            phone_count += 1
        timings.append(row["stage_latency_ms"]["phonetics"])
    return {
        "clips": len(rows),
        "unique_audio_hashes": len(hashes),
        "phone_runs": phone_count,
        "warm_median_ms": median(timings),
        "wav_hashes_and_phone_contracts_valid": True,
    }


def audit_parity():
    pairs = []
    for b_path in sorted((RUN / "cuda/phones").glob("*.json")):
        b = load(b_path)
        a = load(RUN / "cpu-onnx/phones" / b_path.name)
        assert a["audio_sha256"] == b["audio_sha256"] == sha256(Path(a["audio"]))
        a_phones, b_phones = a["phones"]["phones"], b["phones"]["phones"]
        assert [p["symbol"] for p in a_phones] == [p["symbol"] for p in b_phones]
        boundary_shift = max(
            (
                abs(x[key] - y[key])
                for x, y in zip(a_phones, b_phones, strict=True)
                for key in ("start", "end")
            ),
            default=0,
        )
        pairs.append(
            {"id": a["id"], "phone_runs": len(a_phones), "boundary_shift_s": boundary_shift}
        )
    assert pairs
    return {
        "pairs": len(pairs),
        "identical_symbol_streams": len(pairs),
        "phone_runs": sum(p["phone_runs"] for p in pairs),
        "max_boundary_shift_s": max(p["boundary_shift_s"] for p in pairs),
    }


def audit_vocabulary():
    root = BASE / "models/phonetics"
    original = (
        root
        / "models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/2c733782da5604684829819a5eb744c193fe9398/vocab.json"
    )
    export = (
        root
        / "models--iwillsolvehardestproblem--wav2vec2-xlsr-53-espeak-cv-ft-onnx/snapshots/1bc86aec48933fdced56df9e16bc132152d208e8/vocab.json"
    )
    vocab = load(export)
    mapping = {str(value): key for key, value in load(original).items()}
    assert mapping == vocab["id_to_phoneme"] and len(mapping) == 392
    assert vocab["blank_id"] == 0 and vocab["sample_rate"] == 16000
    return {
        "tokens": len(mapping),
        "all_ids_and_symbols_equal": True,
        "original_vocab_sha256": sha256(original),
        "onnx_vocab_sha256": sha256(export),
    }


def audit_distributions():
    distributions = [metadata.distribution(name) for name in ("onnxruntime", "onnxruntime-gpu")]
    files = [{str(f): f for f in d.files} for d in distributions]
    shared = set(files[0]) & set(files[1])
    native = sorted(path for path in shared if path.endswith((".dll", ".pyd")))
    records = []
    for path in native:
        actual = bytes.fromhex(sha256(Path(distributions[0].locate_file(path))))
        encoded = base64.urlsafe_b64encode(actual).decode().rstrip("=")
        records.append(
            {
                "path": path,
                "matches_record": {
                    d.metadata["Name"]: files[i][path].hash.value == encoded
                    for i, d in enumerate(distributions)
                },
            }
        )
    return {
        "versions": {d.metadata["Name"]: d.version for d in distributions},
        "overlapping_paths": len(shared),
        "native_file_record_checks": records,
    }


def audit_hints():
    import tokenizers
    from faster_whisper import WhisperModel
    from faster_whisper.tokenizer import Tokenizer

    raw = tokenizers.Tokenizer.from_file(str(BASE / "models/whisper/large-v3-turbo/tokenizer.json"))
    wrapped = Tokenizer(raw, multilingual=True, task="transcribe", language="en")
    contexts = [
        ("small", ContextBundle([Term("useState")], summary="React hooks")),
        ("duplicate_prefix", ContextBundle([Term("State"), Term("State"), Term("StateProvider")])),
        (
            "oversized",
            ContextBundle(
                [Term("HugeIdentifier" * 200, weight=100)]
                + [Term(f"HttpAdapterNamespace{i}", weight=64 - i) for i in range(63)],
                summary="summary " * 100,
            ),
        ),
        ("unicode", ContextBundle([Term("命名空间变量" * 8 + str(i)) for i in range(64)])),
    ]
    results = []
    for name, ctx in contexts:
        prompt, hotwords, diagnostics = budgeted_context_hints(ctx, 64, raw)
        previous = wrapped.encode(" " + prompt.strip()) if prompt else []
        from types import SimpleNamespace

        tokens = WhisperModel.get_prompt(
            SimpleNamespace(max_length=448),
            wrapped,
            previous,
            without_timestamps=True,
            hotwords=hotwords,
        )
        assert len(tokens) + 248 <= 448
        results.append(
            {
                "case": name,
                "configured": diagnostics["configured_count"],
                "effective": diagnostics["effective_count"],
                "combined_hint_tokens": diagnostics["combined_hint_tokens"],
                "native_prompt_with_prefix_tokens": len(tokens),
            }
        )
    return results


def audit_asr():
    report = load(BASE / "runs/asr-gpu/gpu-smoke-retry.json")
    assert report["status"] == "success" and report["duration_s"] == 5
    rows = {}
    for name, engine in report["engines"].items():
        checked = 0
        for mode in ("cold", "warm_no_context", "hinted"):
            transcript = engine[mode]
            assert transcript["nbest"] == []
            previous = 0
            for word in transcript["words"]:
                assert all(math.isfinite(word[key]) for key in ("start", "end", "prob"))
                assert 0 <= word["prob"] <= 1
                assert previous <= word["start"] <= word["end"] <= 5
                assert word["alternatives"] == []
                previous = word["start"]
                checked += 1
        assert engine["effective_device"] == "cuda" and not engine["loaded_after_session"]
        assert median(engine["warm_latency_ms"]) == engine["warm_median_ms"]
        rows[name] = {
            "word_hypotheses_checked": checked,
            "cold_adapter_ms": engine["cold"]["latency_ms"],
            "cold_wall_ms": engine["cold_wall_ms"],
            "warm_median_ms": engine["warm_median_ms"],
            "hinted_ms": engine["hinted"]["latency_ms"],
            "native_backend_diagnostics": engine["backend_diagnostics"],
        }
    return rows


def main():
    result = {
        "policy": "Read existing predictions/tokenizer only; no inference, network or GPU calls",
        "pilot": audit_cache("pilot"),
        "controls": audit_cache("controls"),
        "parity": audit_parity(),
        "vocabulary": audit_vocabulary(),
        "onnx_distributions": audit_distributions(),
        "hint_budget": audit_hints(),
        "saved_asr_smoke": audit_asr(),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "cached-evidence-audit.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
