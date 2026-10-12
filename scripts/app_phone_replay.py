"""Verify acoustic-cache provenance before a reference-blind exploratory app replay.

Does not recognize audio. Replay timings exclude historical model inference.
"""

import hashlib
import json
import math
from pathlib import Path

from app_pilot import OUTPUT, ROOT


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    import soundfile as sf

    from contextvoice.app import Pipeline
    from contextvoice.app.pipeline import read_audio
    from contextvoice.fusion import fuse
    from contextvoice.types import ContextBundle, Phone, PhoneSeq, Term, Transcript, WordHyp

    source = ROOT / "runs/phonetics-real/cpu-onnx"
    run = json.loads((source / "run.json").read_text(encoding="utf-8"))
    dataset = Path(run["dataset"])
    assert sha256(dataset / "manifest.jsonl") == run["manifest_sha256"]
    assert sha256(Path(run["model_path"]) / "export_meta.json") == run["model_config_sha256"]
    rows = {
        r["id"]: r
        for r in map(
            json.loads, (dataset / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        )
    }
    verified = []
    for file in sorted((source / "phones").glob("*.json")):
        payload = json.loads(file.read_text(encoding="utf-8"))
        audio_path = dataset / rows[payload["id"]]["audio"]
        assert payload["audio_sha256_format"] == "encoded WAV file bytes"
        assert Path(payload["audio"]).resolve() == audio_path.resolve()
        assert sha256(audio_path) == payload["audio_sha256"]
        assert abs(sf.info(audio_path).duration - payload["duration_s"]) < 1e-6
        for key in ("model_id", "model_revision", "model_config_sha256", "config", "device"):
            assert payload[key] == run[key]
        last_end = 0
        for phone in payload["phones"]["phones"]:
            start, end, probability = phone["start"], phone["end"], phone["prob"]
            assert all(math.isfinite(v) for v in (start, end, probability))
            assert 0 <= last_end <= start < end <= payload["duration_s"]
            assert 0 <= probability <= 1
            last_end = end
        verified.append(payload["id"])
    assert len(verified) == run["clips"]
    clip = json.loads((source / "phones/synth-pytest-0001.json").read_text(encoding="utf-8"))
    # Keep replay anchored to the measured integration pilot, not a later rerun.
    pilot = json.loads((ROOT / "runs/app-integration/pilot-tiny.json").read_text(encoding="utf-8"))
    assert Path(pilot["audio"]).resolve() == Path(clip["audio"]).resolve()
    assert pilot["duration_s"] == clip["duration_s"]
    baseline = pilot["routes"][0]["result"]
    raw = baseline["rich"]["base"]
    transcript = Transcript(**{**raw, "words": [WordHyp(**w) for w in raw["words"]]})
    context = ContextBundle(
        **{**baseline["context"], "terms": [Term(**t) for t in baseline["context"]["terms"]]}
    )
    phones = PhoneSeq(
        **{**clip["phones"], "phones": [Phone(**p) for p in clip["phones"]["phones"]]}
    )

    class CachedASR:
        def transcribe(self, samples, ctx):
            return transcript

    class CachedPhones:
        def recognize(self, samples):
            return phones

    audio, rate = read_audio(clip["audio"])
    p = Pipeline(CachedASR(), phonetic=CachedPhones(), fusion=fuse, use_gpu_lock=False)
    try:
        result = p.transcribe(audio, rate, ctx=context)
    finally:
        p.close()
    report = {
        "source_cache": str(source),
        "verified_clips": len(verified),
        "model_revision": run["model_revision"],
        "manifest_sha256": run["manifest_sha256"],
        "audio_sha256": clip["audio_sha256"],
        "recognized_phone_count": len(phones.phones),
        "historical_phonetics_ms": clip["stage_latency_ms"]["phonetics"],
        "base": transcript.text,
        "rich": result.rich.annotated(),
        "final": result.text,
        "result": result.to_dict(),
        "limitation": "Exploratory cached prediction replay; not fresh E2E recognition latency or a controls benchmark. ASR pilot originally binds path/duration only; acoustic cache byte hashes are independently verified.",
    }
    # Truth is consulted only after predictions, for this one exploratory record.
    report["target_hits"] = sum(t in result.text for t in rows[clip["id"]]["target_terms"])
    report["target_count"] = len(rows[clip["id"]]["target_terms"])
    (OUTPUT / "verified-phone-replay.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "verified_clips",
                    "recognized_phone_count",
                    "historical_phonetics_ms",
                    "base",
                    "final",
                    "target_hits",
                    "limitation",
                )
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
