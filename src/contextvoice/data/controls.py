"""Offline CPU controls builder. No downloads, GPU sessions, or paid services."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from contextvoice.config_paths import default_data_root

from .controls_corpus import (
    ABLATIONS,
    MANIFEST_FIELDS,
    VERSION,
    context_definitions,
    corpus_specs,
    definition_hash,
)

DEFAULT_ROOT = default_data_root() / "datasets/coding-controls"
DEFAULT_MODELS = default_data_root() / "models/kokoro"
DEFAULT_RUN = default_data_root() / "runs/data-controls"
SEED = 20261012
SNR_DB = 18.0


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8", newline="\n")
    # Windows antivirus/indexers can hold a just-published manifest briefly.
    for attempt in range(7):
        try:
            temp.replace(path)
            break
        except PermissionError:
            if attempt == 6:
                raise
            time.sleep(0.02 * 2**attempt)


def write_json(path: Path, data) -> None:
    atomic_text(path, json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def jsonl(rows) -> str:
    return "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class KokoroCPU:
    """Create one explicit sequential CPU session with at most two intra-op threads."""

    def __init__(self, models: Path = DEFAULT_MODELS, threads: int = 2):
        if isinstance(threads, bool) or threads not in (1, 2):
            raise ValueError("Kokoro CPU threads must be 1 or 2")
        import onnxruntime as ort
        from kokoro_onnx import Kokoro

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        session = ort.InferenceSession(
            str(models / "kokoro-v1.0.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.kokoro = Kokoro.from_session(session, str(models / "voices-v1.0.bin"))
        self.provenance = {
            "engine": "synthetic-Kokoro",
            "providers": session.get_providers(),
            "intra_op_threads": threads,
            "inter_op_threads": 1,
            "execution": "sequential",
            "model_sha256": sha256(models / "kokoro-v1.0.onnx"),
            "voices_sha256": sha256(models / "voices-v1.0.bin"),
            "packages": {
                p: version(p) for p in ("kokoro-onnx", "onnxruntime", "numpy", "soundfile", "scipy")
            },
            "python": platform.python_version(),
        }

    def synthesize(self, spec):
        lang = "en-gb" if spec.voice.startswith("b") else "en-us"
        return self.kokoro.create(spec.spoken, voice=spec.voice, speed=spec.speed, lang=lang)


def mono16k(samples, rate):
    from math import gcd

    import numpy as np
    from scipy.signal import resample_poly

    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise ValueError("synthesizer returned invalid mono audio")
    if rate <= 0:
        raise ValueError("invalid sample rate")
    if rate != 16000:
        divisor = gcd(rate, 16000)
        audio = resample_poly(audio, 16000 // divisor, rate // divisor).astype(np.float32)
    return audio


def add_noise(audio, group_id: str):
    """Seeded white noise, 18 dB SNR using whole-clip RMS; preserve length."""
    import numpy as np

    seed = int.from_bytes(hashlib.sha256(f"{SEED}:{group_id}".encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(len(audio)).astype(np.float32)
    rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float64)))))
    if rms <= 0:
        raise ValueError("cannot add calibrated noise to silent speech")
    noise *= rms / (10 ** (SNR_DB / 20)) / float(np.sqrt(np.mean(noise.astype(float) ** 2)))
    result = audio + noise
    return result / max(1.0, float(np.max(np.abs(result))) / 0.99)


def manifest_row(spec, condition: str, ablation: str = "project") -> dict:
    row = {
        "id": f"{spec.group_id}-{condition}",
        "audio": f"audio/{spec.group_id}-{condition}.wav",
        "text": spec.text,
        "spoken": spec.spoken,
        "context_id": ablation,
        "target_terms": list(spec.target_terms),
        "source": "synthetic-Kokoro",
        "speaker": spec.voice,
        "split": spec.split,
    }
    assert row.keys() == MANIFEST_FIELDS
    return row


def validate_audio(path: Path) -> dict:
    import numpy as np
    import soundfile as sf

    audio, rate = sf.read(path, dtype="float32")
    info = sf.info(path)
    if (
        rate != 16000
        or audio.ndim != 1
        or not len(audio)
        or not np.isfinite(audio).all()
        or not np.any(audio)
        or info.subtype != "PCM_16"
    ):
        raise ValueError(f"invalid control WAV: {path.name}")
    return {
        "duration_s": len(audio) / rate,
        "sample_rate": rate,
        "frames": len(audio),
        "channels": 1,
        "subtype": info.subtype,
        "audio_sha256": sha256(path),
    }


def _publish(
    root: Path, run_dir: Path, completed: list[dict], engine: dict, started: float, status: str
) -> dict:
    rows = [entry["manifest"] for entry in completed]
    # Same IDs/audio/splits in all four manifests; only context_id varies.
    for ablation in ABLATIONS:
        paired = [{**row, "context_id": ablation} for row in rows]
        atomic_text(root / f"manifest.{ablation}.jsonl", jsonl(paired))
    atomic_text(root / "manifest.jsonl", jsonl(rows))
    metadata = [{k: v for k, v in entry.items() if k != "manifest"} for entry in completed]
    atomic_text(root / "metadata.jsonl", jsonl(metadata))
    summary = {
        "status": status,
        "updated_at": datetime.now(UTC).isoformat(),
        "completed_clips": len(rows),
        "planned_clips": 250,
        "unique_utterances": len({e["group_id"] for e in completed}),
        "duration_s": sum(e["duration_s"] for e in completed),
        "by_category": dict(Counter(e["category"] for e in completed)),
        "by_condition": dict(Counter(e["condition"] for e in completed)),
        "by_split": dict(Counter(e["split"] for e in completed)),
        "by_voice": dict(Counter(e["speaker"] for e in completed)),
        "clean_negatives": sum(
            e["condition"] == "clean" and e["category"] != "positive" for e in completed
        ),
        "elapsed_s": time.perf_counter() - started,
        "spend_usd": 0,
        "gpu_used": False,
        "asr_quality": "not measured",
    }
    write_json(root / "summary.json", summary)
    write_json(
        root / "provenance.json",
        {
            "version": VERSION,
            "definition_sha256": definition_hash(),
            "seed": SEED,
            "noise": {"type": "white Gaussian", "snr_db": SNR_DB, "rms": "whole clip"},
            "engine": engine,
            "summary": summary,
            "source": "synthetic-Kokoro",
            "human_recordings": False,
            "text_origin": "original deterministic template definitions; no LLM calls",
            "contexts_origin": "fixed fictional corpus project/garden definitions; no reference snippets",
            "licenses": {
                "templates_and_metadata": "CC0-1.0",
                "kokoro_weights": "Apache-2.0",
                "kokoro_model_card": "https://huggingface.co/hexgrad/Kokoro-82M",
                "onnx_release": "https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0",
                "kokoro_onnx_runtime": "MIT",
                "runtime_license": "https://github.com/thewh1teagle/kokoro-onnx/blob/main/LICENSE",
                "note": "Generated audio is synthetic; model licensing does not establish human voice consent.",
            },
            "limitations": [
                "TTS is not human speech",
                "synthetic noise is not a room recording",
                "exact waveform reproducibility requires matching model/package/runtime versions",
                "no ASR or resolver false-insertion rate measured by this builder",
            ],
        },
    )
    atomic_text(
        run_dir / "progress.md",
        f"# Coding controls progress\n\nStatus: {status}\n\n"
        f"Completed: {len(rows)}/250 clips; {summary['unique_utterances']} distinct utterances.\n"
        f"Duration: {summary['duration_s']:.3f} seconds.\n"
        f"Categories: {summary['by_category']}\nConditions: {summary['by_condition']}\n"
        f"Clean negatives: {summary['clean_negatives']}\n"
        f"Manifest: {root / 'manifest.jsonl'}\n"
        f"Paired manifests: manifest.{{none,unrelated,project,homophones}}.jsonl\n"
        f"Updated: {summary['updated_at']}\n\nCPU only; $0. ASR quality not measured.\n",
    )
    return summary


def build_controls(
    root: Path = DEFAULT_ROOT,
    *,
    models: Path = DEFAULT_MODELS,
    run_dir: Path = DEFAULT_RUN,
    limit: int | None = None,
    threads: int = 2,
    synthesizer=None,
) -> dict:
    """Incrementally publish usable clips; resume only compatible, hash-verified output.

    ``limit`` caps *published WAVs*, not utterances. ``synthesizer`` is a test seam.
    Stop at 20 for an early handoff; run again without limit to finish the same corpus.
    """
    import soundfile as sf
    from filelock import FileLock

    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError("limit must be a positive clip count")
    if threads not in (1, 2) or isinstance(threads, bool):
        raise ValueError("threads must be 1 or 2")
    root, run_dir, models = Path(root), Path(run_dir), Path(models)
    root.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".controls.lock"), timeout=0):
        expected = definition_hash()
        if (root / "provenance.json").exists():
            prior = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
            if (
                prior["definition_sha256"] != expected
                or prior.get("seed") != SEED
                or prior.get("noise", {}).get("snr_db") != SNR_DB
            ):
                raise ValueError("corpus definitions changed; use a new output directory")
        started = time.perf_counter()
        engine = synthesizer or KokoroCPU(models, threads)
        if (root / "provenance.json").exists() and prior["engine"] != engine.provenance:
            raise ValueError("synthesis provenance changed; use a new output directory")
        contexts = context_definitions()
        for name, context in contexts.items():
            write_json(root / "contexts" / f"{name}.json", context)
        # Requested weightedTerms spelling, without breaking the shared ContextBundle parser.
        write_json(
            root / "context_catalog.json",
            {
                name: {
                    "weightedTerms": context["terms"],
                    "summary": context["summary"],
                    "snippets": context["snippets"],
                }
                for name, context in contexts.items()
            },
        )
        previous = {}
        if (root / "metadata.jsonl").exists():
            previous = {
                r["id"]: r
                for r in map(
                    json.loads, (root / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
                )
            }
        # Validate prior publication before any mutation of manifests on resume.
        for uid, cached in previous.items():
            path = root / "audio" / f"{uid}.wav"
            if path.exists() and validate_audio(path)["audio_sha256"] != cached["audio_sha256"]:
                raise ValueError(f"cached audio hash changed: {uid}")
        # Round-robin families offers broad first-20 coverage across categories and voices.
        specs = corpus_specs()
        families = list(dict.fromkeys(s.family for s in specs))
        ordered = sorted(
            specs, key=lambda s: (int(s.group_id.rsplit("-", 1)[1]), families.index(s.family))
        )
        completed = []
        if not previous:
            _publish(root, run_dir, completed, engine.provenance, started, "running")
        try:
            for spec in ordered:
                clean = None
                for condition in ("clean", "noise"):
                    if limit is not None and len(completed) >= limit:
                        return _publish(
                            root, run_dir, completed, engine.provenance, started, "partial"
                        )
                    row = manifest_row(spec, condition)
                    path = root / row["audio"]
                    cached = previous.get(row["id"])
                    if cached and path.exists():
                        info = validate_audio(path)
                        if info["audio_sha256"] != cached["audio_sha256"]:
                            raise ValueError(f"cached audio hash changed: {row['id']}")
                    else:
                        if clean is None:
                            clean_path = root / manifest_row(spec, "clean")["audio"]
                            if condition == "noise" and clean_path.exists():
                                clean, rate = sf.read(clean_path, dtype="float32")
                            else:
                                samples, rate = engine.synthesize(spec)
                                clean = mono16k(samples, rate)
                                # Both conditions use the same quantized clean source, including resume.
                                import numpy as np

                                clean = np.clip(clean, -1, 32767 / 32768)
                                clean = (
                                    np.floor(clean * 32768).astype(np.int16).astype(np.float32)
                                    / 32768
                                )
                        audio = clean if condition == "clean" else add_noise(clean, spec.group_id)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        temp = path.with_suffix(".tmp.wav")
                        sf.write(temp, audio, 16000, subtype="PCM_16")
                        temp.replace(path)
                        info = validate_audio(path)
                    entry = {
                        **asdict(spec),
                        **info,
                        "id": row["id"],
                        "condition": condition,
                        "speaker": spec.voice,
                        "noise_snr_db": SNR_DB if condition == "noise" else None,
                        "manifest": row,
                    }
                    completed.append(entry)
                    _publish(root, run_dir, completed, engine.provenance, started, "running")
            return _publish(root, run_dir, completed, engine.provenance, started, "complete")
        except BaseException:
            if completed or not previous:
                _publish(root, run_dir, completed, engine.provenance, started, "interrupted")
            raise
