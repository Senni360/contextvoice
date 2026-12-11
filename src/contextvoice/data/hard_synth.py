"""Fresh, fixed-context coding dictation; CPU Kokoro, no downloads or paid calls."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from contextvoice.config_paths import default_data_root

from .synth_assets import json_write, sha256
from .synth_audio import VOICES, KokoroCPU
from .synth_context import spoken_form, term_pattern

VERSION = "hard-synth-v1"
SEED = 20261013
DEFAULT_ROOT = default_data_root() / "datasets/s2-hard-synth"
DEFAULT_MODELS = default_data_root() / "models/kokoro"
MODES = ("rate", "noise", "reverb", "noise-reverb")

# Inventories are defined once per fictional project, before authoring requests.
# No pilot/full requests or repo contexts are used. Sources and template families
# are disjoint across DEV/TEST; English vocabulary and TTS voices are shared.
SOURCES = (
    ("trace-desk", "dev", "Trace collection and sampling dashboard", (
        "TraceEnvelope", "SpanSampler", "flush_pending_spans", "TracePanel.tsx",
        "SamplingBudget", "TraceClock", "merge_span_batches", "TraceStore",
        "SpanFilter", "TraceCursor", "encode_trace_header", "TraceWorker.py")),
    ("draft-pad", "dev", "Offline document editor with revision history", (
        "DraftSnapshot", "RevisionBuffer", "restore_local_draft", "DraftShelf.tsx",
        "CursorAnchor", "RevisionClock", "merge_draft_sections", "DraftStore",
        "SelectionRange", "DraftCursor", "encode_revision_patch", "DraftWorker.py")),
    ("job-lane", "dev", "Background job scheduling and retries", (
        "JobEnvelope", "RetryBudget", "release_job_lease", "QueueBoard.tsx",
        "LeaseToken", "QueueClock", "merge_retry_batches", "JobStore",
        "PriorityBand", "QueueCursor", "encode_job_header", "QueueWorker.py")),
    ("invoice-bay", "test", "Invoice settlement and payment reconciliation", (
        "InvoiceEnvelope", "SettlementWindow", "reconcile_payment_rows", "InvoiceDock.tsx",
        "PaymentToken", "SettlementClock", "merge_invoice_batches", "InvoiceStore",
        "CurrencyBand", "InvoiceCursor", "encode_payment_header", "InvoiceWorker.py")),
    ("frame-vault", "test", "Media transcoding and thumbnail indexing", (
        "FrameEnvelope", "ThumbnailBudget", "restore_frame_index", "MediaShelf.tsx",
        "CodecProfile", "PlaybackClock", "merge_frame_batches", "FrameStore",
        "ResolutionBand", "FrameCursor", "encode_media_header", "MediaWorker.py")),
    ("slot-bridge", "test", "Calendar synchronization across time zones", (
        "SlotEnvelope", "TimezoneWindow", "reconcile_calendar_rows", "CalendarDock.tsx",
        "MeetingToken", "ScheduleClock", "merge_slot_batches", "SlotStore",
        "AvailabilityBand", "SlotCursor", "encode_meeting_header", "CalendarWorker.py")),
)

# These fixed distractors also make ordinary-word negatives useful for TermFA.
DISTRACTORS = (("Claude", "cloud"), ("Rich", "rich"),
               ("useState", "use state"), ("Clause", "clause"))
TEMPLATES = {
    "dev": (
        "Um, follow {a} through {b}, and show me where the value first goes missing.",
        "Could we, uh, keep {a} separate from {b} until the last step finishes?",
        "I think {a} fires twice; no, wait, check {b} before changing the retry count.",
        "Uh, the cloud backup finished, but the local copy still has yesterday's date.",
        "Start with {a}, pause there for a second, then inspect the output of {b}.",
        "Well, {a} looks right on its own, but it changes after {b} runs again.",
        "Please add a regression for {a}; I mean the path that also touches {b}.",
        "We use state maps for the route, um, and the shaded roads are hard to read.",
        "Okay, move the check in {a} earlier, before we pass anything into {b}.",
        "Keep {a} as it is for now; uh, just make {b} report the missing value.",
        "The slow bit seems to be {a}, or maybe {b}; time both on the same input.",
        "The soup is a bit rich, actually, so add some water before serving it.",
        "Hmm, compare the empty case in {a} with the first result from {b}.",
        "Let's undo the last edit to {a} and try the smaller change in {b} instead.",
        "After the restart, {a} gets stuck; can you log what {b} returns just once?",
        "Read the second clause aloud, uh, especially the part about delivery dates.",
    ),
    "test": (
        "Hang on, when {a} times out, does {b} still keep the old entry around?",
        "Before you send this, um, make {a} reject what {b} cannot safely read.",
        "I was going to replace {a}; actually, leave it and fix the boundary in {b}.",
        "There was a cloud over the hills, you know, just before the rain started.",
        "Can {a} finish without waiting for {b}? Uh, check the cancellation path too.",
        "For the next patch, wrap {a} around {b}, but only while the request is open.",
        "Something between {a} and {b} drops the last item; find the earliest mismatch.",
        "For this trip we use state roads, well, except for the bridge near the coast.",
        "Hmm, explain why {a} accepts this when {b} already marked it as invalid.",
        "On a fresh session, {a} should recover before {b}; verify that order please.",
        "Make the warning from {a} mention {b}, uh, without printing the whole payload.",
        "The sauce tastes rich now, but, um, let it cool before adding more salt.",
        "Do one more run with {a} disabled and {b} enabled, then swap them around.",
        "No, sorry, not the happy path; exercise {a} when {b} has no entries left.",
        "If {a} returns early, well, make sure the cleanup in {b} still happens.",
        "That clause refers to next month's rent, I think, rather than the deposit.",
    ),
}
NEGATIVES = {3, 7, 11, 15}


@dataclass(frozen=True)
class Request:
    id: str
    source_id: str
    family: str
    category: str
    split: str
    text: str
    spoken: str
    target_terms: tuple[str, ...]


def context_definitions() -> dict[str, dict]:
    """Fixed, source-level authored context; never filtered to a clip's targets."""
    contexts = {}
    for source_id, _, summary, inventory in SOURCES:
        terms = [{"text": text, "spoken_forms": [spoken_form(text)], "weight": 1.0,
                  "kind": "file" if "." in text else "identifier",
                  "source": f"authored-source:{source_id}"} for text in inventory]
        terms.extend({"text": text, "spoken_forms": [spoken], "weight": 1.0,
                      "kind": "proper_noun" if text in {"Claude", "Rich"} else "identifier",
                      "source": "authored-source:shared-adversarial-distractors"}
                     for text, spoken in DISTRACTORS)
        contexts[source_id] = {"summary": summary,
                               "snippets": ["Project inventory: " + ", ".join(inventory),
                                            "Other available terms: Claude, Rich, useState, Clause"],
                               "terms": terms}
    return contexts


def requests() -> list[Request]:
    contexts = context_definitions()
    result = []
    for source_index, (source_id, split, _, inventory) in enumerate(SOURCES):
        for index, template in enumerate(TEMPLATES[split]):
            a = inventory[(index + source_index) % len(inventory)]
            b = inventory[(index + source_index + 5) % len(inventory)]
            text = template.format(a=a, b=b)
            # Give repeated negative families a natural source-specific qualifier.
            if index in NEGATIVES:
                qualifier = ("One more thing", "By the way", "Also")[source_index % 3]
                text = qualifier + ", " + text[0].lower() + text[1:]
            terms = contexts[source_id]["terms"]
            targets = tuple(t["text"] for t in terms if term_pattern(t["text"]).search(text))
            spoken = text
            for term in sorted(terms, key=lambda t: -len(t["text"])):
                spoken = term_pattern(term["text"]).sub(lambda _, t=term: t["spoken_forms"][0],
                                                       spoken)
            result.append(Request(f"hard-{source_id}-{index:02}", source_id,
                                  f"{split}-family-{index:02}",
                                  "negative" if index in NEGATIVES else "positive",
                                  split, text, spoken, targets))
    return result


def recipe(index: int, seed: int = SEED) -> dict:
    import numpy as np

    rng = np.random.default_rng(seed + index)
    cycle, slot = divmod(index, len(VOICES))
    return {"voice": VOICES[(slot + cycle) % len(VOICES)],
            "speed": round(float(rng.uniform(.78, 1.32)), 5),
            "mode": MODES[(slot + 2 * cycle + cycle // 4) % len(MODES)],
            "snr_db": round(float(rng.uniform(10, 18)), 3),
            "reverb_decay_ms": round(float(rng.uniform(120, 280)), 3),
            "reverb_mix": round(float(rng.uniform(.25, .45)), 4),
            "seed": seed + index}


def augment(samples, sample_rate: int, settings: dict):
    """Seeded colored room noise and decaying multi-tap synthetic reverberation."""
    from math import gcd

    import numpy as np
    from scipy.signal import fftconvolve, resample_poly

    if not isinstance(sample_rate, int) or sample_rate < 1:
        raise ValueError("Invalid sample rate")
    signal = np.array(samples, dtype=np.float32, copy=True)
    if signal.ndim != 1 or not signal.size or not np.isfinite(signal).all():
        raise ValueError("TTS must return finite, nonempty mono audio")
    if not np.any(signal):
        raise ValueError("TTS returned silence")
    if sample_rate != 16000:
        factor = gcd(sample_rate, 16000)
        signal = resample_poly(signal, 16000 // factor, sample_rate // factor).astype(np.float32)
    rng = np.random.default_rng(settings["seed"])
    if settings["mode"] not in MODES:
        raise ValueError("Unknown condition")
    if "reverb" in settings["mode"]:
        decay = settings["reverb_decay_ms"] / 1000
        response = np.zeros(round(decay * 3 * 16000), dtype=np.float32)
        times = np.arange(.017, decay * 3, .013)
        taps = np.round((times + rng.uniform(-.003, .003, times.size)) * 16000).astype(int)
        gains = np.exp(-times / decay) * rng.uniform(.5, 1, times.size)
        # Jitter can put the last tap beyond the retained three-decay tail.
        retained = (taps >= 0) & (taps < response.size)
        response[taps[retained]] = gains[retained]
        response /= max(float(np.sqrt(np.sum(response ** 2))), 1e-9)
        wet = fftconvolve(signal, response).astype(np.float32)
        dry = np.pad(signal, (0, wet.size - signal.size))
        signal = dry + settings["reverb_mix"] * wet
    if "noise" in settings["mode"]:
        white = rng.normal(size=signal.size)
        low = fftconvolve(white, np.ones(31) / 31, mode="same")
        noise = .45 * white + 1.5 * low
        rms = float(np.sqrt(np.mean(signal.astype(np.float64) ** 2)))
        noise *= rms / (10 ** (settings["snr_db"] / 20) * np.sqrt(np.mean(noise ** 2)))
        signal += noise.astype(np.float32)
    peak = float(np.max(np.abs(signal)))
    if peak > .95:
        signal *= .95 / peak
    return signal.astype(np.float32)


def _jsonl(rows) -> str:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)


def _publish_manifest(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(_jsonl(rows), encoding="utf-8", newline="\n")
    temporary.replace(path)


def plan() -> dict:
    specs = requests()
    return {"version": VERSION, "clips": len(specs),
            "splits": dict(Counter(s.split for s in specs)),
            "categories": dict(Counter(s.category for s in specs)),
            "sources": {source: split for source, split, _, _ in SOURCES},
            "voices": list(VOICES), "conditions": list(MODES), "cost_usd": 0,
            "context_policy": "fixed-authored-project-with-adversarial-distractors",
            "prompt_policy": "deliberately-context-conditioned-authored-requests",
            "target_selection_label": "deliberately-target-selected synthetic scenarios; "
                                      "context fixed across clips, not production/live context",
            "holdout_scope": "fictional-source-and-request-family-disjoint; not human speech"}


def build_dataset(root: Path = DEFAULT_ROOT, *, models: Path = DEFAULT_MODELS,
                  seed: int = SEED, tts=None, run: Path | None = None) -> dict:
    """Resume matching builds; validate before READY; reuse model files read-only."""
    import soundfile as sf
    from filelock import FileLock

    root = Path(root)
    models = Path(models)
    specs = requests()
    contexts = context_definitions()
    definition = {"plan": plan(), "requests": [s.__dict__ for s in specs],
                  "contexts": contexts, "recipes": [recipe(i, seed) for i in range(len(specs))]}
    definition_hash = hashlib.sha256(json.dumps(definition, sort_keys=True).encode()).hexdigest()
    assets = {} if tts is not None else {
        name: sha256(models / name) for name in ("kokoro-v1.0.onnx", "voices-v1.0.bin")}
    config = {"version": VERSION, "definition_sha256": definition_hash,
              "seed": seed, "assets_sha256": assets,
              "tts": "injected-test-adapter" if tts is not None else "KokoroCPU",
              "license": "Authored prompts; Kokoro Apache-2.0; kokoro-onnx MIT",
              "upstream": "https://huggingface.co/hexgrad/Kokoro-82M",
              "cost_usd": 0}
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / "build.lock"), timeout=0):
        config_path = root / "build.json"
        if config_path.exists():
            if json.loads(config_path.read_text(encoding="utf-8")) != config:
                raise ValueError("Build configuration changed; use a new dataset directory")
        else:
            if any(root.iterdir()) and any(p.name != "build.lock" for p in root.iterdir()):
                raise ValueError("Refusing to adopt a nonempty dataset directory")
            json_write(config_path, config)
        for directory in ("audio", "contexts", "recipes"):
            (root / directory).mkdir(exist_ok=True)
        for source_id, context in contexts.items():
            path = root / "contexts" / f"{source_id}.json"
            if path.exists() and json.loads(path.read_text(encoding="utf-8")) != context:
                raise ValueError("Existing source context changed")
            if not path.exists():
                json_write(path, context)
        json_write(root / "definition.json", definition)
        json_write(root / "READY.json", {"ready": False, "expected_clips": len(specs)})
        rows = []
        started = time.perf_counter()
        generated = 0
        for index, spec in enumerate(specs):
            settings = recipe(index, seed)
            wav = root / "audio" / f"{spec.id}.wav"
            sidecar_path = root / "recipes" / f"{spec.id}.json"
            binding = {"request": {**spec.__dict__, "target_terms": list(spec.target_terms)},
                       "audio_recipe": settings}
            if wav.exists() and sidecar_path.exists():
                sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
                if any(sidecar.get(k) != v for k, v in binding.items()):
                    raise ValueError(f"Clip definition changed: {spec.id}")
                if sidecar["wav_sha256"] != sha256(wav):
                    raise ValueError(f"Existing audio changed: {spec.id}")
            else:
                if tts is None:
                    tts = KokoroCPU(models, threads=2)
                audio, rate = tts.create(spec.spoken, voice=settings["voice"],
                                         speed=settings["speed"])
                audio = augment(audio, rate, settings)
                temporary = wav.with_suffix(".tmp.wav")
                sf.write(temporary, audio, 16000, subtype="PCM_16")
                temporary.replace(wav)
                sidecar = {**binding, "wav_sha256": sha256(wav),
                           "duration_s": len(audio) / 16000}
                json_write(sidecar_path, sidecar)
                generated += 1
            rows.append({"id": spec.id, "audio": f"audio/{spec.id}.wav",
                         "text": spec.text, "spoken": spec.spoken,
                         "target_terms": list(spec.target_terms), "context_id": spec.source_id,
                         "speaker": settings["voice"], "split": spec.split,
                         "source": "synth-kokoro-hard-authored", "duration_s": sidecar["duration_s"]})
            _publish_manifest(root / "manifest.jsonl", rows)
            if run is not None:
                json_write(Path(run) / "progress.json", {"completed": len(rows),
                           "expected": len(specs), "generated_this_run": generated,
                           "elapsed_s": round(time.perf_counter() - started, 3)})
        summary = validate_dataset(root)
        summary.update({"build_elapsed_s": round(time.perf_counter() - started, 3),
                        "generated_this_run": generated, "cost_usd": 0,
                        "providers": getattr(tts, "providers", [])})
        json_write(root / "READY.json", summary)
        if run is not None:
            json_write(Path(run) / "summary.json", summary)
        return summary


def validate_dataset(root: Path = DEFAULT_ROOT) -> dict:
    """Check eval compatibility, split contracts, references, hashes and actual WAVs."""
    import numpy as np
    import soundfile as sf

    from contextvoice.eval.manifest import load_context, load_manifest

    root = Path(root)
    dataset = load_manifest(root / "manifest.jsonl")
    specs = requests()
    if [u.id for u in dataset] != [s.id for s in specs]:
        raise ValueError("Incomplete or reordered dataset")
    config = json.loads((root / "build.json").read_text(encoding="utf-8"))
    for source_id, expected in context_definitions().items():
        path = root / "contexts" / f"{source_id}.json"
        load_context(path)
        if json.loads(path.read_text(encoding="utf-8")) != expected:
            raise ValueError("Source context changed")
    durations = []
    voices, modes, voice_modes = Counter(), Counter(), Counter()
    total_bytes = 0
    for index, (utterance, spec) in enumerate(zip(dataset, specs, strict=True)):
        settings = recipe(index, config["seed"])
        if (utterance.text != spec.text or utterance.spoken != spec.spoken
                or utterance.target_terms != spec.target_terms or utterance.split != spec.split
                or utterance.context_id != spec.source_id or utterance.speaker != settings["voice"]
                or utterance.audio != f"audio/{spec.id}.wav"):
            raise ValueError(f"Manifest reference changed: {spec.id}")
        sidecar = json.loads((root / "recipes" / f"{spec.id}.json").read_text(encoding="utf-8"))
        expected_request = {**spec.__dict__, "target_terms": list(spec.target_terms)}
        if (sidecar["request"] != expected_request or sidecar["audio_recipe"] != settings
                or sidecar["wav_sha256"] != sha256(utterance.audio_path)):
            raise ValueError(f"Audio or recipe changed: {spec.id}")
        info = sf.info(utterance.audio_path)
        signal, rate = sf.read(utterance.audio_path, dtype="float32")
        if (rate != 16000 or info.channels != 1 or info.subtype != "PCM_16"
                or not np.isfinite(signal).all() or not signal.size or not np.any(signal)
                or np.max(np.abs(signal)) > .9501):
            raise ValueError(f"Invalid physical audio: {spec.id}")
        duration = signal.size / rate
        if duration != sidecar["duration_s"] or duration != utterance.duration_s:
            raise ValueError(f"Duration mismatch: {spec.id}")
        durations.append(duration)
        total_bytes += utterance.audio_path.stat().st_size
        voices[utterance.speaker] += 1
        modes[settings["mode"]] += 1
        voice_modes[f"{utterance.speaker}/{settings['mode']}"] += 1
    texts = [s.text.casefold() for s in specs]
    if len(set(texts)) != len(texts):
        raise ValueError("Duplicate requests")
    return {**plan(), "ready": True, "manifest": str(root / "manifest.jsonl"),
            "manifest_sha256": dataset.sha256, "audio_seconds": round(sum(durations), 3),
            "audio_bytes": total_bytes, "target_occurrences": sum(len(s.target_terms) for s in specs),
            "distinct_targets": len({t for s in specs for t in s.target_terms}),
            "voices": dict(voices), "conditions": dict(modes), "voice_conditions": dict(voice_modes),
            "acoustic_accuracy": "unmeasured", "human_speech_realism": "unmeasured"}
