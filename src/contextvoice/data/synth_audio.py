"""Kokoro on an explicitly CPU-only ONNX session; seeded light augmentations."""
from __future__ import annotations

from pathlib import Path

VOICES = ("af_bella", "af_heart", "af_sarah", "am_adam", "am_michael", "bf_emma", "bm_george", "bf_isabella")


class KokoroCPU:
    def __init__(self, model_dir: Path, threads: int = 4):
        import onnxruntime as ort
        from kokoro_onnx import Kokoro

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(model_dir / "kokoro-v1.0.onnx"),
                                       sess_options=options, providers=["CPUExecutionProvider"])
        self.engine = Kokoro.from_session(session, str(model_dir / "voices-v1.0.bin"))
        self.providers = session.get_providers()

    def create(self, text: str, voice: str, speed: float):
        lang = "en-gb" if voice.startswith("b") else "en-us"
        return self.engine.create(text, voice=voice, speed=speed, lang=lang)


def recipe(index: int, seed: int, *, version: int = 2) -> dict:
    import numpy as np
    rng = np.random.default_rng(seed + index)
    if version not in (1, 2):
        raise ValueError("Unknown audio recipe version")
    # Rotate conditions between voice cycles so speaker identity does not predict noise.
    condition = index if version == 1 else index + index // len(VOICES)
    mode = ("clean", "noise", "room", "noise-room")[condition % 4]
    return {"voice": VOICES[index % len(VOICES)], "speed": round(float(rng.uniform(.94, 1.06)), 5),
            "mode": mode, "snr_db": round(float(rng.uniform(26, 36)), 3),
            "room_delay_ms": round(float(rng.uniform(18, 45)), 3), "seed": seed + index}


def augment(audio, sample_rate: int, settings: dict):
    import numpy as np
    from scipy.signal import resample_poly

    if sample_rate <= 0:
        raise ValueError("Invalid sample rate")
    signal = np.asarray(audio, dtype=np.float32)
    if signal.ndim != 1 or not len(signal) or not np.isfinite(signal).all():
        raise ValueError("TTS must return finite, nonempty mono audio")
    if sample_rate != 16000:
        from math import gcd
        factor = gcd(sample_rate, 16000)
        signal = resample_poly(signal, 16000 // factor, sample_rate // factor).astype(np.float32)
    if "room" in settings["mode"]:
        dry = signal.copy()
        delay = int(settings["room_delay_ms"] * 16)
        for multiple, gain in ((1, .10), (2, .05), (3, .025)):
            offset = delay * multiple
            if offset < len(signal):
                signal[offset:] += gain * dry[:-offset]
    if "noise" in settings["mode"]:
        rng = np.random.default_rng(settings["seed"])
        rms = float(np.sqrt(np.mean(signal.astype(np.float64) ** 2)))
        signal += rng.normal(0, rms / 10 ** (settings["snr_db"] / 20), len(signal)).astype(np.float32)
    peak = float(np.max(np.abs(signal)))
    if peak > .95:
        signal *= .95 / peak
    return signal.astype(np.float32)
