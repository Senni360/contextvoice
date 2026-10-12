"""Real wav2vec2 smoke test, optionally with offline Windows SAPI speech."""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

from contextvoice.config import RUNS_DIR
from contextvoice.phonetics import PhoneLexicon, PhonemeEngine, g2p
from contextvoice.types import Term, as_mono16k


def synthesize_windows(text: str, destination: Path):
    """Use Windows' built-in CPU speech, without a model download or global eSpeak."""

    def ps_quote(value):
        return "'" + str(value).replace("'", "''") + "'"

    command = (
        "Add-Type -AssemblyName System.Speech\n"
        "$phoneticsSpeaker = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
        "try {\n"
        f"  $phoneticsSpeaker.SetOutputToWaveFile({ps_quote(destination)})\n"
        f"  $phoneticsSpeaker.Speak({ps_quote(text)})\n"
        "} finally { $phoneticsSpeaker.Dispose() }\n"
    )
    encoded = base64.b64encode(command.encode("utf-16-le")).decode("ascii")
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
        check=True,
        capture_output=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--synthesize", action="store_true")
    parser.add_argument("--text", default="please rename use state in the provider")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--gpu-timeout", type=float, default=30)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if not args.audio and not args.synthesize:
        parser.error("supply --audio file.wav or --synthesize for Windows SAPI")
    root = RUNS_DIR / "phonetics"
    root.mkdir(parents=True, exist_ok=True)
    audio_path = args.audio or root / "smoke-sapi.wav"
    if args.synthesize:
        synthesize_windows(args.text, audio_path)
    import soundfile as sf

    audio, sr = sf.read(audio_path, dtype="float32")
    audio = as_mono16k(audio, sr)
    terms = [
        Term("useState", spoken_forms=["use state"]),
        Term("useEffect", spoken_forms=["use effect"]),
        Term("AuthProvider", spoken_forms=["auth provider"]),
    ]
    lexicon = PhoneLexicon(terms)
    engine = PhonemeEngine(
        device=args.device, local_files_only=args.local_files_only, gpu_timeout=args.gpu_timeout
    )
    try:
        first = engine.recognize(audio)
        warm = engine.recognize(audio)
        matches = lexicon.search(warm, substring=True)
        result = {
            "audio": str(audio_path),
            "duration_s": len(audio) / 16000,
            "device": args.device,
            "model": engine.model_id,
            "first_ms": first.latency_ms,
            "warm_ms": warm.latency_ms,
            "rtf": warm.latency_ms / 1000 / (len(audio) / 16000),
            "reference_text": args.text if args.synthesize else None,
            "reference_ipa": g2p(args.text) if args.synthesize else None,
            "phones": asdict(warm),
            "matches": [asdict(m) for m in matches],
        }
        output = root / "smoke.json"
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(result, indent=2, ensure_ascii=True))
        print(f"Saved {output}")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
