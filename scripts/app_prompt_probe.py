"""Diagnose combined Whisper prompt budgets with cached tokenizer; no model inference."""

import json
from types import SimpleNamespace

from app_pilot import OUTPUT, ROOT


def main():
    from faster_whisper import WhisperModel
    from faster_whisper.tokenizer import Tokenizer
    from tokenizers import Tokenizer as NativeTokenizer

    from contextvoice.asr.whisper import context_hints
    from contextvoice.context import collect

    ctx = collect(repo=ROOT / "repos/pytest")
    tokenizer = Tokenizer(
        NativeTokenizer.from_file(str(ROOT / "models/whisper/large-v3-turbo/tokenizer.json")),
        True,
        task="transcribe",
        language="en",
    )
    report = {
        "source": "cached tokenizer + actual faster-whisper get_prompt; no ASR model load",
        "max_length": 448,
        "hint_settings": [],
    }
    for n in (64, 16):
        prompt, hotwords = context_hints(ctx, n)
        tokens = WhisperModel.get_prompt(
            SimpleNamespace(max_length=448),
            tokenizer,
            tokenizer.encode(" " + prompt.strip()),
            hotwords=hotwords,
        )
        report["hint_settings"].append(
            {
                "max_context_terms": n,
                "combined_prompt_tokens": len(tokens),
                "generation_tokens_remaining": 448 - len(tokens),
            }
        )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "default-hint-diagnostic.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
