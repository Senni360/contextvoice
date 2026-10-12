"""Render measured artifacts or explicit unmeasured status into the owned research note."""

from __future__ import annotations

import json
import statistics
from datetime import datetime
from pathlib import Path

from trie_turbo_download import sha256
from trie_turbo_protocol import PROTOCOL, RUN, read_json

DESTINATION = Path(__file__).parents[1] / "docs/results/TRIE_TURBO.md"


def report():
    protocol = read_json(PROTOCOL)
    download = read_json(RUN / "download.json")
    lines = [
        "# TorchWhisper production Turbo prefix-trie experiment",
        "",
        (
            "Same-backend comparison of the official PyTorch `large-v3-turbo` checkpoint with "
            "contextual prefix-trie strengths **0, 0.5, 1, 2**. This is a logits-potential "
            "experiment; context terms are never prompt tokens. No shared decoder source is edited."
        ),
        "",
        "## Frozen protocol",
        "",
        (
            f"Protocol: `D:/contextvoice-data/runs/trie-turbo/protocol.json`, SHA-256 "
            f"`{sha256(PROTOCOL)}`; seed `{protocol['seed']}`."
        ),
        (
            f"Coding DEV: **{len(protocol['dev'])}** rows from the DEV64 acoustic-readiness "
            "manifest. All 30 pilot records were checked by ID, canonical written/spoken "
            f"text (cross-field), and audio SHA-256; {len(protocol['excluded_dev'])} rows overlapped."
        ),
        (
            "Negative DEV: **12 prespecified rows from 46 negatives**, balanced by repo/voice "
            "with seed ordering. The existing cache is CT2, so actual same-backend Torch ASR "
            "was unavailable. The bounded controls receive fresh Torch inference on every strength."
        ),
        (
            "TEST: **48 prespecified repo/voice-balanced rows from TEST171**. All171 has already "
            "been seen by other team pipelines: this is diagnostic new-method evaluation, "
            "not a wholly blind test. Only the frozen DEV winner and zero may run; no TEST retuning."
        ),
        (
            "Ordinary contexts are frozen byte-for-byte; top64 terms use the existing weighted "
            "ordering. Each complete written term is BPE-encoded both at utterance start and "
            "after a space; all tokens must be below tokenizer EOT. No target-informed augmentation."
        ),
        (
            "Selection: maximize coding DEV target hits minus twice the count of **new false "
            "terms per paired utterance**, over coding and negative DEV. Removing a baseline "
            "false term cannot cancel an added false term on another row. Then minimize aggregate "
            "WER; ties prefer strength0, then the weaker strength. All DEV arms and controls "
            "must complete before the winner file is written, and before any TEST call."
        ),
        "",
        "## Backend and provenance",
        "",
        (
            f"Checkpoint: `{download['path']}`; **{download['bytes']:,} bytes**; "
            f"SHA-256 `{download['sha256']}` verified against installed `whisper._MODELS`."
        ),
        (
            "Official source: [Whisper v20250625 manifest](https://github.com/openai/whisper/blob/"
            "v20250625/whisper/__init__.py) and [decoding API](https://github.com/openai/whisper/blob/"
            "v20250625/whisper/decoding.py)."
        ),
        "Installed dependencies: "
        + ", ".join(f"`{k}=={v}`" for k, v in protocol["dependencies"].items())
        + ".",
        (
            f"Tokenizer: `{protocol['tokenizer']['name']}`, English/transcribe, 100 languages, "
            f"EOT `{protocol['tokenizer']['eot']}`. Source hashes, complete encodings, audio hashes, "
            "context hashes, and readiness marker hashes are in the frozen protocol."
        ),
        (
            "Both arms use beam5, languageen, temperature0, FP16, no timestamps, no prompt/prefix. "
            "The existing helpers are `decoder/bias.py` (`PrefixTrieBias`, `TokenBiasFilter`) "
            "and `whisper_adapter.configure_task`; this checkout has no `decoder/trie.py`."
        ),
        (
            "The old tiny.en CPU result (DEV +1 term at strength2, TEST +0) does not establish "
            "production Turbo performance. CT2 Turbo numbers are also a different backend "
            "and are not substituted for the Torch strength-zero baseline."
        ),
        "",
        "## Results",
        "",
    ]
    for stage in ("dev", "test"):
        path = RUN / f"{stage}-summary.json"
        if not path.exists():
            lines.append(
                f"**{stage.upper()}: not measured.** No completed GPU artifacts available."
            )
            lines.append("")
            continue
        result = read_json(path)
        lines.extend(
            [
                f"### {stage.upper()}",
                "",
                (
                    f"Completed {result['succeeded']}/{result['planned']} planned rows; "
                    f"failed attempts retained: {result['failed_attempts']}. "
                    f"Cohort complete: `{result['complete']}`."
                ),
                "",
                "| Cohort | Strength | Rows | TermAcc (hits/targets) | FA/row | WER | Warm p50 ms | RTF |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for cohort, arms in result["by_cohort"].items():
            for strength, metric in arms.items():
                accuracy = (
                    "n/a" if metric["term_accuracy"] is None else f"{metric['term_accuracy']:.4f}"
                )
                lines.append(
                    f"| {cohort} | {strength} | {metric['utterances']} | "
                    f"{accuracy} ({metric['term_hits']}/{metric['term_targets']}) | "
                    f"{metric['false_terms_per_utterance']:.4f} | {metric['wer']:.4f} | "
                    f"{metric['warm_frontend_plus_decode_p50_ms']:.1f} | {metric['rtf']:.3f} |"
                )
        if "winner" in result:
            lines.extend(
                [
                    "",
                    (
                        f"Frozen winner: **strength {result['winner']['strength']}**. "
                        "Selection totals are retained in `winner.json`."
                    ),
                ]
            )
        lines.append("")
    batches_path = RUN / "batches.jsonl"
    if batches_path.exists():
        batches = [json.loads(line) for line in batches_path.read_text().splitlines()]
        cold = [b["cold_load_ms"] for b in batches if b["cold_load_ms"] is not None]
        lines.append(
            f"Cold load p50: {statistics.median(cold):.1f} ms across {len(cold)} batches."
            if cold
            else "Cold load: not measured."
        )
        lines.append(
            f"Maximum allocated VRAM: {max(b['peak_allocated_bytes'] for b in batches):,} bytes. "
            f"Post-cleanup allocated/reserved bytes (last batch): "
            f"{batches[-1]['post_cleanup_allocated_bytes']}/"
            f"{batches[-1]['post_cleanup_reserved_bytes']}."
        )
    else:
        lines.append("Cold/warm acoustic latency and VRAM: **not measured**.")
    completion_path = RUN / "completion.json"
    if completion_path.exists():
        completion = read_json(completion_path)
        lines.extend(["", "## Authorized attempt and bounded diagnosis", ""])
        for child in completion["children"]:
            seconds = (
                datetime.fromisoformat(child["exited_at"])
                - datetime.fromisoformat(child["started_at"])
            ).total_seconds()
            lines.append(
                f"{child['stage']} child: exit `{child['exit_code']}`, "
                f"wall time **{seconds:.3f} s**; log `{child['log']}`."
            )
            lines.append("")
        probe_path = RUN / "probe.json"
        if probe_path.exists():
            probe = read_json(probe_path)
            free = probe["memory_before_load"]["available_commit"] / 1024**3
            lines.extend(
                [
                    (
                        "Initial DEV exited with Windows access violation **0xC0000005** before any "
                        "row or batch artifact. Its stdout log is empty, so the failing native call "
                        "cannot be localized. `original-crash-completion.json` preserves that attempt."
                    ),
                    "",
                    (
                        "ONE faulthandler diagnostic passed isolated Torch import, CUDA tensor "
                        "matmul, and Whisper import. Neither `onnxruntime` nor `onnx_asr` was imported; "
                        "`torch._C._onnx` is Torch's internal ONNX module, not ORT. No ORT conflict "
                        "was reproduced or established."
                    ),
                    "",
                    (
                        f"Before Turbo load, free system commit was **{free:.2f} GiB**, below "
                        "the 5 GiB guard. The diagnostic raised and retained a normal `MemoryError` "
                        "without loading Turbo or running acoustic inference. The native crash was "
                        "not reproduced. Memory pressure is a plausible contributor, **not a confirmed "
                        "root cause**; recovery of another worker's allocation test is supporting context."
                    ),
                    "",
                    (
                        "A proposed loader uses `torch.load(mmap=True, map_location='cpu')` and "
                        "FP16 model construction to avoid a separate FP32 model allocation. Tiny "
                        "offline checkpoint tests verify FP16 parameter equality and dtype restoration; "
                        "production Turbo load remains **unverified** because the memory guard stopped it."
                    ),
                    "",
                    (
                        "Final outcome: **0/64 coding DEV and 0/12 negative DEV rows completed; "
                        "no winner, no TEST calls, no TermAcc/FA/WER or acoustic latency estimate**. "
                        "The diagnostic's CUDA workspaces existed until its child exited; zero-VRAM "
                        "native batch cleanup was not measured. All child processes exited and the "
                        "native GPU lock was checked without waiting; final evidence is in `completion.json`."
                    ),
                    "",
                    (
                        "No further attempts under this grant. Shared Torch/ORT installation repair "
                        "is deferred until all workers stop. Prior tiny-trie and phone/LLM measurements "
                        "remain separate real research results; this failed Turbo attempt changes no "
                        "production policy."
                    ),
                    "",
                ]
            )
    lines.extend(
        [
            "",
            (
                "Timing: the audio/mel/encoder frontend is computed once per row and shared "
                "identically across strengths. Each arm's warm latency includes its full frontend "
                "cost plus decode. Cold load is separate; first-row warmup is included rather than "
                "discarded. Arm order alternates forward/reverse to reduce ordering effects. "
                "This measures paired decoding, not a sustained resident service SLA."
            ),
            "",
            "## Run and limits",
            "",
            (
                "Offline validation: 13 scoped tests pass, including the installed private API with "
                "a fake model, pilot leakage, DEV-only selection, incomplete-control freeze gating, "
                "beam masks, complete phrase rewards, and decode deadlines. Scoped Ruff passes."
            ),
            "",
            "```powershell",
            "$env:PYTHONPATH='C:/Users/senni/contextvoice-wt/trie-turbo/src'",
            "& D:/contextvoice-data/venv/Scripts/python.exe scripts/trie_turbo_download.py",
            "# Protocol is already frozen; prepare once only in a fresh experiment directory:",
            "# & D:/contextvoice-data/venv/Scripts/python.exe scripts/trie_turbo_protocol.py",
            "# Lead supplies runs/trie-turbo/gpu-authorized.json:",
            '# {"authorized":true,"expires_at":"<UTC ISO timestamp>"}',
            "& D:/contextvoice-data/venv/Scripts/python.exe scripts/trie_turbo_run.py dev --max-seconds 480",
            "# Resume DEV in a separately authorized slot if incomplete. Only after winner.json exists:",
            "& D:/contextvoice-data/venv/Scripts/python.exe scripts/trie_turbo_run.py test --max-seconds 480",
            "& D:/contextvoice-data/venv/Scripts/python.exe scripts/trie_turbo_report.py",
            "& D:/contextvoice-data/venv/Scripts/python.exe -m pytest tests/trie_turbo -q",
            "& D:/contextvoice-data/venv/Scripts/python.exe -m ruff check scripts/trie_turbo_*.py tests/trie_turbo",
            "```",
            "",
            (
                "All GPU model use holds `util.gpu_lock`; one model resides per batch, maximum16 "
                "rows before cleanup/release, maximum8 minutes per invocation, and an internal "
                "per-decoder-step deadline reserves cleanup time. No GPU use without the lead file. "
                "Acoustic inference is forbidden on CPU; only tokenizer/fake/API checks ran while waiting. "
                "Execution hard-stops at 20:35 CEST. JSONL attempts retain concrete failure traces and "
                "resume only incomplete rows. All weights/caches/large artifacts are on D:."
            ),
            (
                "Paid cost: **$0**. New installs: **none** (optional OpenAI Whisper was already installed). "
                "Shared-file changes requested: **none**. Bounded negative controls and synthetic "
                "Kokoro audio limit external validity. Do not infer a real-human or CT2 improvement "
                "from this experiment."
            ),
            "",
        ]
    )
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text("\n".join(lines), encoding="utf-8")
    print(str(DESTINATION))


if __name__ == "__main__":
    report()
