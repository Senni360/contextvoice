"""ContextVoice command line. argparse keeps --help usable before UI packages land."""

from __future__ import annotations

import argparse
import os
import sys


def _engines(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--asr",
        default="whisper",
        help="whisper, parakeet, hybrid, gemini-audio, gemini-lite, openrouter, cloud-chunks (overlapping OpenRouter batch chunks), or module:EngineClass",
    )
    parser.add_argument("--asr-model", help="OpenRouter audio model id; separate from correction --model")
    parser.add_argument("--asr-spend-tag", dest="asr_tag", default="app-asr", help="Shared-ledger tag for opted-in audio")
    parser.add_argument("--asr-budget-usd", type=float, default=2.0, help="Audio tag cap within shared global guard (maximum2)")
    parser.add_argument("--asr-language", choices=["auto", "en", "nl"], default="auto",
                        help="Preserve spoken language; auto omits forced English/Dutch ASR hints")
    parser.add_argument("--incremental-asr", action="store_true", help="Local chunked Whisper while recording; session owns GPU until Stop/cancel")
    parser.add_argument("--output-mode", choices=["plain", "raw", "corrected", "agent"], default="plain",
                        help="Default delivery mode; current conservative plain mode remains the default")
    parser.add_argument("--proposal-gate", choices=["none", "phonetic", "acoustic"], default="none",
                        help="Treat resolver edits as proposals; rejected edits keep heard wording")
    parser.add_argument("--project-lexicon", action="store_true", help="Collect project symbols and spoken forms")
    parser.add_argument("--personal-memory", help="Explicit user-review memory SQLite file under D: data root")
    parser.add_argument(
        "--asr-hints",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt in to ASR context hints (may insert unspoken identifiers; default off)",
    )
    parser.add_argument(
        "--phonetic", "--phonetics", default="none", help="none, wav2vec2, or module:EngineClass"
    )
    parser.add_argument(
        "--fusion", default="auto",
        help="none, auto, phonetic, suggestions, code-suggestions (heard-first review), or module:function",
    )
    parser.add_argument(
        "--fusion-mode",
        choices=["conservative", "identifier_dictation"],
        default="conservative",
        help="Policy for built-in fusion",
    )
    parser.add_argument(
        "--decoder", default="none", help="none, rescore, decode, or module:function"
    )
    parser.add_argument("--resolver", default="none", help="none, llm, generative, incremental (OpenRouter stable-tail correction), or module:function")
    parser.add_argument(
        "--generative-mode", choices=["full", "spans"], default="full",
        help="Opted-in generative correction: whole transcript or frozen uncertain windows",
    )
    parser.add_argument(
        "--decision",
        choices=["none", "heard-first", "trained", "llm", "jev"],
        default="none",
        help="Optional uncertain-span decision policy (default none)",
    )
    parser.add_argument(
        "--acoustic-verify", action="store_true",
        help="Experimental frozen Whisper teacher-forced correction; may introduce false terms",
    )
    parser.add_argument(
        "--decision-model", help="Local trained-decision artifact path (store artifacts on D:)"
    )
    parser.add_argument(
        "--model",
        default="ollama/qwen2.5:3b",
        help="Local Ollama or opt-in cloud model; Gemini audio uses its default unless google/gemini-* is selected",
    )
    parser.add_argument(
        "--allow-cloud",
        action="store_true",
        help="Allow cloud ASR to send audio and context, and decoder/resolver/LLM decision to send context to cloud models",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--context-max-age",
        type=float,
        default=30,
        help="Maximum context age in seconds; 0 disables reuse",
    )


def _context(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repo", help="Repository to collect identifiers from")
    parser.add_argument(
        "--markdown", action="append", default=[], help="Context markdown path (repeatable)"
    )
    parser.add_argument("--chat", help="Context chat export path")


def _t3_context(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--context-ranking",
        choices=["none", "lexical", "embedding"],
        default="none",
        help="Rank the merged live T3/project context using recent conversation before ASR; embedding runs on CPU",
    )
    parser.add_argument(
        "--context-top-k",
        type=int,
        default=64,
        help="Maximum ranked terms (default 64; 0 selects no terms)",
    )
    parser.add_argument(
        "--follow-t3",
        action="store_true",
        help="Prepare read-only T3 context in the background in serve/desktop; inference selects a recent thread, not UI focus",
    )
    parser.add_argument(
        "--t3-thread", help="Use this exact T3 thread ID as live context (implies --follow-t3)"
    )


def _interactive(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--t3-context-max-age",
        type=float,
        default=30,
        help="Maximum prepared T3 context age in seconds (default 30); stale audio requests fail immediately",
    )
    parser.add_argument(
        "--t3-context-refresh-interval",
        type=float,
        default=5,
        help="Seconds between background T3 preparations (default 5; one job at a time)",
    )
    parser.add_argument(
        "--warmup",
        action="store_true",
        help="Load/test ASR before accepting audio; requires --warm-model and the warmup API",
    )
    parser.add_argument(
        "--warm-model",
        dest="keep_model_loaded",
        action="store_true",
        help="Keep ASR loaded after first use until exit; CUDA exclusively holds the shared GPU lock",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="contextvoice", description="Local-first context-aware voice alpha"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Inspect runtime inventory without model inference")
    doctor.add_argument("--json", action="store_true", help="Emit the inventory as JSON")
    doctor.add_argument("--metadata-only", action="store_true", help="Skip torch and ORT imports")
    bench = commands.add_parser(
        "bench", help="Unified offline benchmark harness (replay, registry, compare)"
    )
    bench.add_argument(
        "bench_argv",
        nargs=argparse.REMAINDER,
        help="Subcommand passed to contextvoice.bench (e.g. replay, list-sets)",
    )
    transcribe = commands.add_parser("transcribe", help="Transcribe an audio file")
    transcribe.add_argument("audio")
    _context(transcribe)
    _t3_context(transcribe)
    _engines(transcribe)
    transcribe.add_argument(
        "--output", "--format", choices=["plain", "annotated", "json", "raw", "corrected", "agent"], default="plain"
    )
    transcribe.add_argument("--output-file", help="Write UTF-8 result instead of stdout")
    transcribe.add_argument(
        "--refresh-context", action="store_true", help="Force context collection"
    )

    serve = commands.add_parser("serve", help="Run the local FastAPI server")
    _engines(serve)
    _interactive(serve)
    _t3_context(serve)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument(
        "--allow-remote",
        action="store_true",
        help="Explicitly permit a non-loopback listener (requires token)",
    )
    serve.add_argument(
        "--token-env",
        default="CONTEXTVOICE_API_TOKEN",
        help="Environment variable holding the API bearer token",
    )
    serve.add_argument("--max-seconds", type=float, default=60)

    desktop = commands.add_parser("desktop", help="Hold a hotkey to record; release to transcribe")
    _engines(desktop)
    _interactive(desktop)
    _context(desktop)
    _t3_context(desktop)
    desktop.add_argument("--hotkey", default="<ctrl>+<alt>+<space>")
    desktop.add_argument("--output", "--format", choices=["plain", "annotated", "raw", "corrected", "agent"], default="plain")
    desktop.add_argument(
        "--include-system-note",
        action="store_true",
        help="Prefix annotated output with the rich-format interpretation note",
    )
    desktop.add_argument(
        "--paste",
        action="store_true",
        help="Opt in to clipboard and Ctrl+V delivery to the original focused window",
    )
    desktop.add_argument("--max-seconds", type=float, default=30)
    desktop.add_argument("--input-device", help="sounddevice microphone name or index")
    desktop.add_argument(
        "--server-url", help="Use a running local /transcribe HTTP API instead of local engines"
    )
    desktop.add_argument("--token-env", default="CONTEXTVOICE_API_TOKEN")
    desktop.add_argument(
        "--allow-remote", action="store_true", help="Permit an explicitly selected remote API"
    )
    return parser


def app(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "bench":
        from contextvoice.bench.__main__ import main as bench_main

        remainder = getattr(args, "bench_argv", None) or []
        return bench_main(remainder)
    if args.command == "doctor":
        try:
            from contextvoice.doctor import main

            flags = []
            if args.json:
                flags.append("--json")
            if args.metadata_only:
                flags.append("--metadata-only")
            return main(flags)
        except ModuleNotFoundError as exc:
            if exc.name != "contextvoice.doctor":
                print(
                    "contextvoice: runtime doctor dependency unavailable. See docs/RUNTIME.md.",
                    file=sys.stderr,
                )
            else:
                print(
                    "contextvoice: runtime doctor is not merged yet. Use python -m contextvoice.doctor after integration; see docs/APP.md.",
                    file=sys.stderr,
                )
            return 2
        except Exception:  # noqa: BLE001 - inventories can include private environment paths
            print(
                "contextvoice: runtime doctor failed; inspect its configuration locally.",
                file=sys.stderr,
            )
            return 1
    try:
        from contextvoice.app.pipeline import PipelineError, PipelineOptions, create_pipeline

        if args.decision != "none" and "decision" not in PipelineOptions.__dataclass_fields__:
            raise PipelineError(
                "Selected decision policy requires the updated pipeline decision API."
            )
        options = PipelineOptions(
            **{
                name: getattr(args, name)
                for name in PipelineOptions.__dataclass_fields__
                if hasattr(args, name)
            }
        )
        if args.decision == "llm" and not args.model.startswith("ollama/") and not args.allow_cloud:
            raise PipelineError("Cloud LLM decision requires explicit --allow-cloud.")
        options.validate()
        if args.command == "desktop" and args.server_url and options.keep_model_loaded:
            raise PipelineError(
                "With --server-url, enable --warm-model on contextvoice serve instead."
            )
        if options.keep_model_loaded:
            print(
                "ContextVoice: warm ASR enabled; startup warmup or first transcription loads the model. "
                "CUDA holds the shared GPU lock until exit, failure, or request cancellation. "
                "Quit with Ctrl+C to release it.",
                file=sys.stderr,
            )
        if args.command == "transcribe":
            from pathlib import Path

            pipeline = create_pipeline(options)
            live = None
            try:
                metadata = None
                kwargs = {}
                if args.follow_t3 or args.t3_thread is not None:
                    from contextvoice.app.server import LiveT3Context

                    live = LiveT3Context(
                        follow_t3=args.follow_t3,
                        thread_id=args.t3_thread,
                        context_ranking=args.context_ranking,
                        context_top_k=args.context_top_k,
                    )
                    bundle, metadata = live.prepare(
                        pipeline,
                        repo=args.repo,
                        markdown=args.markdown,
                        chat=args.chat,
                        refresh=args.refresh_context,
                    )
                    kwargs["ctx"] = bundle
                result = pipeline.transcribe_file(
                    args.audio,
                    repo=args.repo,
                    markdown=args.markdown,
                    chat=args.chat,
                    refresh_context=args.refresh_context,
                    **kwargs,
                )
                if metadata and args.output == "json":
                    import json

                    from contextvoice.app.server import t3_result_payload

                    text = json.dumps(t3_result_payload(result, metadata), ensure_ascii=False)
                else:
                    text = result.format(args.output)
                if args.output_file:
                    Path(args.output_file).write_text(text + "\n", encoding="utf-8")
                else:
                    print(text)
                for warning in result.warnings:
                    print(f"warning: {warning}", file=sys.stderr)
                if metadata:
                    print(
                        f"T3 context: {metadata['thread_id']} ({metadata['selection']}); "
                        "UI-active composer is not verified.",
                        file=sys.stderr,
                    )
            finally:
                try:
                    pipeline.close()
                finally:
                    if live:
                        live.close()
        elif args.command == "serve":
            from contextvoice.app.server import create_app

            token = os.environ.get(args.token_env)
            if args.host not in {"127.0.0.1", "localhost", "::1"} and (
                not args.allow_remote or not token
            ):
                raise PipelineError(
                    "Non-loopback listeners require --allow-remote and an API token environment variable"
                )
            import uvicorn

            uvicorn.run(
                create_app(
                    options=options,
                    token=token,
                    max_duration_seconds=args.max_seconds,
                    follow_t3=args.follow_t3,
                    t3_thread=args.t3_thread,
                    warmup=args.warmup,
                    context_ranking=args.context_ranking,
                    context_top_k=args.context_top_k,
                    t3_context_max_age=args.t3_context_max_age,
                    t3_context_refresh_interval=args.t3_context_refresh_interval,
                ),
                host=args.host,
                port=args.port,
            )
        elif args.command == "desktop":
            from contextvoice.app.desktop import run_desktop

            run_desktop(
                options=options,
                repo=args.repo,
                markdown=args.markdown,
                chat=args.chat,
                hotkey=args.hotkey,
                paste=args.paste,
                max_seconds=args.max_seconds,
                input_device=args.input_device,
                server_url=args.server_url,
                token=os.environ.get(args.token_env),
                allow_remote=args.allow_remote,
                output=args.output,
                include_system_note=args.include_system_note,
                follow_t3=args.follow_t3,
                t3_thread=args.t3_thread,
                warmup=args.warmup,
                context_ranking=args.context_ranking,
                context_top_k=args.context_top_k,
                t3_context_max_age=args.t3_context_max_age,
                t3_context_refresh_interval=args.t3_context_refresh_interval,
            )
        return 0
    except KeyboardInterrupt:
        return 130
    except (ImportError, OSError) as exc:
        print(
            f"contextvoice: required dependency or resource unavailable ({type(exc).__name__}). See docs/APP.md.",
            file=sys.stderr,
        )
        return 2
    except PipelineError as exc:
        print(f"contextvoice: {exc}", file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001 - provider exceptions can contain secrets
        # Avoid printing provider errors, which can contain secrets or recorded context.
        print(
            "contextvoice: selected component failed; inspect its configuration locally.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(app())
