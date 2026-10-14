"""Build bounded private project context offline; stdout is aggregate-only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from contextvoice.context.project_lexicon import build_project_lexicon, ranked_boost_terms
from contextvoice.context.serialization import load_context, save_context


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--prior-context", type=Path)
    parser.add_argument("--prior-messages", type=Path)
    parser.add_argument(
        "--before", help="Timezone-aware ISO recording cutoff for timestamped messages/gitlog"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = [args.output, args.prior_context, args.prior_messages]
    if any(path is not None and path.resolve().drive.upper() != "D:" for path in paths):
        parser.error("context inputs and outputs must be copied/stored on D:")
    try:
        ctx = build_project_lexicon(
            repo=args.repo,
            prior_context=load_context(args.prior_context) if args.prior_context else None,
            prior_messages=json.loads(args.prior_messages.read_text(encoding="utf-8-sig"))
            if args.prior_messages
            else (),
            before=args.before,
        )
        save_context(ctx, args.output)
        hints = ranked_boost_terms(ctx)
        args.output.with_suffix(".boost.json").write_text(
            json.dumps(hints, ensure_ascii=False), encoding="utf-8"
        )
        print(
            json.dumps(
                {"terms": len(ctx.terms), "boost_terms": len(hints), "snippets": len(ctx.snippets)}
            )
        )
    except Exception as error:  # noqa: BLE001 - private inputs must never appear in tracebacks
        # Parser and native/backend errors can contain private input. Never echo them.
        print(json.dumps({"status": "failed", "error_type": type(error).__name__}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
