"""Build/serve the private listening pack without cloud calls."""
from __future__ import annotations

import argparse
import json

from contextvoice.data.user_review import DEFAULT_PACK, build_pack, serve_pack


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Select real clips and copy into a private pack")
    build.add_argument("--manifest", required=True)
    build.add_argument("--outputs", action="append", default=[], help="Saved output JSONL; repeat for other paths")
    build.add_argument("--output-dir", default=str(DEFAULT_PACK))
    build.add_argument("--count", type=int, default=40)
    serve = commands.add_parser("serve", help="Local-only durable review server")
    serve.add_argument("--output-dir", default=str(DEFAULT_PACK))
    serve.add_argument("--port", type=int, default=8773)
    args = parser.parse_args()
    try:
        if args.command == "build":
            print(json.dumps(build_pack(args.manifest, outputs=args.outputs,
                                       output_dir=args.output_dir, count=args.count)))
        else:
            serve_pack(args.output_dir, port=args.port)
        return 0
    except Exception:  # noqa: BLE001 - never echo private parser/provider errors
        # Dataset paths/provider errors may carry private data; never echo them.
        print("Local review operation failed. Check private paths, corpus/output contracts, and reviewed-pack freeze.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
