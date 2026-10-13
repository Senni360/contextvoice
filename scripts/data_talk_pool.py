"""Build a bounded real public-talk pool; publish a validated READY manifest."""

import argparse
from pathlib import Path

from contextvoice.data.talk_pool import (
    build_talk_pool,
    consolidate_pools,
    fetch_sources,
    write_ready,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("D:/contextvoice-data/datasets/s2-talk-pool-v1")
    )
    parser.add_argument(
        "--sources", type=Path, default=Path("D:/contextvoice-data/datasets/s2-talk-pool-sources")
    )
    parser.add_argument(
        "--ready", type=Path, default=Path("D:/contextvoice-data/runs/s2-talk-pool/READY.json")
    )
    parser.add_argument("--parquet", action="append", type=Path)
    parser.add_argument(
        "--manifest",
        action="append",
        type=Path,
        help="Consolidate existing immutable pools without changing contexts",
    )
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--exclude-manifest", type=Path, help="Exclude already-published audio IDs")
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument(
        "--accented",
        action="store_true",
        help="Use first accented English shard and its manual gold annotations",
    )
    args = parser.parse_args()
    if args.manifest:
        result = consolidate_pools(args.output, args.manifest, limit=args.limit)
        write_ready(args.output, args.ready, result)
        print(f"READY: {args.ready} ({result['clips']} frozen real human candidates)")
        return
    if args.parquet:
        if args.annotations is None:
            parser.error("--annotations is required with --parquet")
        paths, annotations = args.parquet, args.annotations
    else:
        paths, annotations = fetch_sources(args.sources, accented=args.accented)
    result = build_talk_pool(
        args.output, paths, annotations, limit=args.limit, exclude_manifest=args.exclude_manifest
    )
    write_ready(args.output, args.ready, result)
    print(f"READY: {args.ready} ({result['clips']} real human clips; ASR unmeasured)")


if __name__ == "__main__":
    main()
