"""CPU-only lecture pool builder; uses the shared venv and worktree PYTHONPATH."""
import argparse
import json
from pathlib import Path
from contextvoice.data.lecture_pool import (ADVANCED_SOURCES, ALL_SOURCES, BASE_SOURCES,
                                          build_pool, download_sources, write_ready)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-sources", type=Path, default=Path("D:/contextvoice-data/datasets/s2-tech-human-sources"))
    parser.add_argument("--advanced-sources", type=Path, default=Path("D:/contextvoice-data/datasets/s2-lecture-pool-sources"))
    parser.add_argument("--advanced", action="store_true")
    parser.add_argument("--reuse-pool", type=Path, help="Reuse frozen clips/contexts from an earlier immutable version")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--ready", type=Path, default=Path("D:/contextvoice-data/runs/s2-lecture-pool/READY.json"))
    args = parser.parse_args()
    if args.download:
        download_sources(args.advanced_sources, ADVANCED_SOURCES)
    build_pool(args.output, [args.base_sources, args.advanced_sources],
               sources=ALL_SOURCES if args.advanced else BASE_SOURCES, reuse_pool=args.reuse_pool)
    print(json.dumps(write_ready(args.output, args.ready), indent=2))

if __name__ == "__main__":
    main()
