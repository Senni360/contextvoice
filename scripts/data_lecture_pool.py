"""CPU-only lecture pool builder; uses the shared venv and worktree PYTHONPATH."""
import argparse
import json
from pathlib import Path
from contextvoice.data.lecture_pool import (ADVANCED_SOURCES, ALL_SOURCES, BASE_SOURCES, TEST_EXPANSION_SOURCES,
                                          build_pool, download_sources, write_ready)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-sources", type=Path, default=Path("D:/contextvoice-data/datasets/s2-tech-human-sources"))
    parser.add_argument("--advanced-sources", type=Path, default=Path("D:/contextvoice-data/datasets/s2-lecture-pool-sources"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--advanced", action="store_true")
    mode.add_argument("--test-expansion", action="store_true", help="Separate new performance-systems TEST family; never includes old sources")
    parser.add_argument("--expansion-sources", type=Path, default=Path("D:/contextvoice-data/datasets/s2-lecture-test-expansion-sources"))
    parser.add_argument("--reuse-pool", type=Path, help="Reuse frozen clips/contexts from an earlier immutable version")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--ready", type=Path)
    args = parser.parse_args()
    if args.test_expansion:
        if args.reuse_pool:
            parser.error("TEST expansion must use new source recordings, without old pool reuse")
        if args.download:
            download_sources(args.expansion_sources, TEST_EXPANSION_SOURCES)
        build_pool(args.output, [args.expansion_sources], sources=TEST_EXPANSION_SOURCES,
                   split_policy="Fixed before ASR: new performance-systems family and all three named lecturers TEST; source/speaker/family disjoint from prior DEV and TEST lecture sources.")
        marker = args.ready or Path("D:/contextvoice-data/runs/s2-lecture-pool/READY_TEST_EXPANSION.json")
        print(json.dumps(write_ready(args.output, marker), indent=2))
        return
    if args.download:
        download_sources(args.advanced_sources, ADVANCED_SOURCES)
    build_pool(args.output, [args.base_sources, args.advanced_sources],
               sources=ALL_SOURCES if args.advanced else BASE_SOURCES, reuse_pool=args.reuse_pool)
    print(json.dumps(write_ready(args.output, args.ready or Path("D:/contextvoice-data/runs/s2-lecture-pool/READY.json")), indent=2))

if __name__ == "__main__":
    main()
