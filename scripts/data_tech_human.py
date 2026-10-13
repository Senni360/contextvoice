"""Build a small, source/speaker-disjoint real computing speech corpus on D:."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from contextvoice.data.tech_human import build_tech_human, download_sources, write_ready


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path,
                        default=Path("D:/contextvoice-data/datasets/s2-tech-human-sources"))
    parser.add_argument("--output", type=Path,
                        default=Path("D:/contextvoice-data/datasets/s2-tech-human"))
    parser.add_argument("--clips-per-source", type=int, default=10)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ready", type=Path,
                        default=Path("D:/contextvoice-data/runs/s2-human-data/READY.json"))
    args = parser.parse_args()
    if args.download:
        download_sources(args.sources)
    summary = build_tech_human(args.output, args.sources,
                               clips_per_source=args.clips_per_source, ffmpeg=args.ffmpeg)
    write_ready(args.output, args.ready)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
