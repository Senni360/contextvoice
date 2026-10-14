"""Offline explicit-review ingestion; stdout/errors are aggregate-only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from contextvoice.context.personal_memory import PersonalMemory
from contextvoice.data.correction_memory import ingest_review_pack


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=Path("D:/contextvoice-data/user-review/pack.json"))
    parser.add_argument("--reviews", type=Path, default=Path("D:/contextvoice-data/user-review/reviews.json"))
    parser.add_argument("--memory", type=Path)
    args = parser.parse_args()
    try:
        pack = json.loads(args.pack.read_text(encoding="utf-8-sig"))
        reviews = json.loads(args.reviews.read_text(encoding="utf-8-sig"))
        memory = PersonalMemory(args.memory)
        result = ingest_review_pack(memory, pack, reviews)
        print(json.dumps({"status": "ok", "ingestion": result, "memory": memory.stats()}))
        return 0
    except Exception:
        # File, JSON and provider exception messages can echo private content.
        print(json.dumps({"status": "failed", "error": "review ingestion failed; check local schema and paths"}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
