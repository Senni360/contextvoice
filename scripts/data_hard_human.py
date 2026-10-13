"""Prepare frozen pools, mine raw Whisper, publish immutable real hard increments."""
import argparse
import json
from pathlib import Path
from contextvoice.data.hard_human import (build_mit_pool, freeze_pool, mine, publish, write_ready,
                                       seed_cache, publish_balanced_technical, write_balanced_ready)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["mit-pool", "freeze", "mine", "publish", "balanced"])
    p.add_argument("--run", type=Path, default=Path("D:/contextvoice-data/runs/s2-hard-human/mit-v1"))
    p.add_argument("--sources", type=Path, default=Path("D:/contextvoice-data/datasets/s2-tech-human-sources"))
    p.add_argument("--output", type=Path)
    p.add_argument("--manifest", type=Path, action="append", default=[])
    p.add_argument("--reuse-hypotheses", type=Path, action="append", default=[])
    p.add_argument("--ready", type=Path)
    p.add_argument("--reference-review", type=Path)
    p.add_argument("--qualified", type=Path)
    p.add_argument("--previously-scored", type=Path)
    p.add_argument("--seed", type=int, default=20261013)
    p.add_argument("--session-seconds", type=float, default=100)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-batches", type=int, default=0)
    p.add_argument("--all-clips", action="store_true")
    p.add_argument("--hard-limit", type=int, default=150)
    a = p.parse_args()
    if a.action == "mit-pool":
        result = build_mit_pool(a.output, a.sources)
    elif a.action == "freeze":
        result = {"clips": len(freeze_pool(a.manifest, a.run))}
        if a.reuse_hypotheses:
            result["reused"] = seed_cache(a.run, a.reuse_hypotheses)
    elif a.action == "mine":
        result = mine(a.run, session_seconds=a.session_seconds, batch_size=a.batch_size,
                      max_batches=a.max_batches, all_clips=a.all_clips)
    elif a.action == "balanced":
        result = publish_balanced_technical(a.output, a.qualified, seed=a.seed,
                                            previously_scored=a.previously_scored)
        write_balanced_ready(a.output, a.ready or Path("D:/contextvoice-data/runs/s2-hard-human/READY_BALANCED_TECHNICAL.json"), result)
    else:
        result = publish(a.output, a.run, hard_limit=a.hard_limit, review_path=a.reference_review)
        write_ready(a.output, a.ready or Path("D:/contextvoice-data/runs/s2-hard-human/READY.json"), result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
