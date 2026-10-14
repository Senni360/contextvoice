"""Quick profile for SoundAlikeIndex (dev only)."""
from __future__ import annotations

import random
import string
import time

from contextvoice.lexicon.phonetic_index import SoundAlikeIndex, _phonetic_keys


def blocks3only(key: str) -> set[str]:
    blocks: set[str] = set()
    for segment in key.split(":"):
        for part in segment.split(";"):
            for piece in part.split("|"):
                if len(piece) >= 3:
                    blocks.add(piece[:3])
    return blocks


def main() -> None:
    rng = random.Random(0)
    terms = []
    for i in range(20_000):
        prefix = rng.choice(["get", "set", "use", "on", "handle"])
        suffix = "".join(rng.choice(string.ascii_lowercase) for _ in range(4))
        terms.append(f"{prefix}{suffix.capitalize()}{i % 17}")

    t0 = time.perf_counter()
    index = SoundAlikeIndex(terms)
    print("build_ms", (time.perf_counter() - t0) * 1000, "entries", len(index))

    for q in ["you state", "pie torch", "tail wind", "fast a p i", "next yes"]:
        hp, ha = _phonetic_keys(q)
        cands: set[int] = set()
        for key in (hp, ha):
            for block in blocks3only(key):
                cands.update(index._blocks.get(block, ()))
        t0 = time.perf_counter()
        hits = index.search(q, top_k=5)
        print(q, "cands3", len(cands), "search_ms", (time.perf_counter() - t0) * 1000, "top", hits[0].term if hits else None)


if __name__ == "__main__":
    main()
