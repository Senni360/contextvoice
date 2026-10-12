"""Reserve a normal GPU unlock so the owner can drain its old runner safely."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from baselines_harness import assert_local_source, d_path, utc_now, write_json
from filelock import FileLock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    assert_local_source()
    from contextvoice.config import LOCKS_DIR

    output = d_path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    # Same OS lock as util.gpu_lock, with shorter polling to reserve a batch
    # boundary. No GPU initialization or inference occurs in this controller.
    with FileLock(str(LOCKS_DIR / "gpu.lock")).acquire(timeout=args.timeout, poll_interval=0.001):
        write_json(
            output / "lock-held.json",
            {
                "acquired_at": utc_now(),
                "wait_ms": (time.perf_counter() - started) * 1000,
                "role": "normal-boundary drain; no inference",
            },
        )
        print("Normal GPU boundary reserved", flush=True)
        while not (output / "release.json").is_file():
            time.sleep(0.1)
    write_json(output / "released.json", {"released_at": utc_now()})


if __name__ == "__main__":
    main()
