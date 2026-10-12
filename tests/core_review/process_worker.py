"""Isolated Windows-process probes; never contact a service or use a real key."""

import json
import os
import sys
import time
from pathlib import Path

import httpx
from filelock import FileLock, Timeout

from contextvoice import llm, util


def main():
    root, mode, worker = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    llm.LEDGER = root / "spend.jsonl"
    llm._LEDGER_LOCK = FileLock(str(root / "spend.lock"))
    llm.OPENROUTER_BUDGET_USD = 0.1
    llm.secret = lambda _: "synthetic-key"
    llm._pricing = lambda _: {"prompt": 0.0, "completion": 0.0, "request": 0.03}

    def forbidden(*args, **kwargs):
        raise AssertionError("unmocked HTTP")

    httpx.get = forbidden

    def post(*args, **kwargs):
        # Visibility of the fsynced reservation BEFORE dispatch is essential.
        rows = [json.loads(line) for line in llm.LEDGER.read_text().splitlines()]
        assert rows[-1]["status"] == "reserved"
        (root / f"dispatched-{worker}").write_text("mock only", encoding="utf-8")
        if mode == "crash":
            os._exit(73)
        time.sleep(0.1)
        return httpx.Response(
            200, request=httpx.Request("POST", llm.OPENROUTER_URL),
            json={"usage": {"cost": 0.06},
                  "choices": [{"message": {"content": "ok"}}]},
        )

    httpx.post = post
    if mode == "gpu":
        util._GPU_LOCK = FileLock(str(root / "gpu.lock"))
        try:
            with util.gpu_lock(timeout=0.1):
                print("acquired")
        except Timeout:
            print("blocked")
        return
    try:
        llm.chat([{"role": "user", "content": "hello"}], "test/model", tag="review")
        print("accepted")
    except llm.BudgetExceeded:
        print("blocked")


if __name__ == "__main__":
    main()
