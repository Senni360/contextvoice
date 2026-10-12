"""Targeted Windows native-crash probe; no ORT import, bounded original GPU slot."""

from __future__ import annotations

import ctypes
import faulthandler
import gc
import sys
import time
from datetime import UTC, datetime

from trie_turbo_protocol import RUN, read_json
from trie_turbo_run import atomic_json, authorized, load_turbo_cpu, phase, run


def memory():
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
            (name, ctypes.c_uint64)
            for name in (
                "total_phys",
                "available_phys",
                "total_commit",
                "available_commit",
                "total_virtual",
                "available_virtual",
                "available_extended_virtual",
            )
        ]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    return {name: getattr(status, name) for name, _ in status._fields_}


def main():
    faulthandler.enable(all_threads=True)
    previous = read_json(RUN / "completion.json")
    atomic_json(RUN / "original-crash-completion.json", previous)
    started = datetime.fromisoformat(previous["started_at"])
    seconds = min(
        480 - (datetime.now(UTC) - started).total_seconds(),
        (datetime.fromisoformat(authorized()["expires_at"]) - datetime.now(UTC)).total_seconds(),
    )
    deadline = time.monotonic() + seconds
    evidence = {
        "started_at": datetime.now(UTC).isoformat(),
        "original_slot_started_at": started.isoformat(),
        "remaining_seconds": seconds,
        "memory_before_import": memory(),
        "stages": [],
    }
    atomic_json(RUN / "probe.json", evidence)
    if seconds < 60 or evidence["memory_before_import"]["available_commit"] < 6 * 1024**3:
        phase("probe skipped: insufficient remaining slot or free commit")
        return
    phase("isolated torch import begin")
    import torch

    phase("isolated torch import complete")
    torch.set_num_threads(2)
    evidence["stages"].append("torch import ok")
    evidence["memory_after_import"] = memory()
    evidence["ort_modules_loaded"] = [name for name in sys.modules if "onnx" in name]
    atomic_json(RUN / "probe.json", evidence)
    from contextvoice.util import gpu_lock

    model = None
    with gpu_lock(timeout=10):
        try:
            authorized()
            phase("GPU tiny tensor sanity begin")
            tensor = torch.ones((64, 64), device="cuda")
            assert float((tensor @ tensor)[0, 0]) == 64
            del tensor
            torch.cuda.synchronize()
            evidence["stages"].append("GPU tensor matmul ok")
            atomic_json(RUN / "probe.json", evidence)
            phase("isolated Whisper import begin")
            import whisper

            phase("isolated Whisper import complete")
            evidence["whisper_version"] = whisper.__version__
            evidence["ort_modules_loaded"] = [name for name in sys.modules if "onnx" in name]
            evidence["memory_before_load"] = memory()
            atomic_json(RUN / "probe.json", evidence)
            if memory()["available_commit"] < 5 * 1024**3:
                raise MemoryError("free commit too low for bounded FP16 loader probe")
            model = load_turbo_cpu()
            evidence["stages"].append("CPU mmap/FP16 load ok")
            evidence["memory_after_cpu_load"] = memory()
            atomic_json(RUN / "probe.json", evidence)
            phase("probe model CUDA transfer begin")
            model = model.half().to("cuda").eval()
            torch.cuda.synchronize()
            evidence["stages"].append("Turbo CUDA transfer ok; no inference in probe")
        finally:
            model = None
            gc.collect()
            torch.cuda.empty_cache()
            evidence["post_probe_allocated_bytes"] = torch.cuda.memory_allocated()
            evidence["post_probe_reserved_bytes"] = torch.cuda.memory_reserved()
            atomic_json(RUN / "probe.json", evidence)
    phase("probe released native lock and all model allocations")
    remaining = int(deadline - time.monotonic() - 25)
    if remaining >= 40:
        evidence["dev_exit_code"] = run("dev", remaining)
        remaining = int(deadline - time.monotonic() - 25)
        if evidence["dev_exit_code"] == 0 and remaining >= 40:
            evidence["test_exit_code"] = run("test", remaining)
    atomic_json(RUN / "probe.json", evidence)


if __name__ == "__main__":
    main()
