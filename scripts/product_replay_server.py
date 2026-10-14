"""Private loopback real-audio replay into the editable product surface.

Logs aggregate only. Real inputs and saved outputs remain under D:. One browser
clip at a time; no paid calls. The synthetic fixture path is for UI QA only.
"""
from __future__ import annotations

import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from contextvoice.app.pipeline import (
    Pipeline,
    PipelineOptions,
    create_pipeline,
    normalize_audio,
    read_audio,
)
from contextvoice.app.server import create_app
from contextvoice.types import ContextBundle, Transcript, WordHyp


class FixtureEngine:
    def transcribe(self, audio, ctx=None):
        return Transcript("rename use state", [WordHyp("rename", 0, .03, 1),
                           WordHyp("use", .03, .06, 1), WordHyp("state", .06, .1, 1)], "synthetic")
    def session(self):
        return nullcontext(self)
    def close(self):
        return None


def build(args):
    from fastapi import Request
    from fastapi.responses import Response

    root = Path(args.corpus).resolve()
    output = Path(args.out).resolve()
    data_root = Path("D:/contextvoice-data").resolve()
    if not root.is_relative_to(data_root) or not output.is_relative_to(data_root):
        raise ValueError("Replay data and outputs must be on D: data root")
    output.mkdir(parents=True, exist_ok=True)
    if args.fixture:
        rows = [{"id": "synthetic-ui", "language": "en", "duration_s": .1}]
        pipeline = Pipeline(FixtureEngine(), use_gpu_lock=False, auto_context=False,
                            options=PipelineOptions(incremental_asr=True, device="cpu"))
    else:
        pool = [json.loads(line) for line in (root / "manifest.jsonl").read_text(encoding="utf-8-sig").splitlines() if line]
        rows = []
        for language in ("en", "nl", "mixed", "undetermined"):
            eligible = sorted((row for row in pool if row["split"] == args.split and row.get("language") == language
                               and 3 <= row.get("duration_s", 0) <= 20), key=lambda row: row["id"])
            rows.extend(eligible[:args.per_language])
        options = PipelineOptions(asr=args.asr, asr_model=args.asr_model, allow_cloud=args.allow_cloud,
                                  asr_tag=args.spend_tag, asr_budget_usd=args.budget_usd,
                                  device=args.device, asr_language="auto", fusion="none", incremental_asr=args.streaming,
                                  keep_model_loaded=args.warm_model)
        pipeline = create_pipeline(options)
        # Whisper owns its bounded internal gpu_lock; no caller-thread lease.
        pipeline.use_gpu_lock = False
    app = create_app(pipeline, max_duration_seconds=30)

    @app.post("/replay/warm")
    async def warm():
        report = await app.state.worker.acall("warmup")
        return {"startup_ms": report["timings_ms"]["total"], "retained": report["retained"]}

    @app.post("/replay/release")
    async def release():
        import asyncio
        await app.state.stream_manager.close()
        await asyncio.to_thread(app.state.worker.release_model)
        return {"released": True}
    if args.fixture:
        import contextvoice.app.product_stream as stream_module
        original = stream_module.create_pipeline
        stream_module.create_pipeline = lambda options: Pipeline(FixtureEngine(), use_gpu_lock=False, auto_context=False, options=options)
        app.state.fixture_original = original

    @app.get("/replay/manifest")
    def manifest():
        return {"clips": [{"index": i, "language": row.get("language", "undetermined"),
                           "duration_s": row["duration_s"]} for i, row in enumerate(rows)],
                "fixture": args.fixture, "streaming": args.streaming, "device": args.device}

    @app.get("/replay/audio/{index}")
    def audio(index: int):
        if not 0 <= index < len(rows):
            return Response(status_code=404)
        if args.fixture:
            samples = np.zeros(1600, dtype="<f4")
        else:
            path = (root / rows[index]["audio"]).resolve()
            if not path.is_relative_to(data_root):
                return Response(status_code=403)
            original, rate = read_audio(path)
            samples = normalize_audio(original, rate).astype("<f4", copy=False)
        return Response(samples.tobytes(), media_type="application/x-contextvoice-f32")

    @app.post("/replay/start/{index}")
    async def start(index: int):
        row = rows[index]
        context = ContextBundle()
        if not args.fixture and row.get("context_id"):
            from contextvoice.types import Term
            path = root / "contexts" / f"{row['context_id']}.json"
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8-sig"))
                context = ContextBundle(terms=[Term(**term) for term in data.get("terms", [])],
                                        summary=data.get("summary", ""), snippets=data.get("snippets", []))
        identifier = await app.state.stream_manager.start(context, {})
        return {"stream_id": identifier}

    async def save(request: Request):
        payload = await request.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("rows"), list) or len(payload["rows"]) > 40:
            return Response(status_code=422)
        # Only this local replay page produces records; never print text-bearing rows.
        records = []
        for result in payload["rows"]:
            row = rows[result["index"]]
            records.append({**result, "id": row["id"], "language": row.get("language", "undetermined"),
                            "engine_family": "synthetic" if args.fixture else "elevenlabs" if args.asr == "cloud-chunks" else "whisper",
                            "arm": "product_cloud_chunks" if args.asr == "cloud-chunks" else "product_stream" if args.streaming else "product_batch",
                            "label_tier": "unscored", "device": args.device,
                            "physical_mic": False, "boundary": "saved audio Stop/encoding to editable DOM and painted frame"})
        (output / "records.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
        summary = {"n": len(records), "fixture": args.fixture, "physical_mic": False, "concurrency": 1,
                   "device": args.device, "strata": {}, "boundary": "saved audio Stop/encoding to editable DOM and painted frame"}
        for language in sorted({row["language"] for row in records} | {"all"}):
            group = [row for row in records if language == "all" or row["language"] == language]
            succeeded = [row for row in group if row.get("status") == "ok"]
            values = [row["stop_editable_ms"] for row in succeeded]
            summary["strata"][language] = {"attempted": len(group), "successful": len(succeeded),
                                           "p50_ms": float(np.percentile(values, 50)) if values else None,
                                           "p95_ms": float(np.percentile(values, 95)) if values else None}
        (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    save.__annotations__["request"] = Request
    app.post("/replay/results")(save)
    (output / "server-status.json").write_text(json.dumps({"pid": os.getpid(), "fixture": args.fixture,
                                                               "port": args.port, "gpu_retention": "per recording only"}), encoding="utf-8")
    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="D:/contextvoice-data/datasets/user-dictation-s3")
    parser.add_argument("--out", default="D:/contextvoice-data/runs/s3-product/replay")
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--asr", choices=["whisper", "cloud-chunks"], default="whisper")
    parser.add_argument("--asr-model", help="Explicit OpenRouter chunk model id")
    parser.add_argument("--allow-cloud", action="store_true")
    parser.add_argument("--spend-tag", default="s3-product", help="Measurement-only tag; normal CLI uses app-asr")
    parser.add_argument("--budget-usd", type=float, default=1.0)
    parser.add_argument("--warm-model", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--per-language", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.per_language <= 5:
        raise ValueError("per-language must be in 1..5")
    import uvicorn
    uvicorn.run(build(args), host="127.0.0.1", port=args.port, access_log=False, log_level="critical")


if __name__ == "__main__":
    main()
