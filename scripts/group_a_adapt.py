"""Private, bounded Whisper turbo LoRA experiment (no cloud calls)."""

from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
import os
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from contextvoice.group_a.adapt.data import ROOT, check_exclusions, prepare, priority_check, read_json, rows, write_json

MODEL = Path("D:/contextvoice-data/models/whisper-torch/large-v3-turbo.pt")
for variable in ["HF_HOME", "TORCH_HOME", "NUMBA_CACHE_DIR", "XDG_CACHE_HOME"]:
    os.environ[variable] = str(ROOT / "cache")


def status(phase, **extra):
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    write_json(ROOT / "status.json", {"track": "adapt", "phase": phase, "updated_at": datetime.now(timezone.utc).isoformat(),
                                    "branch_sha": sha, "artifact_root": str(ROOT), "spend_usd": 0, "new_dependencies": [], **extra})


def cache_audio():
    import numpy as np
    import soundfile as sf
    import torch
    import whisper

    torch.set_num_threads(4)
    check_exclusions()
    cache = ROOT / "mel"
    cache.mkdir(exist_ok=True)
    valid, rejected = [], collections.Counter()
    for row in rows(ROOT / "items.jsonl"):
        target = cache / (row["id"] + ".npz")
        if target.exists():
            valid.append(row["id"])
            continue
        language = "nl" if row["language"] == "nl" else "en"
        tokenizer = whisper.tokenizer.get_tokenizer(True, language=language, task="transcribe")
        tokens = list(tokenizer.sot_sequence_including_notimestamps) + tokenizer.encode(" " + row["label"].strip()) + [tokenizer.eot]
        if len(tokens) > 256:
            rejected["overlong_label"] += 1
            continue
        audio, sr = sf.read(row["audio_path"], dtype="float32")
        if sr != 16000 or audio.ndim != 1:
            rejected["audio_contract"] += 1
            continue
        mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(torch.from_numpy(audio)), n_mels=128)
        np.savez(target, mel=mel.numpy().astype(np.float16), tokens=np.asarray(tokens, dtype=np.int64), prefix_length=len(tokenizer.sot_sequence_including_notimestamps))
        valid.append(row["id"])
    write_json(ROOT / "cache.json", {"ids": valid, "rejected": dict(rejected)})
    status("cached", valid_clips=len(valid), rejected=dict(rejected), freeze_counts=read_json(ROOT / "freeze.json")["counts"])
    return {"valid": len(valid), "rejected": dict(rejected)}


def load_model():
    import torch
    import whisper

    torch.set_num_threads(4)
    model = whisper.load_model(str(MODEL), device="cpu").half().cuda()
    return model


def train(args):
    import numpy as np
    import torch
    from contextvoice.group_a.adapt.lora import attach
    from contextvoice.util import gpu_lock

    check_exclusions()
    priority_check()
    cfg = read_json(ROOT / "freeze.json")["config"]
    valid = set(read_json(ROOT / "cache.json")["ids"])
    train_rows = [r for r in rows(ROOT / "items.jsonl") if r["role"] == "train" and r["id"] in valid]
    random.Random(cfg["seed"]).shuffle(train_rows)
    torch.manual_seed(cfg["seed"])
    checkpoint = ROOT / "checkpoint.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False) if checkpoint.exists() else {}
    offset, step = state.get("offset", 0), state.get("step", 0)
    losses = []
    status("training_wait", optimizer_steps=step, attempted_clips=offset, command="scripts/group_a_adapt.py train --steps 32")
    with gpu_lock(timeout=15):
        priority_check()
        started = time.monotonic()
        model = load_model()
        params = attach(model, cfg["rank"], cfg["alpha"])
        for name, value in state.get("adapter", {}).items():
            params[name].data.copy_(value)
        optimizer = torch.optim.AdamW(params.values(), lr=cfg["learning_rate"], weight_decay=0.01)
        if "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
        scaler = torch.amp.GradScaler("cuda")
        if "scaler" in state:
            scaler.load_state_dict(state["scaler"])
        model.train()
        optimizer.zero_grad(set_to_none=True)
        initial = step
        while step < initial + args.steps and time.monotonic() - started < args.seconds - 70:
            accumulated = 0
            for _ in range(cfg["accumulation"]):
                row = train_rows[offset % len(train_rows)]
                cache = np.load(ROOT / "mel" / (row["id"] + ".npz"))
                mel = torch.from_numpy(cache["mel"]).unsqueeze(0).cuda()
                tokens = torch.from_numpy(cache["tokens"]).unsqueeze(0).cuda()
                prefix = int(cache["prefix_length"])
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    encoded = model.encoder(mel)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model.decoder(tokens[:, :-1], encoded)
                    target = tokens[:, 1:].clone()
                    target[:, :prefix - 1] = -100
                    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), target.flatten())
                scaler.scale(loss / cfg["accumulation"]).backward()
                losses.append(float(loss.detach().cpu()))
                offset += 1
                accumulated += 1
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            del mel, tokens, encoded, logits, target, loss
            if step % 8 == 0:
                status("training", optimizer_steps=step, attempted_clips=offset, mean_loss=sum(losses) / len(losses), active_seconds=time.monotonic() - started)
        saved = {"adapter": {k: v.detach().cpu().clone() for k, v in params.items()},
                 "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "offset": offset, "step": step,
                 "config": cfg, "train_ids_sha256": hashlib.sha256(json.dumps([r["id"] for r in train_rows]).encode()).hexdigest()}
        # Optimizer tensor states must leave CUDA before serialization/release.
        for value in saved["optimizer"]["state"].values():
            for key, tensor in value.items():
                if isinstance(tensor, torch.Tensor):
                    value[key] = tensor.detach().cpu()
        temp = checkpoint.with_suffix(".tmp")
        torch.save(saved, temp)
        temp.replace(checkpoint)
        torch.save({k: saved[k] for k in ["adapter", "step", "offset", "config", "train_ids_sha256"]}, ROOT / f"adapter-step{step:04d}.pt")
        peak = torch.cuda.max_memory_allocated() / 2**30
        del model, params, optimizer, scaler, state, saved
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        elapsed = time.monotonic() - started
    result = {"optimizer_steps": step, "attempted_clips": offset, "chunk_steps": step - initial,
              "mean_loss": sum(losses) / len(losses) if losses else None, "hold_seconds": elapsed, "peak_vram_gib": peak}
    status("checkpoint", **result, checkpoint=str(checkpoint))
    return result


def infer(args):
    import numpy as np
    import torch
    import whisper
    from contextvoice.group_a.adapt.lora import attach, merge
    from contextvoice.util import gpu_lock

    check_exclusions()
    priority_check()
    if args.role == "test" and not (ROOT / "evaluation-freeze.json").exists():
        raise ValueError("freeze checkpoint on development before test")
    items = rows(ROOT / "items.jsonl") if args.role != "public" else rows(ROOT / "public-items.jsonl")
    selected = [r for r in items if r.get("role") == args.role]
    output = ROOT / f"outputs-{args.role}.jsonl"
    existing = rows(output) if output.exists() else []
    completed = {(r["id"], r["variant"]) for r in existing}
    todo = [r for r in selected if not all((r["id"], v) in completed for v in ["base", "adapted"])][:args.limit]
    state = torch.load(args.adapter, map_location="cpu", weights_only=False)
    if args.role in {"test", "public"}:
        frozen = read_json(ROOT / "evaluation-freeze.json")
        if hashlib.sha256(args.adapter.read_bytes()).hexdigest() != frozen["adapter_sha256"]:
            raise ValueError("checkpoint differs from frozen development choice")
    with gpu_lock(timeout=15):
        priority_check()
        started = time.monotonic()
        model = load_model().eval()
        # Untimed warm-up makes reported per-clip latencies warm.
        with torch.no_grad():
            model.encoder(torch.zeros(1, 128, 3000, device="cuda", dtype=torch.float16))
        for variant in ["base", "adapted"]:
            if variant == "adapted":
                params = attach(model, state["config"]["rank"], state["config"]["alpha"])
                for name, value in state["adapter"].items():
                    params[name].data.copy_(value)
                merge(model)
                del params
            for row in todo:
                if (row["id"], variant) in completed:
                    continue
                if time.monotonic() - started > args.seconds - 60:
                    break
                try:
                    import soundfile as sf
                    audio, sr = sf.read(row["audio_path"], dtype="float32")
                    if sr != 16000 or audio.ndim != 1:
                        raise ValueError("audio contract")
                    t0 = time.perf_counter()
                    mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(torch.from_numpy(audio)), n_mels=128).cuda()
                    with torch.no_grad():
                        decoded = whisper.decode(model, mel, whisper.DecodingOptions(fp16=True, without_timestamps=True, sample_len=256, temperature=0.0))
                    torch.cuda.synchronize()
                    result = {"id": row["id"], "variant": variant, "text": decoded.text, "language_detected": decoded.language,
                              "latency_s": time.perf_counter() - t0, "status": "ok", "adapter_step": state["step"] if variant == "adapted" else 0}
                    del mel, decoded
                except Exception as error:
                    result = {"id": row["id"], "variant": variant, "text": "", "status": "failed", "error_type": type(error).__name__}
                with output.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                completed.add((row["id"], variant))
        del model, state
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        elapsed = time.monotonic() - started
    result = {"role": args.role, "completed_outputs": len(completed), "total_clips": len(selected), "hold_seconds": elapsed}
    status("inferred", **result, output=str(output))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    sub.add_parser("cache")
    training = sub.add_parser("train")
    training.add_argument("--steps", type=int, default=32)
    training.add_argument("--seconds", type=int, default=480)
    inference = sub.add_parser("infer")
    inference.add_argument("--role", choices=["validation", "test", "public"], default="validation")
    inference.add_argument("--adapter", type=Path, required=True)
    inference.add_argument("--limit", type=int, default=12)
    inference.add_argument("--seconds", type=int, default=480)
    args = parser.parse_args()
    if getattr(args, "seconds", 480) > 540:
        parser.error("GPU chunks must leave one minute within the ten-minute bound")
    try:
        result = {"prepare": prepare, "cache": cache_audio, "train": lambda: train(args), "infer": lambda: infer(args)}[args.command]()
        print(json.dumps(result))
    except Exception as error:
        # Exception messages may include private transcripts or filenames.
        status("blocked", error_type=type(error).__name__)
        print(json.dumps({"status": "blocked", "error_type": type(error).__name__}))
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
