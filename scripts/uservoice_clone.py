"""One-process local XTTS-v2 chunks; private requested labels are not user gold."""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import os
from pathlib import Path
import time
from datetime import datetime, timedelta, timezone
import threading

from contextvoice.data.uservoice import intended_provenance, load_text_pool
from uservoice_validate import priority_allows, PRIORITY

BASE = Path("D:/contextvoice-data/sprint3-groups/B")
MODEL = BASE / "models/xtts-v2"
MODEL_REVISION = "6c2b0d75eae4b7047358e3b6bd9325f857d43f77"


def read_rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").split("\n") if line.strip()]


def write_row(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def private(path):
    path = path.resolve()
    if not path.is_relative_to(BASE.resolve()):
        raise ValueError("output_outside_group_B")
    return path


def pilot_pool():
    rows = []
    for real in read_rows(BASE / "references/heldout.jsonl"):
        text = real["text"]
        rows.append({"id": "uvp-" + real["id"], "text": text, "spoken": text,
                     "target_terms": real.get("target_terms", []), "trap_terms": [],
                     "terms": real.get("target_terms", []), "split": "test", "language": "en",
                     "source": "paired-real-requested-app-text", "source_id": "paired:" + real["id"],
                     "family_id": "paired:" + real["id"], "paired_real_id": real["id"],
                     "label_provenance": intended_provenance(text, text, origin="unchecked_Handy_app_text",
                                                               kind="intended_source")})
    return rows


def queue(phase, rate=1.0):
    if phase in {"pilot", "standard"}:
        return pilot_pool()
    rows = [r.to_dict() for r in load_text_pool(BASE / "texts/texts.jsonl")]
    # Broad source/language/split coverage before filling any single category.
    buckets = {}
    for row in rows:
        key = (row["source"], row["language"], row["split"], bool(row["target_terms"]))
        buckets.setdefault(key, []).append(row)
    result = []
    while any(buckets.values()):
        for key in sorted(buckets):
            if buckets[key]:
                result.append(buckets[key].pop(0))
    return result


def run(args):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from contextvoice.util import gpu_lock

    if not 90 <= args.chunk_seconds <= 480 or not 1 <= args.max_clips <= 100:
        raise ValueError("invalid_chunk_limits")
    if not (MODEL / "model.pth").is_file() or (MODEL / "model.pth").stat().st_size != 1867929118:
        raise ValueError("xtts_checkpoint_download_incomplete")
    if not priority_allows(PRIORITY, horizon_seconds=args.chunk_seconds):
        print(json.dumps({"state": "priority_yield"})); return
    output = private(BASE / ("standard_voice" if args.phase == "standard" else "uservoice_v1"))
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.jsonl"
    existing = {r["id"]: r for r in read_rows(manifest)}
    conditioning = json.loads((BASE / "references/references.json").read_text(encoding="utf-8"))["references"]
    refs = [r["audio"] for r in conditioning]
    pending = queue(args.phase, args.rate)
    condition = "clean" if args.rate == 1 else f"tts_rate_{args.rate:g}"
    if args.phase != "standard":
        pending = [r for r in pending if r["id"] + "-" + condition not in existing]
    else:
        pending = [r for r in pending if any(r["id"] + "-preset-" + str(i) not in existing for i in range(3))]
    if not pending:
        print(json.dumps({"state": "already_complete", "phase": args.phase, "manifest_rows": len(existing)})); return
    if datetime.now(timezone(timedelta(hours=2))) + timedelta(seconds=args.chunk_seconds) >= datetime.fromisoformat("2026-10-14T22:45:00+02:00"):
        print(json.dumps({"state": "build_deadline_yield"})); return
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HOME=str(BASE / "cache/huggingface"), TORCH_HOME=str(BASE / "cache/torch"))
    log_dir = private(BASE / "logs")
    log_dir.mkdir(exist_ok=True)
    completed = failures = 0
    started_wall = time.monotonic()
    with gpu_lock(timeout=5):
        started = time.monotonic()
        if not priority_allows(PRIORITY, horizon_seconds=args.chunk_seconds):
            print(json.dumps({"state": "priority_yield_after_lock"})); return
        # Own-process hard watchdog: OS releases the lease and GPU on exit.
        watchdog = threading.Timer(580, lambda: os._exit(124))
        watchdog.daemon = True
        watchdog.start()
        with (log_dir / "xtts-private-runtime.log").open("a", encoding="utf-8") as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                import torch
                from TTS.tts.configs.xtts_config import XttsConfig
                from TTS.tts.models.xtts import Xtts
                torch.set_num_threads(2)
                model = None
                try:
                    config = XttsConfig()
                    config.load_json(str(MODEL / "config.json"))
                    model = Xtts.init_from_config(config)
                    model.load_checkpoint(config, checkpoint_dir=str(MODEL), use_deepspeed=False)
                    model.cuda().eval()
                    latent, embedding = model.get_conditioning_latents(refs, gpt_cond_len=12,
                                                                       sound_norm_refs=True)
                    speakers = list(model.speaker_manager.speakers)[:3]
                    jobs = [(row, speaker) for row in pending for speaker in speakers] if args.phase == "standard" else [(row, None) for row in pending]
                    for row, speaker in jobs:
                        sid = "preset-" + str(speakers.index(speaker)) if speaker else "user-clone"
                        identifier = row["id"] + "-" + (sid if speaker else condition)
                        if identifier in existing:
                            continue
                        # Leave ample time for one longer utterance and GPU cleanup.
                        if completed + failures >= args.max_clips or time.monotonic() - started >= args.chunk_seconds - 100:
                            break
                        if not priority_allows(PRIORITY, horizon_seconds=100):
                            break
                        seed = int(hashlib.sha256(identifier.encode()).hexdigest()[:8], 16)
                        torch.manual_seed(seed)
                        if speaker:
                            voice = model.speaker_manager.speakers[speaker]
                            cond, emb = voice.values()
                        else:
                            cond, emb = latent, embedding
                        t0 = time.monotonic()
                        try:
                            result = model.inference(row["spoken"], "nl" if row["language"] in {"nl", "mixed"} else "en",
                                                     cond, emb, temperature=0.65, speed=args.rate,
                                                     enable_text_splitting=True)
                            wav = resample_poly(np.asarray(result["wav"], dtype=np.float32), 2, 3)
                            if not len(wav) or not np.isfinite(wav).all() or np.max(np.abs(wav)) < .001:
                                raise ValueError("empty_nonfinite_or_silent_output")
                            peak = float(np.max(np.abs(wav)))
                            wav *= min(1.0, .98 / peak)
                            relative = "audio/" + identifier + ".wav"
                            audio_path = private(output / relative)
                            audio_path.parent.mkdir(exist_ok=True)
                            tmp = audio_path.with_suffix(".part.wav")
                            sf.write(tmp, wav, 16000, subtype="PCM_16")
                            tmp.replace(audio_path)
                            record = {**row, "id": identifier, "text_id": row["id"], "audio": relative,
                                      "condition": condition, "speaker": sid,
                                      "duration_s": len(wav) / 16000, "audio_qa": "signal_only_not_listened",
                                      "synthesis": {"model": "coqui/XTTS-v2", "revision": MODEL_REVISION,
                                                    "seed": seed, "rate": args.rate, "temperature": .65,
                                                    "reference_ids": [r["id"] for r in conditioning] if not speaker else [],
                                                    "standard_preset": speaker, "seconds": time.monotonic() - t0}}
                            write_row(manifest, record)
                            existing[identifier] = record
                            completed += 1
                        except Exception as error:
                            write_row(BASE / "logs/synthesis-errors.jsonl", {"id": identifier, "error_type": type(error).__name__})
                            failures += 1
                        finally:
                            result = wav = None
                    latent = embedding = cond = emb = None
                finally:
                    model = None
                    gc.collect()
                    torch.cuda.empty_cache()
        watchdog.cancel()
    status = {"state": "chunk_complete", "phase": args.phase, "completed": completed,
              "failures": failures, "manifest_rows": len(existing),
              "lock_seconds": round(time.monotonic() - started, 3),
              "total_seconds": round(time.monotonic() - started_wall, 3)}
    (BASE / "coordination/clone.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("pilot", "standard", "pool"), default="pilot")
    parser.add_argument("--max-clips", type=int, default=40)
    parser.add_argument("--chunk-seconds", type=int, default=450)
    parser.add_argument("--rate", type=float, default=1.0)
    args = parser.parse_args()
    if not .75 <= args.rate <= 1.25:
        parser.error("rate must be .75..1.25")
    try:
        run(args)
    except Exception as error:
        import traceback
        private_log = BASE / "logs/xtts-private-error.log"
        private_log.parent.mkdir(exist_ok=True)
        private_log.write_text(traceback.format_exc(), encoding="utf-8")
        print(json.dumps({"state": "error", "error_type": type(error).__name__}))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
