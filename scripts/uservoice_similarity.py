"""Local ECAPA speaker cosine evaluation; never uploads speech or logs text.

Default CPU. All conditions use the same centered duration, mono 16 kHz and
amplitude normalization. Private embeddings and per-item scores stay on D:.
Cosine speaker similarity does not measure accent, intelligibility or ASR accuracy.
Install speechbrain in an isolated --system-site-packages venv, then use prepare,
embed and report. Run embed again when clone/baseline manifests appear.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

try:
    from scripts.uservoice_references import B_ROOT, atomic_json, audio_quality, private_path
except ModuleNotFoundError:
    from uservoice_references import B_ROOT, atomic_json, audio_quality, private_path

MODEL = "speechbrain/spkrec-ecapa-voxceleb"
PRIORITY = Path("D:/contextvoice-data/sprint3-coordination/gpu-priority.md")


def read_manifest(path: Path, group: str) -> list[dict]:
    if not path.exists():
        return []
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    else:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        rows = value["references"] if isinstance(value, dict) else value
    result = []
    seen = set()
    for row in rows:
        audio = row.get("audio") or row.get("wav") or row.get("audio_path")
        if not audio or row.get("status", "ok") in {"failed", "error", "skipped"}:
            continue
        identifier = str(row["id"])
        if identifier in seen:
            raise ValueError("Duplicate manifest ID")
        seen.add(identifier)
        audio = Path(audio)
        if not audio.is_absolute():
            audio = path.parent / audio
        result.append({"id": identifier, "group": group, "audio": str(audio.resolve()),
                       "source_id": row.get("source_id"),
                       "paired_real_id": row.get("paired_real_id") or row.get("heldout_id"),
                       "date": row.get("date"), "category": row.get("category"),
                       "speaker": row.get("speaker") or row.get("voice")})
    return result


def validate_disjoint(refs: list[dict], heldouts: list[dict]) -> None:
    for key in ("id", "audio", "source_id", "date"):
        a = {r[key] for r in refs if r.get(key) is not None}
        b = {r[key] for r in heldouts if r.get(key) is not None}
        if a & b:
            raise ValueError(f"References and heldouts overlap in {key}")
    ref_hashes = {hashlib.sha256(Path(r["audio"]).read_bytes()).hexdigest() for r in refs}
    if any(hashlib.sha256(Path(r["audio"]).read_bytes()).hexdigest() in ref_hashes for r in heldouts):
        raise ValueError("References and heldouts duplicate audio content")


def protocol_audio(path: Path, seconds: float) -> tuple[np.ndarray, dict]:
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Duration must be positive and finite")
    signal, rate = sf.read(path, dtype="float32", always_2d=False)
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    if not np.isfinite(signal).all() or len(signal) / rate < seconds:
        raise ValueError("nonfinite_or_shorter_than_protocol")
    n = round(seconds * rate)
    start = (len(signal) - n) // 2
    signal = signal[start:start + n]
    quality = audio_quality(signal, rate)
    if not quality["acceptable"]:
        raise ValueError("failed_waveform_quality_screen")
    divisor = math.gcd(rate, 16000)
    signal = resample_poly(signal, 16000 // divisor, rate // divisor).astype(np.float32)
    signal = signal[:round(seconds * 16000)]
    # Identical RMS normalization; ECAPA also performs feature normalization.
    rms = float(np.sqrt(np.mean(signal.astype(np.float64) ** 2)))
    signal *= min(0.1 / rms, 0.95 / max(float(np.max(np.abs(signal))), 1e-9))
    return signal, {"original_duration_s": sf.info(path).duration, "crop_start_s": start / rate,
                    "crop_duration_s": len(signal) / 16000, "quality": quality}


def unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64).reshape(-1)
    norm = np.linalg.norm(vector)
    if not np.isfinite(vector).all() or norm <= 1e-12:
        raise ValueError("Invalid embedding")
    return vector / norm


def bootstrap(values: list[float], repeats: int = 10000, seed: int = 31) -> dict:
    if not values:
        return {"status": "not_measured", "n": 0}
    arr = np.asarray(values, dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError("Nonfinite scores")
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, len(arr), (repeats, len(arr)))].mean(axis=1)
    return {"status": "measured", "n": len(arr), "mean": float(arr.mean()),
            "median": float(np.median(arr)), "sd": float(arr.std(ddof=1)) if len(arr) > 1 else None,
            "bootstrap_mean_ci95": np.quantile(means, [0.025, 0.975]).tolist(),
            "min": float(arr.min()), "max": float(arr.max())}


def score_embeddings(rows: list[dict], vectors: dict[str, np.ndarray]) -> tuple[dict, list[dict]]:
    refs = [r for r in rows if r["group"] == "reference" and r["key"] in vectors]
    if not refs:
        raise ValueError("No valid reference embeddings")
    ref_vectors = np.stack([unit(vectors[r["key"]]) for r in refs])
    scored = []
    for row in rows:
        if row["group"] == "reference" or row["key"] not in vectors:
            continue
        cosines = ref_vectors @ unit(vectors[row["key"]])
        scored.append({**row, "cosine_mean_to_references": float(cosines.mean()),
                       "cosine_per_reference": cosines.tolist()})
    aggregates = {}
    for group in ("real", "clone", "standard"):
        group_rows = [r for r in scored if r["group"] == group]
        aggregates[group + "_real"] = bootstrap([r["cosine_mean_to_references"] for r in group_rows])
        speakers = sorted({r.get("speaker") for r in group_rows if r.get("speaker")})
        aggregates[group + "_by_speaker"] = {speaker: bootstrap([r["cosine_mean_to_references"] for r in group_rows if r.get("speaker") == speaker]) for speaker in speakers}
    real = {r["id"]: r for r in scored if r["group"] == "real"}
    # Multiple voices/prompt variants may share a target: do not silently overwrite.
    matched = {}
    for group in ("clone", "standard"):
        for r in scored:
            if r["group"] == group and r.get("paired_real_id") in real:
                matched.setdefault(r["paired_real_id"], {}).setdefault(group, []).append(r)
    common = [key for key, groups in matched.items() if {"clone", "standard"} <= groups.keys()]
    paired_rows = []
    for key in common:
        c = float(np.mean([r["cosine_mean_to_references"] for r in matched[key]["clone"]]))
        s = float(np.mean([r["cosine_mean_to_references"] for r in matched[key]["standard"]]))
        rr = real[key]["cosine_mean_to_references"]
        paired_rows.append({"paired_real_id": key, "real_real": rr, "clone_real": c, "standard_real": s,
                            "clone_minus_standard": c - s, "clone_minus_real": c - rr,
                            "clone_variants": len(matched[key]["clone"]), "standard_variants": len(matched[key]["standard"])})
    aggregates["matched_cohort"] = {"n_distinct_real_targets": len(common),
        "real_real": bootstrap([r["real_real"] for r in paired_rows]),
        "clone_real": bootstrap([r["clone_real"] for r in paired_rows]),
        "standard_real": bootstrap([r["standard_real"] for r in paired_rows]),
        "paired_clone_minus_standard": bootstrap([r["clone_minus_standard"] for r in paired_rows]),
        "paired_clone_minus_real": bootstrap([r["clone_minus_real"] for r in paired_rows])}
    aggregates["reference_count"] = len(refs)
    aggregates["uncertainty"] = "Utterance bootstrap, references fixed; one actual speaker. Repeated variants averaged per paired target. Not a population or accent confidence interval. No verification threshold calibrated."
    return aggregates, scored + [{"group": "paired_summary", **r} for r in paired_rows]


def priority_text() -> str:
    """Read priority immediately before a GPU chunk and again after locking.

    Freeform prose cannot safely be guessed. GPU requires an explicit current
    'No ... priority window ... currently reserved' clearance and expires today.
    CPU and GPU model evaluation both require the shared lease.
    """
    text = PRIORITY.read_text(encoding="utf-8-sig")
    print(text)  # Coordination file only, contains no speech or private text.
    return text


def gpu_allowed(text: str) -> bool:
    import re
    today = datetime.now().strftime("%Y-%m-%d")
    return today in text and bool(re.search(r"No .*priority window is currently reserved", text))


def prepare(model_dir: Path, cache: Path) -> str:
    from huggingface_hub import snapshot_download
    from huggingface_hub import HfApi
    revision = HfApi().model_info(MODEL).sha
    snapshot_download(MODEL, revision=revision, local_dir=str(model_dir), cache_dir=str(cache),
                      allow_patterns=["hyperparams.yaml", "embedding_model.ckpt", "classifier.ckpt", "mean_var_norm_emb.ckpt", "label_encoder.txt", "custom.py"])
    atomic_json(model_dir / "revision.json", {"model": MODEL, "revision": revision})
    return revision


def encoder(model_dir: Path, device: str):
    # Newer torchaudio removed legacy backend enumeration, but encode_batch
    # receives a tensor and never invokes torchaudio's file decoder.
    import torchaudio
    if not hasattr(torchaudio, "list_audio_backends"):
        torchaudio.list_audio_backends = lambda: ["soundfile"]
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    return EncoderClassifier.from_hparams(source=str(model_dir), savedir=str(model_dir),
        run_opts={"device": device}, local_strategy=LocalStrategy.COPY)


def run(args) -> None:
    root = private_path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    model_dir = private_path(args.model_dir)
    os.environ["HF_HOME"] = str(B_ROOT / "cache" / "huggingface")
    os.environ["TORCH_HOME"] = str(B_ROOT / "cache" / "torch")
    if args.command == "prepare":
        revision = prepare(model_dir, B_ROOT / "cache" / "huggingface")
        print(json.dumps({"model": MODEL, "revision": revision}))
        return
    revision_file = model_dir / "revision.json"
    if not revision_file.exists():
        raise FileNotFoundError("Run prepare first: model downloads are separate from inference chunks")
    revision = json.loads(revision_file.read_text(encoding="utf-8"))["revision"]
    protocol = {"model": MODEL, "revision": revision, "seconds": args.seconds,
                "crop": "center", "sample_rate": 16000, "rms": 0.1, "peak_limit": 0.95}
    protocol_id = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
    root = root / protocol_id
    root.mkdir(exist_ok=True)
    rows = read_manifest(args.references, "reference") + read_manifest(args.heldout, "real")
    validate_disjoint([r for r in rows if r["group"] == "reference"], [r for r in rows if r["group"] == "real"])
    rows += read_manifest(args.clones, "clone") + read_manifest(args.standard, "standard")
    vectors, exclusions, pending = {}, [], []
    for row in rows:
        row["key"] = row["group"] + ":" + row["id"]
        path = Path(row["audio"])
        if not path.is_file():
            exclusions.append({"id": row["id"], "group": row["group"], "reason": "missing_audio"})
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        cached = root / "embeddings" / (digest + ".npz")
        if cached.exists():
            with np.load(cached, allow_pickle=False) as data:
                vectors[row["key"]] = data["embedding"]
                row["audio_protocol"] = json.loads(str(data["metadata"]))
        else:
            try:
                signal, metadata = protocol_audio(path, args.seconds)
                row["audio_protocol"] = metadata
                pending.append((row, signal, cached))
            except ValueError as e:
                exclusions.append({"id": row["id"], "group": row["group"], "reason": str(e)})
    if args.command == "embed" and pending:
        from contextvoice.util import gpu_lock
        from uservoice_validate import priority_allows
        if not priority_allows(PRIORITY, horizon_seconds=args.chunk_seconds):
            raise RuntimeError("GPU priority clearance absent; wait")
        lock = gpu_lock(timeout=30)
        with lock:
            if not priority_allows(PRIORITY, horizon_seconds=args.chunk_seconds):
                raise RuntimeError("GPU priority changed after acquiring lock")
            started = time.monotonic()
            import torch
            torch.set_num_threads(args.threads)
            model = None
            try:
                model = encoder(model_dir, args.device)
                for row, signal, cached in pending:
                    if time.monotonic() - started >= args.chunk_seconds - 60:
                        break
                    if not priority_allows(PRIORITY, horizon_seconds=30):
                        break
                    with torch.inference_mode():
                        emb = model.encode_batch(torch.from_numpy(signal).unsqueeze(0).to(args.device)).detach().cpu().numpy().reshape(-1)
                    emb = unit(emb)
                    cached.parent.mkdir(exist_ok=True)
                    with cached.with_suffix(".tmp").open("wb") as stream:
                        np.savez_compressed(stream, embedding=emb, metadata=json.dumps(row["audio_protocol"]))
                    cached.with_suffix(".tmp").replace(cached)
                    vectors[row["key"]] = emb
                    print(json.dumps({"processed": len(vectors), "total": len(rows), "group": row["group"]}))
            finally:
                if model is not None:
                    model.to("cpu")
                del model
                if "emb" in locals():
                    del emb
                gc.collect()
                if args.device == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
    summary, scored = score_embeddings(rows, vectors)
    summary.update(protocol=protocol, exclusions_by_group={group: sum(e["group"] == group for e in exclusions) for group in ("reference", "real", "clone", "standard")},
                   manifest_counts={group: sum(r["group"] == group for r in rows) for group in ("reference", "real", "clone", "standard")},
                   pending_embeddings=sum(r["key"] not in vectors for r in rows) - len(exclusions),
                   limitations=["Speaker embedding does not validate accent or intelligibility.", "App labels unchecked; no gold transcript scoring.", "Short or low-energy speech excluded identically; coverage may be biased.", "Real speaker similarity is a ceiling diagnostic, not ground-truth clone quality."])
    atomic_json(root / "summary.json", summary)
    atomic_json(root / "private_scores.json", {"rows": scored, "exclusions": exclusions})
    atomic_json(private_path(args.output) / "latest.json", {"directory": str(root), "summary": str(root / "summary.json")})
    print(json.dumps({"output": str(root), "summary": summary}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "embed", "report"))
    parser.add_argument("--references", type=Path, default=B_ROOT / "references/references.json")
    parser.add_argument("--heldout", type=Path, default=B_ROOT / "references/heldout.jsonl")
    parser.add_argument("--clones", type=Path, default=B_ROOT / "uservoice_v1/manifest.jsonl")
    parser.add_argument("--standard", type=Path, default=B_ROOT / "standard_voice/manifest.jsonl")
    parser.add_argument("--model-dir", type=Path, default=B_ROOT / "models/ecapa")
    parser.add_argument("--output", type=Path, default=B_ROOT / "similarity")
    parser.add_argument("--seconds", type=float, default=6)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--chunk-seconds", type=int, default=540)
    args = parser.parse_args()
    if not 90 <= args.chunk_seconds <= 540:
        parser.error("chunk-seconds must be 90..540, leaving time to unload below ten minutes")
    run(args)


if __name__ == "__main__":
    main()
