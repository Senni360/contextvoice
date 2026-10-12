"""Resumable synthetic coding dictation builder; only shared llm.chat makes calls."""
from __future__ import annotations

import json
import math
import platform
import time
from collections import Counter
from pathlib import Path

from .synth_assets import json_write, sha256
from .synth_context import collect_context, context_dict, normalize_request

TAG = "data-synth"
DEFAULT_MODEL = "google/gemini-2.5-flash-lite"


def tagged_spend() -> float:
    from contextvoice.llm import LEDGER
    total = 0.0
    if LEDGER.exists():
        for line in LEDGER.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
                if item.get("tag") == TAG:
                    cost = float(item.get("cost_usd", 0))
                    if not math.isfinite(cost):
                        raise ValueError("Non-finite ledger cost")
                    total += cost
            except (ValueError, TypeError):
                raise RuntimeError("Corrupt spend ledger; refusing paid synthesis") from None
    return max(0.0, total)


def generate_requests(context: dict, count: int, *, model: str = DEFAULT_MODEL,
                      existing: list[dict] | None = None, batch_size: int = 12) -> list[dict]:
    from contextlib import nullcontext

    from filelock import FileLock

    from contextvoice.config import LOCKS_DIR
    from contextvoice.llm import chat
    from contextvoice.util import gpu_lock

    rows = list(existing or [])
    seen = {row["text"] for row in rows}
    attempts = 0
    while len(rows) < count:
        attempts += 1
        if attempts > max(12, count * 2):
            raise RuntimeError("Too many invalid/duplicate LLM requests; cached progress is preserved")
        needed = min(batch_size, count - len(rows))
        # Rotating terms encourages coverage without giving the model a huge context.
        terms = context["terms"]
        start = (len(rows) * 3 + attempts * 7) % len(terms)
        selected = (terms + terms)[start:start + min(28, len(terms))]
        prompt = {
            "summary": context["summary"], "snippets": context["snippets"], "count": needed,
            "terms": [{"text": t["text"], "spoken": t["spoken_forms"]} for t in selected],
            "avoid_text": [row["text"] for row in rows[-12:]],
        }
        messages = [{"role": "system", "content":
            "Write realistic short requests dictated by a developer to a coding assistant. "
            "Return JSON {\"requests\":[{\"text\":...,\"spoken\":...,\"target_terms\":[...]}]}. "
            "Each request must use 1 to 3 exact terms from the supplied list, and ONLY list targets "
            "that occur verbatim in its text. Write 8 to 24 words, varied debugging, refactoring, "
            "tests, documentation, performance and API tasks. Keep punctuation natural; no code "
            "blocks. spoken verbalizes camel case, underscores, acronyms and file extensions. "
            "Do not invent source identifiers. The developer is speaking a complete actionable request."},
            {"role": "user", "content": json.dumps(prompt)}]
        # Serialize own cloud requests and reserve a generous $0.05 at the verified default price.
        # Unknown paid models require explicit code/pricing review to preserve the $5 cap.
        if not model.startswith("ollama/") and model != DEFAULT_MODEL:
            raise ValueError("Paid model must be the verified low-cost default to enforce the $5 cap")
        with FileLock(str(LOCKS_DIR / "data-synth-spend.lock")):
            if not model.startswith("ollama/") and tagged_spend() + .05 > 5:
                raise RuntimeError("data-synth $5 budget exhausted")
            with gpu_lock() if model.startswith("ollama/") else nullcontext():
                result = chat(messages, model=model, tag=TAG, temperature=.85,
                              max_tokens=2400, json_mode=True, timeout=120, budget_usd=5)
        try:
            payload = json.loads(result.text)
            candidates = payload.get("requests", [])
            if not isinstance(candidates, list):
                continue
        except (ValueError, AttributeError):
            continue
        for candidate in candidates:
            try:
                normalized = normalize_request(candidate, context)
            except (ValueError, TypeError, AttributeError):
                continue
            if normalized["text"] not in seen:
                normalized["generation_model"] = result.model
                rows.append(normalized)
                seen.add(normalized["text"])
            if len(rows) == count:
                break
    return rows


def progress(root: Path, phase: str, dataset: Path, **details) -> None:
    report = {"updated": time.strftime("%Y-%m-%d %H:%M:%S"), "phase": phase,
              "dataset": str(dataset), **details}
    path = root / "runs" / TAG / "progress.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# data-synth progress\n\n" + "\n".join(f"- {k}: {v}" for k, v in report.items())
                    + "\n", encoding="utf-8")


def build_dataset(root: Path, dataset: Path, *, per_repo: int = 60, seed: int = 20261012,
                  model: str = DEFAULT_MODEL, context_backend: str = "standin",
                  tts=None, request_generator=None) -> dict:
    """Inject adapters for offline tests; preserve every completed utterance on interruption."""
    import soundfile as sf
    from filelock import FileLock

    from .synth_audio import KokoroCPU, augment, recipe

    if per_repo < 1:
        raise ValueError("per_repo must be positive")
    assets = json.loads((root / "runs" / TAG / "assets.json").read_text(encoding="utf-8"))
    dataset.mkdir(parents=True, exist_ok=True)
    (dataset / "audio").mkdir(exist_ok=True)
    (dataset / "contexts").mkdir(exist_ok=True)
    config = {"seed": seed, "per_repo": per_repo, "model": model, "context_backend": context_backend,
              "repo_commits": {r["name"]: r["commit"] for r in assets["repos"]},
              "tts_assets": assets["tts"], "format_version": 1}
    with FileLock(str(dataset / "build.lock"), timeout=0):
        from .synth_freeze import freeze_dataset, verify_frozen
        verify_frozen(dataset)
        config_path = dataset / "build.json"
        saved_config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else None
        # Early pilot used v1; retain its recipe on resume, use independent conditions for new builds.
        config["recipe_version"] = saved_config.get("recipe_version", 1) if saved_config else 2
        if saved_config is not None:
            saved_config.setdefault("recipe_version", 1)
        if saved_config is not None and saved_config != config:
            raise ValueError("Dataset configuration changed; use a new output directory")
        if not config_path.exists():
            json_write(config_path, config)
        if not (dataset / "provenance.json").exists():
            json_write(dataset / "provenance.json", assets)
        runtime_path = dataset / "runtime.json"
        if not runtime_path.exists():
            from importlib.metadata import PackageNotFoundError, version
            packages = {}
            for name in ("numpy", "scipy", "soundfile", "kokoro-onnx", "onnxruntime",
                         "espeakng-loader", "phonemizer", "httpx"):
                try:
                    packages[name] = version(name)
                except PackageNotFoundError:
                    packages[name] = "not installed"
            json_write(runtime_path, {"python": platform.python_version(),
                                      "platform": platform.platform(), "packages": packages})
        manifest_path = dataset / "manifest.jsonl"
        existing = {}
        if manifest_path.exists():
            for line in manifest_path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                existing[row["id"]] = row
        if tts is None:
            tts = KokoroCPU(root / "models" / "kokoro")
        generator = request_generator or generate_requests
        completed = len(existing)
        total = len(assets["repos"]) * per_repo
        with manifest_path.open("a", encoding="utf-8") as manifest:
            for repo_index, repo in enumerate(assets["repos"]):
                context_id = f"repo-{repo['name']}"
                context_path = dataset / "contexts" / f"{context_id}.json"
                if context_path.exists():
                    context = json.loads(context_path.read_text(encoding="utf-8"))
                else:
                    context = context_dict(collect_context(Path(repo["path"]), backend=context_backend))
                    json_write(context_path, context)
                request_path = root / "runs" / TAG / "requests" / f"{repo['name']}-{repo['commit'][:12]}-{context_backend}.json"
                requests = []
                if request_path.exists():
                    cached = json.loads(request_path.read_text(encoding="utf-8"))
                    if cached.get("model") != model or cached.get("context_sha256") != sha256(context_path):
                        raise ValueError("Cached request provenance changed")
                    requests = cached["requests"]
                # Cache each batch so a network interruption loses at most one batch.
                while len(requests) < per_repo:
                    progress(root, "generating requests", dataset, completed=completed, total=total,
                             repository=repo["name"], requests=len(requests), spend_usd=tagged_spend())
                    requests = generator(context, min(per_repo, len(requests) + 12), model=model,
                                         existing=requests)
                    json_write(request_path, {"model": model, "context_sha256": sha256(context_path),
                                              "requests": requests})
                for local_index, request in enumerate(requests[:per_repo]):
                    utterance_id = f"synth-{repo['name']}-{local_index:04d}"
                    if utterance_id in existing:
                        if not (dataset / existing[utterance_id]["audio"]).is_file():
                            raise ValueError(f"Missing completed audio: {utterance_id}")
                        continue
                    normalized = normalize_request(request, context)
                    settings = recipe(repo_index * per_repo + local_index, seed,
                                      version=config["recipe_version"])
                    samples, sr = tts.create(normalized["spoken"], settings["voice"], settings["speed"])
                    audio = augment(samples, sr, settings)
                    audio_path = dataset / "audio" / f"{utterance_id}.wav"
                    temporary = audio_path.with_suffix(".tmp.wav")
                    sf.write(temporary, audio, 16000, subtype="PCM_16")
                    temporary.replace(audio_path)
                    row = {"id": utterance_id, "audio": f"audio/{utterance_id}.wav", **normalized,
                           "context_id": context_id, "source": "synth-kokoro",
                           "speaker": settings["voice"], "split": repo["split"]}
                    # Recipes are sidecars, preserving the architecture's exact manifest schema.
                    settings.update({"duration_s": len(audio) / 16000, "sha256": sha256(audio_path),
                                     "generation_model": request.get("generation_model", model)})
                    json_write(dataset / "recipes" / f"{utterance_id}.json", settings)
                    manifest.write(json.dumps(row, ensure_ascii=False) + "\n")
                    manifest.flush()
                    existing[utterance_id] = row
                    completed += 1
                    progress(root, "synthesizing CPU", dataset, completed=completed, total=total,
                             repository=repo["name"], spend_usd=tagged_spend())
        report = validate_dataset(dataset)
        freeze_dataset(dataset)
        progress(root, "complete", dataset, **report, spend_usd=tagged_spend())
        return report


def validate_dataset(dataset: Path) -> dict:
    """Validate scoring targets, repo-disjoint splits, and physical mono 16k WAVs."""
    import soundfile as sf

    from .synth_freeze import verify_frozen
    verify_frozen(dataset)
    rows = [json.loads(line) for line in (dataset / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    seen = set()
    splits: dict[str, str] = {}
    counts: Counter[str] = Counter()
    speakers: Counter[str] = Counter()
    total_duration = 0.0
    for row in rows:
        if row["id"] in seen:
            raise ValueError(f"Duplicate id {row['id']}")
        seen.add(row["id"])
        context = json.loads((dataset / "contexts" / f"{row['context_id']}.json").read_text(encoding="utf-8"))
        normalized = normalize_request(row, context)
        if normalized != {key: row[key] for key in normalized}:
            raise ValueError(f"Written/spoken/target mismatch: {row['id']}")
        if splits.setdefault(row["context_id"], row["split"]) != row["split"]:
            raise ValueError("A repository appears in multiple splits")
        relative = Path(row["audio"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Audio path must remain within dataset")
        info = sf.info(dataset / relative)
        if info.samplerate != 16000 or info.channels != 1 or info.frames <= 0:
            raise ValueError(f"Invalid audio format: {row['id']}")
        counts[row["split"]] += 1
        speakers[row["speaker"]] += 1
        total_duration += info.duration
    report = {"utterances": len(rows), "splits": dict(counts), "repositories": len(splits),
              "speakers": dict(speakers), "duration_s": round(total_duration, 3)}
    json_write(dataset / "validation.json", report)
    return report
