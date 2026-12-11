"""Network preparation, pinned provenance, and all large storage under the data root."""
from __future__ import annotations

import hashlib
import json
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPOS = [
    ("zod", "colinhacks/zod", "MIT", "dev"),
    ("vite", "vitejs/vite", "MIT", "dev"),
    ("fastapi", "fastapi/fastapi", "MIT", "dev"),
    ("flask", "pallets/flask", "BSD-3-Clause", "dev"),
    ("express", "expressjs/express", "MIT", "dev"),
    ("requests", "psf/requests", "Apache-2.0", "dev"),
    ("pydantic", "pydantic/pydantic", "MIT", "dev"),
    ("click", "pallets/click", "BSD-3-Clause", "test"),
    ("rich", "Textualize/rich", "MIT", "test"),
    ("pytest", "pytest-dev/pytest", "MIT", "test"),
]
RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def clone_repo(spec, root: Path) -> dict:
    name, upstream, license_name, split = spec
    destination = root / "repos" / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{upstream}"
    if not (destination / ".git").exists():
        subprocess.run(["git", "clone", "--depth", "1", url, str(destination)],
                       check=True, capture_output=True, timeout=180)
    commit = subprocess.check_output(["git", "-C", str(destination), "rev-parse", "HEAD"],
                                     text=True).strip()
    licenses = sorted(p for p in destination.iterdir()
                      if p.is_file() and p.name.upper().startswith(("LICENSE", "COPYING")))
    if not licenses:
        raise ValueError(f"No upstream license file found in {name}")
    return {"name": name, "url": url, "commit": commit, "license": license_name,
            "license_files": [{"path": p.name, "sha256": sha256(p)} for p in licenses],
            "split": split, "path": str(destination)}


def download(url: str, destination: Path) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        temporary = destination.with_suffix(destination.suffix + ".part")
        request = urllib.request.Request(url, headers={"User-Agent": "ContextVoice-data-synth"})
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as out:
            while block := response.read(1024 * 1024):
                out.write(block)
        temporary.replace(destination)
    return {"url": url, "path": str(destination), "sha256": sha256(destination),
            "bytes": destination.stat().st_size}


def prepare(root: Path, *, model: bool = True) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        repos = list(pool.map(lambda spec: clone_repo(spec, root), REPOS))
    assets = []
    if model:
        model_dir = root / "models" / "kokoro"
        for filename in ("kokoro-v1.0.onnx", "voices-v1.0.bin"):
            assets.append(download(RELEASE + filename, model_dir / filename))
        download("https://huggingface.co/hexgrad/Kokoro-82M/raw/main/README.md",
                 model_dir / "MODEL_CARD.md")
    provenance = {"repos": repos, "tts": {"name": "Kokoro-82M v1.0 ONNX", "license": "Apache-2.0",
                  "wrapper_license": "MIT", "provider": "CPUExecutionProvider", "assets": assets}}
    json_write(root / "runs" / "data-synth" / "assets.json", provenance)
    return provenance
