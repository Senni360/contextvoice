"""Dependency-free public model download, usable while the shared venv installs.

Downloads immutable HF revisions to D: with size checks and atomic final rename.
Does not access credentials, create models, or acquire the shared GPU lock.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from urllib.request import Request, urlopen


MODELS = {
    "whisper": (
        "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        "whisper/large-v3-turbo",
        {
            "config.json",
            "preprocessor_config.json",
            "model.bin",
            "tokenizer.json",
            "vocabulary.json",
            "vocabulary.txt",
        },
    ),
    "parakeet": (
        "istupakov/parakeet-tdt-0.6b-v3-onnx",
        "parakeet",
        {
            "config.json",
            "vocab.txt",
            "encoder-model.onnx",
            "decoder_joint-model.onnx",
            "encoder-model.onnx.data",
            "encoder-model.onnx_data",
            "decoder_joint-model.onnx.data",
            "decoder_joint-model.onnx_data",
        },
    ),
}


def download_file(url: str, target: Path, expected_size: int):
    if target.is_file() and target.stat().st_size == expected_size:
        print(f"Cached {target.name}", flush=True)
        return
    temporary = target.with_name(target.name + ".partial")
    for attempt in range(5):
        offset = temporary.stat().st_size if temporary.exists() else 0
        if offset == expected_size:
            os.replace(temporary, target)
            return
        request = Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
        try:
            with urlopen(request, timeout=90) as response:
                resume = offset > 0 and response.status == 206
                if not resume:
                    offset = 0
                with temporary.open("ab" if resume else "wb") as output:
                    last_update = time.monotonic()
                    while chunk := response.read(4 * 1024 * 1024):
                        output.write(chunk)
                        offset += len(chunk)
                        if time.monotonic() - last_update > 15:
                            print(f"{target.name}: {offset / expected_size:.0%}", flush=True)
                            last_update = time.monotonic()
            if temporary.stat().st_size != expected_size:
                raise OSError(f"Incomplete {target.name}: expected {expected_size} bytes")
            os.replace(temporary, target)
            print(f"Downloaded {target.name}: {expected_size / 1024**2:.1f} MiB", flush=True)
            return
        except Exception as error:
            if attempt == 4:
                raise
            print(f"Retry {target.name}: {type(error).__name__}", flush=True)
            time.sleep(2**attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engines", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--models-root", type=Path, default=Path(r"D:\contextvoice-data\models"))
    args = parser.parse_args()
    for name in args.engines:
        repo, folder, allowed = MODELS[name]
        with urlopen(
            f"https://huggingface.co/api/models/{repo}?blobs=true", timeout=60
        ) as response:
            metadata = json.load(response)
        revision = metadata["sha"]
        directory = args.models_root / folder
        directory.mkdir(parents=True, exist_ok=True)
        files = [item for item in metadata["siblings"] if item["rfilename"] in allowed]
        required = (
            {"model.bin", "config.json", "tokenizer.json"}
            if name == "whisper"
            else {
                "encoder-model.onnx",
                "decoder_joint-model.onnx",
                "vocab.txt",
                "config.json",
            }
        )
        if not required <= {item["rfilename"] for item in files}:
            raise RuntimeError(f"Missing required model files in {repo}")
        for item in files:
            filename = item["rfilename"]
            download_file(
                f"https://huggingface.co/{repo}/resolve/{revision}/{filename}",
                directory / filename,
                item["size"],
            )
        (directory / "contextvoice-download.json").write_text(
            json.dumps(
                {
                    "repo": repo,
                    "revision": revision,
                    "files": files,
                },
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
