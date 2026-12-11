"""Offline wheel metadata, RECORD, privacy and asset completeness checks."""

from __future__ import annotations

import argparse
import base64
import configparser
import csv
import hashlib
import io
import json
import re
import tomllib
import zipfile
from email.parser import BytesParser
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def asset_references(name: str, payload: bytes) -> list[str]:
    """Find static HTML/ES module/worklet/CSS references, without running JS."""
    text = payload.decode("utf-8")
    references = []

    class Parser(HTMLParser):
        def handle_starttag(self, tag, attrs):
            for key, value in attrs:
                if value and (key == "src" or (tag == "link" and key == "href")):
                    references.append(value)

    if name.endswith(".html"):
        Parser().feed(text)
    elif name.endswith((".js", ".mjs")):
        references.extend(re.findall(r"\bfrom\s*['\"]([^'\"]+)['\"]", text))
        references.extend(re.findall(r"\bnew\s+URL\(\s*['\"]([^'\"]+)['\"]", text))
    elif name.endswith(".css"):
        references.extend(re.findall(r"url\(\s*['\"]?([^'\"\s)]+)", text))
    return references


def source_contract(project: Path) -> dict:
    """Read declarations/lock only; never resolve/download dependencies."""
    config = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((project / "uv.lock").read_text(encoding="utf-8"))
    spec = config["project"]
    require(spec["requires-python"] == ">=3.12,<3.13", "Python bounds changed")
    require(spec["scripts"]["contextvoice"] == "contextvoice.cli:app", "CLI target changed")
    require(
        spec["optional-dependencies"]["research"] == ["openai-whisper"], "Research extra changed"
    )
    deps = spec["dependencies"]
    for name in ("onnxruntime", "onnxruntime-gpu"):
        # A platform marker may follow the pin (GPU ORT only exists for x86-64 Win/Linux).
        require(
            any(dep.split(";")[0].strip() == f"{name}==1.24.4" for dep in deps),
            "Missing matching exact ORT pin",
        )
    packages = {}
    for item in lock["package"]:
        # torch is locked twice: CUDA 12.8 for Windows/Linux, PyPI for macOS.
        if item["name"] in packages and not item["version"].endswith("+cu128"):
            continue
        packages[item["name"]] = item
    locked = {}
    cuda_marker = "sys_platform != 'darwin'"
    for name in ("torch", "torchaudio"):
        item = packages[name]
        require(item["version"].endswith("+cu128"), "Torch lock is not CUDA 12.8")
        require(
            item["source"].get("registry") == "https://download.pytorch.org/whl/cu128",
            "Torch lock uses a different index",
        )
        require(
            config["tool"]["uv"]["sources"][name]
            == [{"index": "pytorch-cu128", "marker": cuda_marker}],
            "Torch source mapping changed",
        )
        locked[name] = item["version"]
    for name in ("onnxruntime", "onnxruntime-gpu"):
        require(packages[name]["version"] == "1.24.4", "ORT lock and declaration differ")
        locked[name] = packages[name]["version"]
    # Check the installer plan as text here. The tests also execute its pure planner.
    installer = (project / "scripts/runtime_install.py").read_text(encoding="utf-8")
    require(
        'for name in ("onnxruntime", "onnxruntime-gpu")' in installer,
        "GPU-last runtime installer needs review",
    )
    return {
        "version": spec["version"],
        "requires_python": spec["requires-python"],
        "cli": spec["scripts"],
        "research": spec["optional-dependencies"]["research"],
        "locked": locked,
        "resolution": "LOCK_INSPECTION_ONLY",
    }


def audit_wheel(wheel: Path, project: Path, *, require_assets: bool = True) -> dict:
    declaration = source_contract(project)
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), "Duplicate wheel members")
        for name in names:
            path = PurePosixPath(name)
            require(
                not path.is_absolute() and ".." not in path.parts and "\\" not in name,
                "Unsafe wheel member path",
            )
            require(not re.match(r"^[A-Za-z]:", name), "Absolute drive in wheel member")
            require(
                all(
                    part.lower()
                    not in {
                        "datasets",
                        "models",
                        "records",
                        "recordings",
                        "runs",
                        "private",
                        "cache",
                        "hf_cache",
                        "__pycache__",
                        ".git",
                        ".venv",
                    }
                    for part in path.parts
                ),
                "Private/cache/data directory in wheel",
            )
            require(
                not any(part.lower().startswith(".env") for part in path.parts),
                "Environment file in wheel",
            )
            require(
                path.suffix.lower()
                not in {
                    ".onnx",
                    ".bin",
                    ".pt",
                    ".pth",
                    ".safetensors",
                    ".wav",
                    ".flac",
                    ".jsonl",
                },
                "Model/recording/private data payload in wheel",
            )
        metadata_names = [name for name in names if name.endswith(".dist-info/METADATA")]
        require(len(metadata_names) == 1, "Expected exactly one wheel distribution")
        info = metadata_names[0].rsplit("/", 1)[0]
        metadata = BytesParser().parsebytes(archive.read(metadata_names[0]))
        require(metadata["Name"] == "contextvoice", "Wrong wheel distribution")
        require(metadata["Version"] == declaration["version"], "Source/wheel version differs")
        require(
            set(metadata["Requires-Python"].split(","))
            == set(declaration["requires_python"].split(",")),
            "Wheel Python bounds differ",
        )
        requirements = metadata.get_all("Requires-Dist", [])
        for runtime in ("onnxruntime", "onnxruntime-gpu"):
            require(
                any(req.split(";")[0].strip() == f"{runtime}==1.24.4" for req in requirements),
                "Wheel ORT pin missing",
            )
        require("research" in metadata.get_all("Provides-Extra", []), "Research extra missing")
        require(
            any(
                dep.startswith("openai-whisper;") and 'extra == "research"' in dep.replace("'", '"')
                for dep in requirements
            ),
            "Research dependency missing",
        )
        entries = configparser.ConfigParser()
        entries.read_string(archive.read(f"{info}/entry_points.txt").decode())
        require(
            entries["console_scripts"]["contextvoice"] == "contextvoice.cli:app",
            "Wheel CLI target differs",
        )
        rows = list(csv.reader(io.StringIO(archive.read(f"{info}/RECORD").decode())))
        require(all(len(row) == 3 for row in rows), "Malformed wheel RECORD")
        require(
            len(rows) == len(names) and {row[0] for row in rows} == set(names),
            "RECORD does not cover every wheel member exactly once",
        )
        hashed = 0
        for name, digest, size in rows:
            if name == f"{info}/RECORD":
                require(not digest and not size, "RECORD self-entry must be unhashed")
                continue
            payload = archive.read(name)
            expected = (
                base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).decode().rstrip("=")
            )
            require(
                digest == f"sha256={expected}" and size == str(len(payload)),
                "Wheel RECORD hash/size mismatch",
            )
            hashed += 1
        assets = []
        web = project / "web"
        if require_assets:
            require((web / "index.html").is_file(), "UI merge not present; assets not auditable")
            for path in sorted(web.rglob("*")):
                if not path.is_file():
                    continue
                relative = path.relative_to(web).as_posix()
                member = f"contextvoice/web/{relative}"
                require(member in names, "Missing packaged UI asset")
                require(archive.read(member) == path.read_bytes(), "Packaged UI asset differs")
                require(
                    not re.search(
                        rb"(?:[A-Za-z]:[\\/](?:Users|contextvoice)|/home/)",
                        archive.read(member),
                        re.IGNORECASE,
                    ),
                    "Personal absolute path embedded in UI asset",
                )
                assets.append(relative)
            require(
                any(name.endswith((".js", ".mjs")) for name in assets),
                "No packaged local JavaScript",
            )
            require(any(name.endswith(".css") for name in assets), "No packaged local CSS")
            require(
                {
                    name.removeprefix("contextvoice/web/")
                    for name in names
                    if name.startswith("contextvoice/web/") and not name.endswith("/")
                }
                == set(assets),
                "Wheel contains unexpected/stale UI assets",
            )
            references = 0
            for asset in assets:
                if not asset.endswith((".html", ".js", ".mjs", ".css")):
                    continue
                for reference in asset_references(asset, archive.read(f"contextvoice/web/{asset}")):
                    parsed = urlsplit(reference)
                    if parsed.scheme == "data":
                        continue
                    require(
                        not parsed.scheme and not parsed.netloc and not parsed.path.startswith("/"),
                        "UI static dependency is not relative/local",
                    )
                    target = PurePosixPath(asset).parent / unquote(parsed.path)
                    require(".." not in target.parts, "UI static dependency leaves asset directory")
                    require(str(target) in assets, "Referenced UI static dependency missing")
                    references += 1
        else:
            references = 0
        return {
            "passed": True,
            "wheel": wheel.name,
            "wheel_bytes": wheel.stat().st_size,
            "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
            "members": len(names),
            "record_hashed": hashed,
            "assets": assets,
            "local_asset_references": references,
            "asset_claim": "VERIFIED" if require_assets else "NOT_TESTED",
            **declaration,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--allow-no-ui", action="store_true", help="Make no UI packaging claim")
    args = parser.parse_args()
    print(
        json.dumps(
            audit_wheel(args.wheel, args.project, require_assets=not args.allow_no_ui), indent=2
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
