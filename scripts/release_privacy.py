"""Offline, redacted HEAD/index privacy audit; never reads an environment file."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import math
import re
import subprocess
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

MAX_TEXT_BYTES = 2 * 1024 * 1024
MAX_FILE_BYTES = 10 * 1024 * 1024
TOKEN = re.compile(
    r"(?<![\w-])(?:sk-(?:or-v1-)?[A-Za-z0-9_-]{20,256}|"
    r"gh[pousr]_[A-Za-z0-9]{20,256}|github_pat_[A-Za-z0-9_]{30,256}|"
    r"hf_[A-Za-z0-9]{20,256}|AKIA[A-Z0-9]{16})(?![\w-])"
)
KEY = re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")
ASSIGNMENT = re.compile(
    r"(?i)\b(?:api[_-]?key|api[_-]?token|client[_-]?secret|password|"
    r"access[_-]?token|secret[_-]?key)\b[\"']?\s*[:=]\s*[\"']"
    r"(?P<value>[A-Za-z0-9_+/=.-]{24,256})[\"']"
)
# Exact path/rule/digest exemptions are populated only for reviewed synthetic
# fixtures. No whole-file, tests-directory, or generic 'fake' exemptions.
FIXTURES: dict[tuple[str, str, str], str] = {
    (
        "tests/doctor/test_doctor.py",
        "token-pattern",
        "07187cdad8411e12ec81f0ea0b67db41dcc227715facb93a917bb2f9d4f56e27",
    ): "test_secret_values_and_exception_messages_never_escape",
}


def git(root: Path, *args: str, data: bytes | None = None) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(root), *args], input=data, capture_output=True, check=False
    )
    if result.returncode:
        # stderr can contain an input path/payload; never echo it.
        raise RuntimeError("Git audit operation failed")
    return result.stdout


def path_rules(path: str) -> list[str]:
    parts = PurePosixPath(path.replace("\\", "/")).parts
    lower = [p.lower() for p in parts]
    name = lower[-1] if lower else ""
    rules = []
    if name == ".env" or name.startswith(".env.") or name.endswith(".env"):
        rules.append("environment-file")
    if any(
        p
        in {
            ".git",
            ".venv",
            "__pycache__",
            ".cache",
            "cache",
            "models",
            "datasets",
            "runs",
            "private",
            "private-clips",
            "private_clips",
            "node_modules",
            ".pytest_cache",
            "torch_cache",
            "hf_cache",
        }
        for p in lower
    ):
        rules.append("private-model-cache-run-path")
    if name.endswith(
        (
            ".wav",
            ".flac",
            ".mp3",
            ".m4a",
            ".ogg",
            ".mp4",
            ".onnx",
            ".safetensors",
            ".pt",
            ".pth",
            ".ckpt",
            ".gguf",
            ".pkl",
        )
    ):
        rules.append("audio-model-payload")
    if name in {"credentials.json", "secrets.json", "id_rsa", "id_ed25519"}:
        rules.append("credential-file")
    if path.startswith("/") or ".." in parts or (parts and ":" in parts[0]):
        rules.append("unsafe-path")
    return rules


def entropy(value: str) -> float:
    n = len(value)
    return -sum((c / n) * math.log2(c / n) for c in Counter(value).values())


def scan_text(path: str, content: bytes) -> tuple[list[dict], list[dict]]:
    """Return locations only, including for explicitly reviewed fixture values."""
    if b"\0" in content:
        return [], []
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        return [], []
    findings, fixtures = [], []
    for rule, pattern in (
        ("token-pattern", TOKEN),
        ("private-key", KEY),
        ("credential-entropy", ASSIGNMENT),
    ):
        for match in pattern.finditer(text):
            value = match.group("value") if rule == "credential-entropy" else match.group()
            if rule == "credential-entropy":
                classes = sum(bool(re.search(p, value)) for p in (r"[a-z]", r"[A-Z]", r"[0-9]"))
                if classes < 3 or entropy(value) < 4.0:
                    continue
            location = {"path": path, "rule": rule, "line": text.count("\n", 0, match.start()) + 1}
            identity = (path, rule, hashlib.sha256(value.encode()).hexdigest())
            if identity in FIXTURES:
                fixtures.append({**location, "fixture": FIXTURES[identity]})
            else:
                findings.append(location)
    return findings, fixtures


def snapshots(root: Path) -> dict[str, list[tuple[str, str, str, int]]]:
    """All candidate paths originate in git ls-files, never a disk walk."""
    index = []
    for item in git(root, "ls-files", "--stage", "-z").split(b"\0"):
        if not item:
            continue
        meta, rawpath = item.split(b"\t", 1)
        mode, oid, stage = meta.decode().split()
        if stage != "0":
            raise RuntimeError("Resolve index conflicts before privacy audit")
        index.append((rawpath.decode("utf-8"), oid, mode))
    paths = sorted(
        {
            p.decode("utf-8")
            for p in git(root, "ls-files", "--cached", "--with-tree=HEAD", "-z").split(b"\0")
            if p
        }
    )
    if any("\n" in p or "\r" in p for p in paths):
        raise RuntimeError("Unsupported path encoding for bounded audit")
    metadata = (
        git(
            root,
            "cat-file",
            "--batch-check=%(objectname) %(objecttype) %(objectsize)",
            data="".join(f"HEAD:{p}\n" for p in paths).encode(),
        )
        .decode()
        .splitlines()
    )
    head = [
        (path, row.split()[0], "HEAD")
        for path, row in zip(paths, metadata, strict=True)
        if not row.endswith(" missing")
    ]
    result = {}
    for label, entries in (("HEAD", head), ("index", index)):
        objects = (
            git(
                root,
                "cat-file",
                "--batch-check=%(objectname) %(objecttype) %(objectsize)",
                data="".join(f"{oid}\n" for _, oid, _ in entries).encode(),
            )
            .decode()
            .splitlines()
        )
        result[label] = []
        for (path, oid, mode), metadata in zip(entries, objects, strict=True):
            _, kind, size = metadata.split()
            result[label].append((path, oid, mode if kind == "blob" else kind, int(size)))
    return result


def audit_git(root: Path) -> dict:
    report = {"revision": git(root, "rev-parse", "HEAD").decode().strip(), "snapshots": {}}
    cached = {}
    for label, entries in snapshots(root).items():
        findings, fixtures, skipped = [], [], []
        scanned = 0
        for path, oid, mode, size in entries:
            rules = path_rules(path)
            if size > MAX_FILE_BYTES:
                rules.append("large-file")
            if mode in {"120000", "160000", "commit", "tree"}:
                rules.append("linked-or-nonblob-entry")
            findings.extend({"path": path, "rule": r} for r in rules)
            if rules or size > MAX_TEXT_BYTES:
                skipped.append({"path": path, "reason": "path-rule-or-size-bound"})
                continue
            if oid not in cached:
                cached[oid] = git(root, "cat-file", "blob", oid)
            detected, synthetic = scan_text(path, cached[oid])
            scanned += 1
            findings.extend(detected)
            fixtures.extend(synthetic)
        report["snapshots"][label] = {
            "files": len(entries),
            "scanned": scanned,
            "findings": findings,
            "reviewed_fixtures": fixtures,
            "skipped": skipped,
        }
    return report


def audit_wheel(wheel: Path, root: Path) -> dict:
    """Inspect only the explicitly selected existing artifact, never import it."""
    if wheel.stat().st_size > 50 * 1024 * 1024:
        raise RuntimeError("Wheel exceeds audit bound")
    findings, fixtures, parity = [], [], []
    hashed_entries = 0
    tracked = set(git(root, "ls-files", "-z").decode().split("\0"))
    with zipfile.ZipFile(wheel) as archive:
        entries = archive.infolist()
        if len(entries) > 1000 or sum(i.file_size for i in entries) > 100 * 1024 * 1024:
            raise RuntimeError("Wheel member bounds exceeded")
        for member in entries:
            rules = path_rules(member.filename)
            if member.file_size > MAX_TEXT_BYTES:
                rules.append("oversize-wheel-member")
            findings.extend({"path": member.filename, "rule": r} for r in rules)
            if rules:
                continue
            content = archive.read(member)
            found, synthetic = scan_text(member.filename, content)
            findings.extend(found)
            fixtures.extend(synthetic)
            prefix = "contextvoice/web/"
            if member.filename.startswith(prefix):
                source = "web/" + member.filename.removeprefix(prefix)
                if source in tracked:
                    source_path = root / source
                    for ancestor in [source_path, *source_path.parents]:
                        if ancestor == root:
                            break
                        if (
                            ancestor.is_symlink()
                            or getattr(ancestor.lstat(), "st_file_attributes", 0) & 0x400
                        ):
                            raise RuntimeError("Linked asset path cannot be read")
                    parity.append(
                        {
                            "path": source,
                            "matches_current_tracked_worktree": hashlib.sha256(
                                source_path.read_bytes()
                            ).digest()
                            == hashlib.sha256(content).digest(),
                        }
                    )
        records = [i.filename for i in entries if i.filename.endswith(".dist-info/RECORD")]
        if len(records) != 1:
            findings.append({"path": "RECORD", "rule": "record-count"})
        else:
            record = records[0]
            rows = list(csv.reader(io.StringIO(archive.read(record).decode("utf-8"))))
            names = [i.filename for i in entries]
            if sorted(row[0] for row in rows) != sorted(names) or len(set(names)) != len(names):
                findings.append({"path": record, "rule": "record-member-coverage"})
            for path, digest, size in rows:
                if path == record and not digest and not size:
                    continue
                if path_rules(path) or path not in names:
                    findings.append({"path": path, "rule": "record-unsafe-member"})
                    continue
                member = archive.getinfo(path)
                if member.file_size > MAX_TEXT_BYTES:
                    continue
                content = archive.read(member)
                expected = "sha256=" + base64.urlsafe_b64encode(
                    hashlib.sha256(content).digest()
                ).decode().rstrip("=")
                if digest != expected or size != str(len(content)):
                    findings.append({"path": path, "rule": "record-hash-or-size"})
                else:
                    hashed_entries += 1
    return {
        "path": str(wheel),
        "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
        "bytes": wheel.stat().st_size,
        "members": len(entries),
        "hashed_record_entries": hashed_entries,
        "findings": findings,
        "reviewed_fixtures": fixtures,
        "web_parity": parity,
        "scope": "existing artifact bytes only; no future release claim",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = audit_git(args.root.resolve())
        if args.wheel:
            report["wheel"] = audit_wheel(args.wheel, args.root.resolve())
        report["finding_count"] = sum(len(s["findings"]) for s in report["snapshots"].values())
        report["finding_count"] += len(report.get("wheel", {}).get("findings", []))
        payload = json.dumps(report, indent=2)
        if args.output:
            args.output.write_text(payload + "\n", encoding="utf-8")
        print(payload)
        return 1 if report["finding_count"] else 0
    except Exception:  # noqa: BLE001 - exceptions may contain sensitive payloads
        print('{"error": "Privacy audit failed; details withheld"}')
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
