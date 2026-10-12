"""Offline, read-only Git/content inventory; writes only a redacted audit JSON.

No package imports, model initialization, environment-file reads or network calls.
Content equality and AST inventories are evidence, never automatic merge approval.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

BRANCHES = (
    "w/asr-gpu",
    "w/performance-release",
    "w/review-app2",
    "w/review-asr-context",
    "w/review-data",
    "w/review-eval",
    "w/review-fusion-decoder",
)
ASR_PATHS = (
    "scripts/asr_smoke.py",
    "scripts/asr_pilot.py",
    "src/contextvoice/asr/_common.py",
    "src/contextvoice/asr/parakeet.py",
    "src/contextvoice/asr/whisper.py",
    "tests/asr/test_runtime.py",
)
RECOVERED_COMMITS = (
    ("26d77f9", "daa86f0"),
    ("385716e", "8047424"),
    ("5a17395", "c0c09c3"),
    ("b6c30b5", "7c5fc02"),
    ("b0c41f6", "108c203"),
)


def git(repo: Path, *args: str, optional: bool = False) -> bytes | None:
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    result = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, env=env, check=False
    )
    if result.returncode and not optional:
        # Do not serialize arbitrary stderr, which may contain private paths.
        raise RuntimeError(f"git {args[0]} failed with exit {result.returncode}")
    return None if result.returncode else result.stdout


def text_git(repo: Path, *args: str) -> str:
    return git(repo, *args).decode("utf-8").strip()


def digest(data: bytes | None) -> str | None:
    return hashlib.sha256(data).hexdigest() if data is not None else None


def patch_id(repo: Path, commit: str) -> str:
    patch = git(repo, "show", "--format=", "--binary", commit)
    result = subprocess.run(
        ["git", "patch-id", "--stable"], input=patch, capture_output=True, check=True
    )
    return result.stdout.decode().split()[0]


def python_contracts(data: bytes) -> dict:
    """Compare names and assertions without executing historical Python."""
    tree = ast.parse(data.decode("utf-8-sig"))
    functions = sorted(
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test_")
    )
    assertions = Counter(
        ast.dump(node.test, include_attributes=False)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assert)
    )
    return {
        "tests": functions,
        "assertions": assertions,
        "ast_sha256": digest(ast.dump(tree).encode()),
    }


def compare(path: str, old: bytes, current: bytes | None) -> dict:
    result = {
        "path": path,
        "historical_sha256": digest(old),
        "target_sha256": digest(current),
        "classification": "missing"
        if current is None
        else ("exact" if old == current else "evolved_requires_review"),
    }
    if current is None:
        return result
    if path.endswith(".py"):
        before, after = python_contracts(old), python_contracts(current)
        result.update(
            historical_test_count=len(before["tests"]),
            target_test_count=len(after["tests"]),
            missing_test_names=sorted(set(before["tests"]) - set(after["tests"])),
            removed_assertion_count=sum((before["assertions"] - after["assertions"]).values()),
            ast_equal=before["ast_sha256"] == after["ast_sha256"],
        )
    elif path.endswith(".md"):
        normalize = lambda data: [
            " ".join(line.split()) for line in data.decode("utf-8-sig").splitlines() if line.strip()
        ]
        before, after = Counter(normalize(old)), Counter(normalize(current))
        result.update(
            historical_nonblank_lines=sum(before.values()),
            absent_historical_line_count=sum((before - after).values()),
        )
    return result


def audit(repo: Path, target_ref: str, asr_worktree: Path | None) -> dict:
    target = text_git(repo, "rev-parse", "--verify", target_ref + "^{commit}")
    report = {
        "schema_version": 1,
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "target_ref": target_ref,
        "target_sha": target,
        "scope": "local Git and whitelisted ASR source only; no execution of audited files",
        "limitations": "Names/assertions/line coverage do not prove semantic recovery or passing tests.",
        "branches": [],
        "worktrees": [],
        "uncommitted_asr": [],
        "equivalent_recovered_commits": [],
        "all_branch_heads": dict(
            line.split(" ", 1)
            for line in text_git(
                repo, "for-each-ref", "--format=%(refname:short) %(objectname)", "refs/heads"
            ).splitlines()
        ),
    }
    for old, new in RECOVERED_COMMITS:
        old_sha = text_git(repo, "rev-parse", old + "^{commit}")
        new_sha = text_git(repo, "rev-parse", new + "^{commit}")
        old_patch, new_patch = patch_id(repo, old_sha), patch_id(repo, new_sha)
        report["equivalent_recovered_commits"].append(
            {
                "historical_sha": old_sha,
                "recovered_sha": new_sha,
                "historical_patch_id": old_patch,
                "recovered_patch_id": new_patch,
                "patch_equal": old_patch == new_patch,
                "recovered_is_ancestor": git(
                    repo, "merge-base", "--is-ancestor", new_sha, target, optional=True
                )
                is not None,
            }
        )
    for branch in BRANCHES:
        head = text_git(repo, "rev-parse", "--verify", branch + "^{commit}")
        base = text_git(repo, "merge-base", target, head)
        paths = text_git(repo, "diff", "--name-only", base, head).splitlines()
        entry = {
            "branch": branch,
            "head_sha": head,
            "merge_base_sha": base,
            "is_ancestor": git(repo, "merge-base", "--is-ancestor", head, target, optional=True)
            is not None,
            "unique_commits": text_git(repo, "rev-list", target + ".." + head).splitlines(),
            "files": [],
        }
        for path in paths:
            # Only content from source/test/doc/script paths; no secrets or raw patches.
            if not path.startswith(("src/", "tests/", "docs/", "scripts/")):
                entry["files"].append({"path": "[outside content allowlist]"})
                continue
            old = git(repo, "show", head + ":" + path, optional=True)
            current = git(repo, "show", target + ":" + path, optional=True)
            entry["files"].append(
                compare(path, old, current)
                if old is not None
                else {"path": path, "classification": "historical_deletion_requires_review"}
            )
        report["branches"].append(entry)
    for block in text_git(repo, "worktree", "list", "--porcelain").split("\n\n"):
        fields = dict(line.split(" ", 1) for line in block.splitlines() if " " in line)
        report["worktrees"].append(
            {
                "label": Path(fields["worktree"]).name,
                "head_sha": fields.get("HEAD"),
                "branch": fields.get("branch", "detached").removeprefix("refs/heads/"),
            }
        )
    if asr_worktree is not None:
        report["asr_worktree_head"] = text_git(asr_worktree, "rev-parse", "HEAD")
        for path in ASR_PATHS:
            local = asr_worktree / path
            if local.is_file():
                entry = compare(
                    path, local.read_bytes(), git(repo, "show", target + ":" + path, optional=True)
                )
                committed = git(asr_worktree, "show", "HEAD:" + path, optional=True)
                entry["tracked_at_asr_head"] = committed is not None
                entry["worktree_differs_from_head"] = committed != local.read_bytes()
                report["uncommitted_asr"].append(entry)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--target", default="main")
    parser.add_argument("--asr-worktree", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("D:/contextvoice-data/runs/branch-closure/audit.json")
    )
    args = parser.parse_args()
    report = audit(args.repo, args.target, args.asr_worktree)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "target_sha": report["target_sha"],
                "branches": len(report["branches"]),
                "missing_files": [
                    f["path"]
                    for b in report["branches"]
                    for f in b["files"]
                    if f.get("classification") == "missing"
                ],
            }
        )
    )


if __name__ == "__main__":
    main()
