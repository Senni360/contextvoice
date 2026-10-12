"""Read-only pre-repair evidence; never installs, syncs, or attests workers stopped."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path


def load_helper(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


installer = load_helper("runtime_install")
verifier = load_helper("runtime_verify")


def cached_wheels(cache: Path, version: str) -> dict:
    """Inspect populated Windows cp312 wheel trees, not empty lock/HTTP markers."""
    report = {}
    for name in ("onnxruntime", "onnxruntime-gpu"):
        matches = []
        for tree in cache.glob(f"wheels-v*/pypi/{name}/{version}-cp312-cp312-win_amd64"):
            root = tree.resolve()
            # uv on Windows stores a small archive-relative pointer, not a symlink.
            if root.is_file() and root.stat().st_size < 1024:
                pointer = root.read_text(encoding="utf-8").strip()
                if not pointer.startswith("archive-v0/"):
                    continue
                root = (cache / pointer).resolve()
            if not root.is_relative_to(cache.resolve()) or not root.is_dir():
                continue
            for metadata_dir in root.glob("*.dist-info"):
                dist = verifier.metadata.PathDistribution(metadata_dir)
                if (
                    dist.metadata.get("Name", "").lower().replace("_", "-") != name
                    or dist.version != version
                ):
                    continue
                try:
                    record = verifier.audit_record(dist, cache)
                    native = [p for p in verifier.read_record(dist) if p.endswith((".dll", ".pyd"))]
                    populated = record["hashed"] > 0 and bool(native) and not record["failures"]
                    matches.append({"path": str(root), "populated": populated, "record": record})
                except (ValueError, OSError):
                    matches.append({"path": str(root), "populated": False})
        report[name] = {"populated": any(m["populated"] for m in matches), "trees": matches}
    return report


def process_script(target: Path, observer_pid: int) -> str:
    # Command lines and module paths stay inside this child: output PID/classification only.
    literal = str(target).replace("'", "''")
    return r"""$ErrorActionPreference = 'Stop'
$targetRoot = '__TARGET__'.Replace('/', '\').TrimEnd('\').ToLowerInvariant()
$observerPid = __OBSERVER__
$processes = @(Get-CimInstance Win32_Process)
$observer = $processes | Where-Object { $_.ProcessId -eq $observerPid }
$observerParent = if ($observer) { $observer.ParentProcessId } else { -1 }
$baseRoot = ''
$cfg = Join-Path $targetRoot 'pyvenv.cfg'
if (Test-Path -LiteralPath $cfg) {
    foreach ($line in Get-Content -LiteralPath $cfg) {
        if ($line -match '^home\s*=\s*(.+)$') { $baseRoot = $Matches[1].Trim().TrimEnd('\').ToLowerInvariant() }
    }
}
$rows = @()
$unreadable = 0
foreach ($item in $processes) {
    $exe = ([string]$item.ExecutablePath).Replace('/', '\').ToLowerInvariant()
    $cmd = ([string]$item.CommandLine).Replace('/', '\').ToLowerInvariant()
    $targetExe = $exe.StartsWith($targetRoot + '\')
    $targetRef = $cmd.Contains($targetRoot + '\')
    $python = $item.Name -match '^(python(w)?|uv|uvx)(\.exe)?$'
    $targetModule = $false
    $targetOrt = $false
    $modulesReadable = $true
    try {
        $modules = @((Get-Process -Id $item.ProcessId -ErrorAction Stop).Modules)
        if ($modules.Count -eq 0) { $modulesReadable = $false }
        foreach ($module in $modules) {
            $path = ([string]$module.FileName).Replace('/', '\').ToLowerInvariant()
            if ($path.StartsWith($targetRoot + '\')) {
                $targetModule = $true
                if ($path -match 'onnxruntime.*\.(dll|pyd)$') { $targetOrt = $true }
            }
        }
    } catch { $modulesReadable = $false }
    if (-not $modulesReadable) { $unreadable++ }
    if (-not ($python -or $targetExe -or $targetRef -or $targetModule)) { continue }
    $tags = @()
    if ($targetExe) { $tags += 'target executable' }
    elseif (-not $exe) { $tags += 'executable unavailable' }
    elseif ($baseRoot -and $exe.StartsWith($baseRoot + '\')) { $tags += 'base interpreter; venv use not implied' }
    else {
        $directory = Split-Path -Parent $exe
        if ($directory -and (Test-Path -LiteralPath (Join-Path (Split-Path -Parent $directory) 'pyvenv.cfg'))) {
            $tags += 'separate venv launcher'
        } else { $tags += 'separate base/embedded executable; running prefix unknown' }
    }
    if (-not $item.CommandLine) { $tags += 'command inspection unavailable' }
    elseif ($targetRef) { $tags += 'target path referenced' }
    else { $tags += 'no target path reference' }
    if ($cmd -match 'mcp|fastmcp') { $tags += 'MCP server' }
    elseif ($cmd -match 'pytest') { $tags += 'pytest worker' }
    else { $tags += 'other process' }
    if ($targetOrt) { $tags += 'target ORT native loaded' }
    elseif ($targetModule) { $tags += 'target native module loaded' }
    elseif (-not $modulesReadable) { $tags += 'module inspection unavailable' }
    else { $tags += 'no target native modules observed' }
    if ($item.ProcessId -eq $PID -or $item.ProcessId -eq $observerPid -or
        ($item.ProcessId -eq $observerParent -and $targetExe)) {
        $tags += 'audit observer; exits before repair'
    }
    $rows += [pscustomobject]@{pid=[int]$item.ProcessId; classification=($tags -join '; ')}
}
[pscustomobject]@{
    processes=$rows
    module_inspection_unavailable_count=$unreadable
    workers_stopped_attested=$false
    scope='point-in-time evidence; no Python sys.path, unloaded imports, future users or all file handles proven'
} | ConvertTo-Json -Depth 5 -Compress
""".replace("__TARGET__", literal).replace("__OBSERVER__", str(observer_pid))


def inspect_processes(target: Path) -> dict:
    if sys.platform != "win32":
        return {"available": False, "workers_stopped_attested": False}
    try:
        result = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                process_script(target, os.getpid()),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=45,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        return {"available": True, **json.loads(result.stdout)}
    except (OSError, ValueError, subprocess.SubprocessError):
        # Do not echo stderr, command arrays, or exception strings containing command lines.
        return {"available": False, "workers_stopped_attested": False}


def planned_commands(python: Path, project: Path, cache: Path, version: str) -> dict:
    helper = str(project / "scripts" / "runtime_install.py")
    common = [str(python), "-B", helper, "--python", str(python), "--cache", str(cache)]
    return {
        "audit": common,
        "preview": [*common, "--repair", "--offline", "--dry-run"],
        "repair_after_operator_attestation": [
            *common,
            "--repair",
            "--offline",
            "--workers-stopped",
            "--cpu-smoke",
        ],
        "fresh_cpu_probe_after_successful_repair": [
            str(python),
            "-I",
            "-B",
            str(project / "scripts" / "runtime_verify.py"),
            "--version",
            version,
            "--cpu-smoke",
        ],
        "uv_reinstall_plan_only": installer.build_commands(
            "uv", python, version, sync=False, repair=True, offline=True
        ),
        "required_child_settings": {
            "UV_CACHE_DIR": str(cache),
            "UV_PYTHON_DOWNLOADS": "never",
            "UV_LINK_MODE": "copy",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=installer.DEFAULT_CACHE)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    try:
        python, cache, project = args.python.resolve(), args.cache.resolve(), args.project.resolve()
        installer.require_d_path(python)
        installer.require_d_path(cache)
        version = installer.read_pins(project)
        env = installer.child_environment(python.parent.parent, cache)
        prefix = installer.validate_target(python, env, project)
        command = [
            str(python),
            "-I",
            "-B",
            str(project / "scripts" / "runtime_verify.py"),
            "--version",
            version,
        ]
        result = subprocess.run(
            command,
            env=env,
            cwd=project,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        runtime = json.loads(result.stdout)
        wheels = cached_wheels(cache, version)
        report = {
            "observed_at_utc": datetime.now(UTC).isoformat(),
            "target": str(prefix),
            "cache": str(cache),
            "version": version,
            "runtime": runtime,
            "runtime_exit_code": result.returncode,
            "cached_wheels": wheels,
            "offline_wheel_evidence": all(w["populated"] for w in wheels.values()),
            "process_evidence": inspect_processes(prefix),
            "workers_stopped_attested": False,
            "commands_plan_only": planned_commands(python, project, cache, version),
            "gpu_session_readiness": "not tested",
            "cpu_smoke": "not run by readiness audit",
        }
        print(json.dumps(report, indent=2))
        return (
            0
            if result.returncode == 0 and runtime.get("passed") and report["offline_wheel_evidence"]
            else 1
        )
    except (ValueError, OSError, KeyError, subprocess.SubprocessError):
        print(
            json.dumps({"error": "Readiness audit incomplete", "workers_stopped_attested": False})
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
