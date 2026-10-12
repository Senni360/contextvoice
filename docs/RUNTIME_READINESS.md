# Pre-repair runtime readiness

This is a read-only preparation report, **not an attestation that target users
have stopped**. The lead plans the shared repair around 21:05 Europe/Amsterdam,
after the other workers' offline tests finish around 20:50. Clock time alone is
not evidence of quiescence. See [RUNTIME_INSTALL.md](RUNTIME_INSTALL.md) for the
existing installer and its `--workers-stopped` guard.

## Read-only audit

Run from the checkout containing the pinned project and existing helpers:

```powershell
$targetPython = 'D:\contextvoice-data\venv\Scripts\python.exe'
$cache = 'D:\contextvoice-data\venv-cache'
$env:PYTHONPATH = "$PWD\src"
$env:PYTHONDONTWRITEBYTECODE = '1'
& $targetPython -B .\scripts\runtime_readiness.py --python $targetPython --cache $cache
```

The script validates an explicit D: Python 3.12 venv and matching project pins,
runs the existing namespace/RECORD verifier in a fresh `-I -B` interpreter without
sessions, hashes populated Windows cp312 cache trees, and prints repair commands
as data only. It understands Windows uv archive-pointer files: `.lock`, `.http`,
and other-platform wheel markers do not establish a populated wheel. Archive
pointers must stay inside the selected cache. No installs, sync, network,
application imports, Torch, model inference, or GPU sessions occur.

Exit 0 means the runtime audit and pinned wheel-cache evidence passed. It never
means repair is authorized or that users stopped. Exit 1 can reflect the expected
pre-repair metadata mismatch. Process inspection availability and classifications
are separate evidence; `workers_stopped_attested` is always false.

## Measured snapshot on 2026-10-12

The successful inspection ran around 20:30–20:31 local time; PIDs are ephemeral.
Machine-local JSON is under `D:\contextvoice-data\runs\runtime-readiness\`.

- Shared CPU metadata **1.31.0**, GPU metadata/imported namespace **1.24.4**.
  GPU RECORD: **325 hashed entries, zero failures**. CPU RECORD: **65 failures**,
  including CPU-exclusive files; metadata and exclusive ownership fail readiness.
  The two installed distributions overlap on **317 paths**. No shared repair ran.
- Both **1.24.4 cp312 Windows x64** wheel archives are populated in the selected
  D: uv cache. CPU cache has **320 hashed entries**, GPU cache **322**, all matching.
  Cache wheels have original wheel RECORDs; installation adds/rewrites entries,
  so these counts differ from installed RECORD counts. This is byte consistency
  evidence, not wheel authenticity or a promise about every future uv operation.
- **72 MCP-classified processes** had separate executables and no observed target
  native modules. Additional interpreter inspection found paired **separate venv
  launchers and base/embedded executables** for Python MCP servers. These are not
  target-venv executable paths. We did not inspect their running `sys.prefix` or
  inject code; this does not prove their complete Python import search paths.
- Active pytest evidence included PID **95276**, a target executable, and PID
  **94852**, a base interpreter with **target ORT native modules loaded**, despite
  no target path in that child's command line. PID **74248** referenced the target
  in a pytest command. These block an all-users-stopped claim at that snapshot.
- In the existing **isolated** `runtime-install-venv`, the existing verifier's
  fresh CPU-only Identity probe passed: one thread per pool, explicit
  `CPUExecutionProvider`, float32 **[1.25] → [1.25]**, GPU RECORD **325/325** hashes.
  No model or GPU inference ran. Shared post-repair CPU readiness remains untested.

A repeat around **20:33** successfully inspected processes and observed no loaded
target ORT modules. The latest `pre-repair.json` is that repeat, not the earlier
PID snapshot above. Metadata still failed, cached wheel evidence passed, and
`workers_stopped_attested` remained false. Neither snapshot settles pending worker
completion or prevents later target launches.

## What all target users stopped requires

Finish all workers using the target interpreter, tests, application servers,
notebooks, background tasks and any host importing files from its site-packages.
Also stop launchers and child/base-interpreter processes using the target runtime.
Check loaded module paths, not just `ExecutablePath`: Windows venv launchers can
start a base executable whose command line contains only a script or `-m pytest`.
An ORT DLL/PYD under the target venv is positive evidence of a target user and a
potential Windows native-file lock regardless of executable location.

The process audit inspects executable paths, command lines and loaded modules
internally. Process rows expose **PID + classification only**, never complete
command lines, environment variables, or raw errors. Unavailable inspection is
reported. The snapshot does not enumerate every file handle, Python search path,
unloaded module or future launch, and cannot automatically attest quiescence.
No observed target DLL does not establish that a process cannot use the venv.

The lead must reconcile worker completion and known background users, arrange
that no new target work launches during repair, and resolve unknown relevant
processes with their owners. Audit/probe observers exit before repair; the existing
installer itself deliberately stays alive but imports ORT only in fresh children.
Do not indiscriminately kill MCP servers or human processes. Separate MCP venvs
with no target access evidence are not automatically target users; owner knowledge
and the final snapshot must support that distinction. Re-run immediately before
repair and only then decide whether `--workers-stopped` is truthful.

## Minimal offline sequence for the lead

```powershell
$targetPython = 'D:\contextvoice-data\venv\Scripts\python.exe'
$cache = 'D:\contextvoice-data\venv-cache'

# Read-only readiness; pre-repair failure is expected with CPU metadata 1.31.0.
& $targetPython -B .\scripts\runtime_readiness.py --python $targetPython --cache $cache

# Preview only: no attestation, installation, sync, sessions or network.
& $targetPython -B .\scripts\runtime_install.py --python $targetPython --cache $cache --repair --offline --dry-run

# ONLY after confirmed target-user quiescence and preventing new target launches.
& $targetPython -B .\scripts\runtime_install.py --python $targetPython --cache $cache --repair --offline --workers-stopped --cpu-smoke
if ($LASTEXITCODE -ne 0) { throw 'Repair failed; keep target workers stopped.' }

# Optional independent fresh CPU-only check after the helper's successful check.
& $targetPython -I -B .\scripts\runtime_verify.py --version 1.24.4 --cpu-smoke
```

Repair sets `UV_CACHE_DIR` to the D: cache, `UV_PYTHON_DOWNLOADS=never`, and
`UV_LINK_MODE=copy`; it clears inherited `VIRTUAL_ENV`/`PYTHONPATH` for children.
The exact two mutation commands from the existing helper are:

```powershell
# Plan only; prefer the guarded helper above instead of executing these directly.
uv --no-config pip install --python $targetPython --no-deps --only-binary ':all:' --reinstall-package onnxruntime --index-url https://pypi.org/simple --offline 'onnxruntime==1.24.4'
uv --no-config pip install --python $targetPython --no-deps --only-binary ':all:' --reinstall-package onnxruntime-gpu --index-url https://pypi.org/simple --offline 'onnxruntime-gpu==1.24.4'
```

CPU first, GPU last. No full project sync and no transitive dependency install.
The helper's explicit index URL is still offline under `--offline`. Keep workers
stopped if either install or verification fails; there is no transactional rollback.
GPU provider listing does not establish GPU session readiness. This worker runs
no GPU probe; the lead may later use one scheduled existing clip if needed.

## Offline checks

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:PYTHONDONTWRITEBYTECODE = '1'
& 'D:\contextvoice-data\venv\Scripts\python.exe' -B -m pytest .\tests\runtime_readiness -q -p no:cacheprovider
& 'D:\contextvoice-data\venv\Scripts\python.exe' -B -m ruff check --no-cache .\scripts\runtime_readiness.py .\tests\runtime_readiness
& 'D:\contextvoice-data\venv\Scripts\python.exe' -B -m ruff format --check --no-cache .\scripts\runtime_readiness.py .\tests\runtime_readiness
```

Tests use synthetic wheels and mocked subprocesses. No new dependencies or changes
to shared files, frozen code, or runtime install/verify helpers are required.
