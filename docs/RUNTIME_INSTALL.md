# Windows ONNX Runtime installation

The current `pyproject.toml` and `uv.lock` pin **both** `onnxruntime==1.24.4`
and `onnxruntime-gpu==1.24.4`. Kokoro requires the CPU *distribution metadata*;
the GPU wheel provides the imported `onnxruntime` package and also supports
`CPUExecutionProvider`. These Windows wheels own 317 overlapping paths.
Matching versions alone do not establish which native runtime was installed last.

Use `scripts/runtime_install.py` to audit an explicit environment, or explicitly
request repair / project sync. Its default performs **no installation or sync**.
Every repair reinstalls the pinned CPU wheel first, then **forces the pinned GPU
wheel last**, with `--no-deps`. Verification runs in a new isolated interpreter
after installation, avoiding stale imports and loaded DLLs in the helper process.

## Safety and prerequisites

- Windows x64, Python 3.12 venv, uv on PATH (tested: Python 3.12.13, uv 0.11.24).
- The target interpreter and uv cache must resolve to absolute paths on D:.
  Default cache: `D:\contextvoice-data\venv-cache`.
- Stop **all processes using the target venv** before mutation. Shared-environment
  repair/sync requires `--workers-stopped`, an operator attestation, not automatic
  process detection. Do not supply it while workers are active. Only the dedicated
  `D:\contextvoice-data\runtime-install-venv` experiment is exempt from that flag.
- The helper requires an existing venv. It rejects system Python, another Python
  version, ambiguous/mismatched runtime pins, and an interpreter outside that venv.
- `--sync` uses `uv sync --locked` in the selected project, targeting the explicit
  venv through `UV_PROJECT_ENVIRONMENT`. An existing, current `uv.lock` is required;
  the helper never generates/updates it. Sync may remove extraneous packages and
  install the entire project including Torch. Request it only when this is intended.
- `--offline` restricts uv to populated cache contents; it fails if wheels or
  metadata are missing. Audit and CPU smoke require no network.
- Windows native imports require the Visual C++ runtime. CUDA/cuDNN and driver
  compatibility remain separate GPU prerequisites; see the
  [ORT installation guide](https://onnxruntime.ai/docs/install/) and
  [CUDA provider guide](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).

## Operator commands

Run in the project checkout containing these scripts. PowerShell's `&` and quoted
paths support spaces. No environment activation is needed.

```powershell
$targetPython = 'D:\contextvoice-data\venv\Scripts\python.exe'
$env:PYTHONPATH = "$PWD\src"

# Read-only audit. No sessions are created without --cpu-smoke.
& $targetPython -B .\scripts\runtime_install.py --python $targetPython

# Preview the exact sync / reinstall commands, with no mutation or full audit.
& $targetPython -B .\scripts\runtime_install.py --python $targetPython --sync --dry-run

# ONLY after all target-environment users have stopped: repair metadata and natives.
& $targetPython -B .\scripts\runtime_install.py --python $targetPython --repair --workers-stopped --cpu-smoke

# ONLY when the operator requests full locked project sync, after users have stopped.
& $targetPython -B .\scripts\runtime_install.py --python $targetPython --sync --workers-stopped --cpu-smoke
```

`--sync` already includes repair; `--repair` alone does not synchronize unrelated
dependencies. Add `--offline` to either mutation command for a cached-only run.
Audit/repair exit 0 only when verification passes; failures exit 1. A failed repair
can leave a partially installed runtime: stop and audit/repair before resuming work.
Child processes use argument arrays, no shell, and `CREATE_NO_WINDOW`; their output
is captured and printed after each command. GPU DLLs are never loaded into a session
by this helper, and it does not import Torch or the application.

## Exact isolated procedure tested on 2026-10-12

The shared venv was not installed into, uninstalled from, or synced. Its existing
interpreter was used to create a separate venv and run the offline pure-helper tests.
The following minimal experiment used only NumPy and the two ORT distributions:

```powershell
$env:UV_CACHE_DIR = 'D:\contextvoice-data\venv-cache'
$env:UV_PYTHON_DOWNLOADS = 'never'
$isolatedPython = 'D:\contextvoice-data\runtime-install-venv\Scripts\python.exe'
uv venv --python 'D:\contextvoice-data\venv\Scripts\python.exe' 'D:\contextvoice-data\runtime-install-venv'
uv pip install --python $isolatedPython 'numpy==2.2.6'
uv pip install --python $isolatedPython --no-deps 'onnxruntime==1.24.4'
uv pip install --python $isolatedPython --no-deps 'onnxruntime-gpu==1.24.4'
& $isolatedPython -I -B .\scripts\runtime_verify.py --version 1.24.4 --cpu-smoke

# Reverse the last-writer order, using cached wheels and forced reinstall.
$env:UV_LINK_MODE = 'copy'
uv --no-config pip install --python $isolatedPython --no-deps --offline --reinstall-package onnxruntime-gpu 'onnxruntime-gpu==1.24.4'
uv --no-config pip install --python $isolatedPython --no-deps --offline --reinstall-package onnxruntime 'onnxruntime==1.24.4'
& $isolatedPython -I -B .\scripts\runtime_verify.py --version 1.24.4

# Recover using the helper; no project sync or transitive dependency install.
& $isolatedPython -B .\scripts\runtime_install.py --python $isolatedPython --repair --offline --cpu-smoke
```

Measured by comparing each installed file with its distribution's RECORD SHA256
and size, followed by a fresh import:

- **CPU then GPU:** both metadata versions and imported version 1.24.4;
  GPU RECORD has 326 entries, **325 hashed entries match**, plus unhashed RECORD
  itself. All five GPU native files match. CPU RECORD has 324 entries and 323
  hashed entries; five overlapping hashes differ as expected under GPU ownership.
  Providers listed: TensorRT, CUDA, CPU.
- **GPU then CPU:** metadata/imported versions still 1.24.4, but **five GPU hashes
  fail**, including `onnxruntime.dll`, `onnxruntime_providers_shared.dll`, and
  `onnxruntime_pybind11_state.pyd`. Provider names become Azure and CPU. Audit exits 1.
- **Offline helper repair:** restores all 325 GPU hashes, both pinned metadata
  versions, and the GPU provider list. The explicit one-thread CPU-only Identity
  session returns float32 `[1.25]` from `[1.25]`. No GPU session/inference ran.

Local evidence is under `D:\contextvoice-data\runs\runtime-install\`:
`cpu-first_gpu-last.json`, `gpu-first_cpu-last.json`, and `repair.log`.
These are machine-local artifacts, not repository inputs.

## Offline development checks

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:PYTHONDONTWRITEBYTECODE = '1'
& 'D:\contextvoice-data\venv\Scripts\python.exe' -m pytest .\tests\runtime_install -q -o cache_dir='D:/contextvoice-data/runs/runtime-install/pytest-cache'
& 'D:\contextvoice-data\venv\Scripts\python.exe' -m ruff check --no-cache .\scripts\runtime_install.py .\scripts\runtime_verify.py .\tests\runtime_install
& 'D:\contextvoice-data\venv\Scripts\python.exe' -m ruff format --check --no-cache .\scripts\runtime_install.py .\scripts\runtime_verify.py .\tests\runtime_install
```

Tests use fake distributions/runtime modules and mocked children: they perform no
installation, network, real ORT import, GPU work, or model inference. They cover
pin validation, no-mutation defaults, shared-worker safeguards, sync/repair ordering,
failure short-circuiting, Windows paths/hidden children, metadata/import provenance,
and same-version native overwrites detected by exact hashes.

## Limits and dependency impact

There are **no new project dependencies** and no shared-file changes. Repair replaces
only the two ORT wheels; it does not repair their transitive dependencies. The minimal
experiment intentionally omitted ORT's declared flatbuffers/packaging/protobuf/sympy
dependencies: core import and this tiny CPU session worked, but it is not a complete
application environment or a claim that `uv pip check` passes. Normal project setup
must provide all declared dependencies from the lockfile.

The dual-distribution workaround leaves expected CPU RECORD disagreements at five
overlapping paths; removing or reinstalling either wheel later can remove/overwrite
the imported package. Re-run the GPU-last repair after any package-manager operation
that touches either runtime. A plain `uv sync` or automatic `uv run` sync can change
ownership even with matching pins; use the helper for sync and `uv run --no-sync`
when intentionally preserving an already audited environment. See uv's
[sync semantics](https://docs.astral.sh/uv/concepts/projects/sync/) and
[environment targeting](https://docs.astral.sh/uv/concepts/projects/config/).

Hashes establish consistency with installed RECORD metadata, not a signature or
independent wheel authenticity check. CUDA/TensorRT provider **listing is not GPU
session readiness**. GPU inference, model/ASR/Kokoro behavior, full project sync,
Torch compatibility, and end-to-end dependency health were not tested here.
Full sync was checked by command-plan tests and an isolated `--sync --dry-run` only.
The helper is synchronous and has no transactional rollback.
