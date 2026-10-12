# Release artifact audit

This audit builds with `uv build --wheel --offline`, installs with `uv pip install
--offline --no-deps` into two fresh Python 3.12 environments under
`D:/contextvoice-data/runs/release-audit`, and tests the wheel and editable source
entrypoints. It never syncs, installs into, or uninstalls from the shared environment.
All build caches, temporary files and outputs remain on D:. No acoustic model,
CUDA session, microphone, clipboard or paid call is used.

## Run

From the release-audit checkout in PowerShell:

```powershell
$env:PYTHONPATH = "$PWD/src"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:RUFF_CACHE_DIR = 'D:/contextvoice-data/runs/release-audit/cache/ruff'
& D:/contextvoice-data/venv/Scripts/python.exe -m pytest tests/release_audit -q -p no:cacheprovider --basetemp D:/contextvoice-data/runs/release-audit/pytest
& D:/contextvoice-data/venv/Scripts/python.exe -m ruff check scripts/release_audit_*.py tests/release_audit
& D:/contextvoice-data/venv/Scripts/python.exe scripts/release_audit_run.py --run-dir D:/contextvoice-data/runs/release-audit/final-1
```

Choose a **fresh** run directory for every invocation. Existing test environments
are never replaced. `--allow-no-ui` is only for premerge checks and explicitly
records `asset_claim: NOT_TESTED`; it cannot establish console packaging.

The local `.pth` adds the shared `site-packages` directory after the installed
package. It does not execute the shared environment's editable `.pth` files.
The launcher receives a restricted PATH and no PYTHONPATH/PYTHONHOME/VIRTUAL_ENV.
The probe also runs with `-I -B` from D:, proves ContextVoice metadata belongs to
the isolated environment, and verifies every imported ContextVoice module is
from the expected wheel or source location. Each isolated environment contains
only one local distribution: ContextVoice. Large dependencies are borrowed.

## Checks and evidence

`release_audit_artifact.py` compares source and wheel version, Python 3.12 bounds,
console-script target, optional `research` dependency, exact ORT pins, CU128
lock/source selection, every wheel member's RECORD hash, unsafe paths and excluded
private/data/model/cache payloads. After the UI merge, it compares every checked-in
web asset byte-for-byte with `contextvoice/web/` in the wheel, including local JS/CSS.
It rejects personal absolute paths embedded in those UI assets.

`release_audit_probe.py` uses real `create_app`, TestClient, static asset responses,
and one 100 ms synthetic WAV through an injected fake ASR. It checks lazy health,
context refresh, console redirects/CSP/traversal, literal browser origins,
duplicate/malformed authority headers, and bearer-token enforcement. A process
audit hook rejects socket connections and unexpected environment-file reads
(only Windows asyncio's internal loopback wake-up socketpair is exempt).
CLI help and `doctor --json --metadata-only` are exercised through each installed
executable; raw doctor/key output is not printed or stored.

Pre-UI evidence: `pre-ui-check-2/report.json` at D: built a 177,988-byte wheel with
70 members / 69 hashed RECORD entries. Both installation modes passed in 14.342 s.
There were no packaged UI assets at that revision (`2bb0f48`); no asset claim applies.
22 offline adversarial artifact/planner tests passed. The updated pre-UI probe
also passes with guarded access and 18 verified ContextVoice module paths per
installation (`pre-ui-check-4/report.json`, 7.554 s). `/docs` and `/redoc` are 404,
`/openapi.json` is 200, and the optional Whisper research adapter imports lazily
without loading Whisper or any model. Final UI evidence is pending.

## Limits

The default `contextvoice.config.REPO_MAIN` is the personal path
`C:\Users\senni\contextvoice`; its `.env` is the default secret source. The audit
sets `CONTEXTVOICE_ENV` to its own empty D: file and `CONTEXTVOICE_DATA` to an
isolated D: directory. This workaround does **not** prove default configuration
portability, and shared config was not edited. UI asset lookup itself is relative
to the installed module or checkout and requires no personal absolute path.

`uv.lock` selects torch/torchaudio `2.11.0+cu128` from the explicit CUDA 12.8 index;
both ORT distributions are pinned to `1.24.4`. The existing runtime installer
plans CPU ORT first, GPU ORT last, with `--no-deps`. Its pure planner is tested;
the audit does not run it. Wheel metadata declares generic torch/torchaudio and
does not carry uv's index selection. A plain pip wheel install therefore does
not independently guarantee CUDA 12.8: use the locked uv installation route and
documented runtime ownership repair. Borrowed dependencies do not establish a
clean, independently resolved full install. `uv lock --check --offline` validates
the checked-in lock without changing it. No fresh dependency resolution,
GPU availability, native DLL/session readiness, inference quality, browser
execution or optional research backend execution is measured.
