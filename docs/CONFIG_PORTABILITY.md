# Configuration portability implementation and audit

Lead integration, 20:41 CEST: `config.py` now uses the tested metadata helper.
Relocated source checkouts choose their own root; standard linked worktrees choose
their common main checkout; installed wheels choose the working directory.
Explicit `CONTEXTVOICE_ENV` still takes precedence and D: storage defaults remain.
The three former expected failures are ordinary acceptance tests after wiring.
The historical unwired findings and proposal evidence below are retained.

Branch: `w/config-portability`. The packaged metadata helper is implemented in
`src/contextvoice/config_paths.py`; lead wiring is still pending. Shared `config.py`,
TEAM, dependency declarations and D: defaults are unchanged. No env file was
opened by this audit; no keys, models, GPU, network or paid calls were used.

## Current behavior and safe route today

`config.py` sets `REPO_MAIN` to `C:\Users\senni\contextvoice` and calls:

```python
load_dotenv(os.environ.get("CONTEXTVOICE_ENV", REPO_MAIN / ".env"))
```

That default works for the original main checkout and its workers because they
all reference the same literal main `.env`. Moving the main checkout or installing
a wheel does not change the literal. Cwd `.env`, source checkout `.env`, and Git
common-root `.env` are **not** defaults today. An installed wheel also retains
the literal. There is no evidence here that an actual user's credentials loaded;
the tests record path selection through a fake loader.

Use a **nonempty absolute** `CONTEXTVOICE_ENV` path in the launching process before
importing any ContextVoice modules. Existing dotenv defaults leave already-set
process variables in place (`override=False`). Relative overrides resolve against
cwd; avoid those for workers and services. A missing nonempty explicit path does
not fall back to another `.env` (verified against the installed python-dotenv).
An empty string is passed through today and may trigger dotenv's own discovery;
it is not a safe way to disable env loading.

The user has authorized this shared file for workers. Keep its selection when
running paid calls; this work neither inspects nor changes it:

```powershell
$env:CONTEXTVOICE_ENV = 'C:/main/shared.env'
$env:PYTHONPATH = 'C:/Users/senni/contextvoice-wt/config-portability/src'
$python = 'D:/contextvoice-data/venv/Scripts/python.exe'
# Run the intended worker command with this interpreter and environment.
```

For an installed wheel, use the same explicit env path and its target interpreter;
omit the source `PYTHONPATH`. The target environment's location does not identify
the main checkout. Each worker/service must receive the same explicit path if it
needs one shared file. Setting it in one unrelated shell does not configure other
processes. No copying of keys into worker trees is necessary.

Keep storage on D:. `CONTEXTVOICE_DATA` still defaults to
`D:\contextvoice-data`; model/dataset/run/lock subdirectories and cache `setdefault`
behavior are retained. An explicit data override remains supported. Env location
portability does not justify changing the storage requirement.

## Lead-only minimal runtime patch request

The lead accepted the portable default implementation. Keep the explicit route
for existing worker launches. The new helper has this narrow contract:

1. Source mode requires the exact `src/contextvoice/config.py` layout and a
   `pyproject.toml` at that source root. Do not walk ancestor trees looking for envs.
2. A normal source checkout or source archive selects `<source-root>/.env`.
3. For a linked worktree, read only `<source-root>/.git` (`gitdir:` pointer),
   then the indicated Git directory's `commondir`. Resolve relative `gitdir`
   from the source root; resolve relative `commondir` from the Git directory.
   The Git directory must be `<common>/worktrees/<worker-id>`; the common
   directory must be named `.git`, with `pyproject.toml` in its parent.
   The helper returns that parent, so main and worker select one main `.env`.
4. A wheel lacks the exact source marker/layout and selects `<cwd>/.env`.
   Explicit `CONTEXTVOICE_ENV` remains the dependable route from any launch cwd.
5. Never run Git, invoke a subprocess, access the network, inspect env contents,
   or search personal file trees while choosing a default. Bound metadata reads
   to 4 KiB each (one extra byte detects overflow). Empty, multiline, invalid
   UTF-8, control characters, ambiguous Windows drive/root-relative paths,
   cyclic/missing/unreadable or unconventional metadata falls back to source-root.
6. Keep the existing `load_dotenv(...)` call, explicit override semantics,
   `secret()`, budgets, mkdir behavior and D: storage/cache defaults intact.

The authoritative implementation is
[`src/contextvoice/config_paths.py`](../src/contextvoice/config_paths.py), with
public API `default_repo_main(config_file: Path, cwd: Path | None = None) -> Path`.
It imports only `pathlib`, performs no import-time I/O, reads no environment
variables, and never loads dotenv. Source/default roots are normalized; wheel
fallback is the supplied cwd or `Path.cwd()`. The helper returns a directory,
not an env filename. Root/lead must make only this import and assignment change
in shared `config.py` after merging:

```diff
+from contextvoice.config_paths import default_repo_main

-REPO_MAIN = Path(r"C:\Users\senni\contextvoice")  # main checkout; holds the only .env
+REPO_MAIN = default_repo_main(Path(__file__))
 load_dotenv(os.environ.get("CONTEXTVOICE_ENV", REPO_MAIN / ".env"))
```

Wheel packaging already includes `src/contextvoice`, so no build/dependency edit
is needed. Do not import the historical research script from production. The
unchanged `scripts/config_portability.py` retains the initial audit prototype;
runtime helper tests are authoritative for malformed/unconventional layouts.
The minimal production assignment computes `REPO_MAIN` metadata even when an
explicit env wins. The unchanged `load_dotenv` call selects explicit values
verbatim (including relative/empty values) and retains `override=False`. Neither
path computation opens `.env` files; only the existing loader opens its selected
file during normal application use.

Separate Git directories, bare main repositories, broken/stale pointers and
unconventional source layouts are intentionally unsupported as shared-root
defaults. Use an explicit env path there. A source-root fallback can select a
worker-local `.env` if one exists; do not rely on automatic sharing after a
metadata failure. Wheel cwd selection can similarly choose the launch directory's
file; use the explicit route when that directory is not controlled.

The helper validates layout/markers, not the identity of a project or authenticity
of Git pointers. Git metadata is trusted checkout metadata. This is not credential
discovery. Do not apply the default change to a session that relies on the old
literal unless that session already has its intended explicit env selection.

## Verification and adoption tests

```powershell
New-Item -ItemType Directory -Force D:/contextvoice-data/runs/config-portability | Out-Null
$env:PYTHONPATH = 'C:/Users/senni/contextvoice-wt/config-portability/src'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CONTEXTVOICE_ENV = 'D:/contextvoice-data/runs/config-portability/absent.env'
$env:RUFF_CACHE_DIR = 'D:/contextvoice-data/runs/config-portability/ruff-cache'
$python = 'D:/contextvoice-data/venv/Scripts/python.exe'
& $python -m pytest tests/config_portability -q -p no:cacheprovider `
  --basetemp D:/contextvoice-data/runs/config-portability/pytest
& $python -m ruff check src/contextvoice/config_paths.py tests/config_portability
& $python -m ruff format --check src/contextvoice/config_paths.py tests/config_portability
& $python scripts/config_portability.py
```

The diagnostic prints only path selections/booleans, reads source code plus exact
Git metadata, and never imports runtime config. It does not read or load the
selected env file. Tests execute actual config source with an isolated fake
environment, stub loader and stub mkdir. Explicit env fixtures use absent synthetic
paths; default characterization records the literal path without touching it.
The real-dotenv check uses only an absent synthetic path. All temp/cache outputs
are on D:.

Measured with the shared Python 3.12 interpreter: **66 passed, 3 expected failures
in 1.01 s**; Ruff lint and formatting checks pass. Actual-config checks also prove
the same explicit absent shared-file route for main, worker and target wheel layouts.
The three strict expected failures prove the unwired config's default limitation
for relocated checkout, linked worktree, and wheel. Helper tests cover normal
checkout/archive, unrelated cwd, relative
and absolute pointers/common directories, spaces in paths, malformed/oversized/
undecodable/missing metadata, separate Git dir fallback, absent main marker,
wheel layout, explicit override and reads restricted to `.git`/`commondir`.
Runtime-only checks cover every relative/absolute pointer/common combination,
CRLF and normalized parent segments, bounded byte reads, multibyte overflow,
control/multiline metadata, drive-relative values, self/root pointers,
commondir cycles, simulated symlink-resolution cycles, unreadable metadata,
and rejection of an unrelated existing common `.git`. Wheel checks forbid all
source/Git marker probes. Six independent tests wire the exact proposed assignment
into the config AST in memory and pass the default/explicit contract for source,
worktree and wheel while asserting the original D: default. No shared file is
written by that test.

After the lead wires the helper, remove the strict xfail marker from
`test_desired_actual_default_portability` and replace the literal-only
characterization test with the new default contract. All three acceptance cases
must then pass against actual config, in addition to the proposal tests. Keep
the explicit and storage contract tests unchanged. Wheel behavior was simulated
by module layout; no wheel was built or installed in this audit.

No new dependencies. No shared-file edits, env reads, pushes, or paid-call changes.
