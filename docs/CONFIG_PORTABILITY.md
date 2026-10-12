# Configuration portability audit

Research branch: `w/config-portability`. Runtime `src/contextvoice/config.py`,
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

The user has authorized this shared file for workers. Keep its selection for
ongoing paid calls; this audit neither inspects nor changes it:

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

Recommend keeping the explicit route during ongoing paid work. A subsequent
portable default is beneficial for fresh clones/wheels, with this narrow contract:

1. Source mode requires the exact `src/contextvoice/config.py` layout and a
   `pyproject.toml` at that source root. Do not walk ancestor trees looking for envs.
2. A normal source checkout or source archive selects `<source-root>/.env`.
3. For a linked worktree, read only `<source-root>/.git` (`gitdir:` pointer),
   then the indicated Git directory's `commondir`. Resolve relative `gitdir`
   from the source root; resolve relative `commondir` from the Git directory.
   A recognized common directory named `.git`, with `pyproject.toml` in its
   parent, selects that parent's `.env`. Both main and worker now select one file.
4. A wheel lacks the exact source marker/layout and selects `<cwd>/.env`.
   Explicit `CONTEXTVOICE_ENV` remains the dependable route from any launch cwd.
5. Never run Git, invoke a subprocess, access the network, inspect env contents,
   or search personal file trees while choosing a default. Bound metadata reads
   to 4 KiB each. Malformed/missing/unreadable metadata falls back to source-root.
6. Keep the existing `load_dotenv(...)` call, explicit override semantics,
   `secret()`, budgets, mkdir behavior and D: storage/cache defaults intact.

The tested implementation is `_metadata()` plus `default_repo_main()` in
[`scripts/config_portability.py`](../scripts/config_portability.py). For the
lead's patch, copy those two standard-library-only helpers into `config.py`
before the current `REPO_MAIN` assignment, then make this sole assignment change:

```diff
-REPO_MAIN = Path(r"C:\Users\senni\contextvoice")  # main checkout; holds the only .env
+REPO_MAIN = default_repo_main(Path(__file__), Path.cwd())
 load_dotenv(os.environ.get("CONTEXTVOICE_ENV", REPO_MAIN / ".env"))
```

Do not import the research script from production: wheel packaging includes
`src/contextvoice`, not `scripts`. The script's CLI and `proposed_env()` are
audit-only. `proposed_env()` can skip all root discovery for an explicit value;
the minimal production assignment above still computes `REPO_MAIN` metadata even
when explicit env wins. Neither computation opens `.env` files.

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
& $python -m ruff check scripts/config_portability.py tests/config_portability
& $python -m ruff format --check scripts/config_portability.py tests/config_portability
& $python scripts/config_portability.py
```

The diagnostic prints only path selections/booleans, reads source code plus exact
Git metadata, and never imports runtime config. It does not read or load the
selected env file. Tests execute actual config source with an isolated fake
environment, stub loader and stub mkdir. Explicit env fixtures use absent synthetic
paths; default characterization records the literal path without touching it.
The real-dotenv check uses only an absent synthetic path. All temp/cache outputs
are on D:.

Measured with the shared Python 3.12 interpreter: **24 passed, 3 expected failures
in 0.38 s**; Ruff lint and formatting checks pass. Actual-config checks also prove
the same explicit absent shared-file route for main, worker and target wheel layouts.
The three strict expected
failures prove today's default limitation for relocated checkout, linked worktree,
and wheel. Proposal tests cover normal checkout/archive, unrelated cwd, relative
and absolute pointers/common directories, spaces in paths, malformed/oversized/
undecodable/missing metadata, separate Git dir fallback, absent main marker,
wheel layout, explicit override and reads restricted to `.git`/`commondir`.

After the lead implements the helper, remove the strict xfail marker from
`test_desired_actual_default_portability` and replace the literal-only
characterization test with the new default contract. All three acceptance cases
must then pass against actual config, in addition to the proposal tests. Keep
the explicit and storage contract tests unchanged. Wheel behavior was simulated
by module layout; no wheel was built or installed in this audit.

No new dependencies. No shared-file edits, env reads, pushes, or paid-call changes.
