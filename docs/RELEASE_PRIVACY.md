# Independent release privacy review

Lead closure, 21:09 CEST: the owner extension-error fix is integrated. The original
HTTP assertion remains intact and its strict xfail is removed after verifying
credential defaults and wrapper exception details do not reach the public error.
The historical finding and earlier wheel scope below are retained.

2026-10-12; branch `w/release-privacy`, source base
`7f07ce265d4533b2aea6b122d0c30be9f2fd0324`. TEAM and ARCHITECTURE read.
Only this report, `scripts/release_privacy.py`, and `tests/release_privacy/`
are owned. No production, shared configuration, other review docs, or main edits.

## Finding P2: extension signature defaults reach public errors

`src/contextvoice/app/pipeline.py:198` puts the complete `inspect.signature`
representation in a `PipelineError` when binding an extension fails. Default
arguments can contain credential values. `src/contextvoice/app/server.py:219`
returns this exception text as HTTP 422 detail. `web/protocol.mjs:27` forwards
the detail, and the console displays it. `textContent` prevents markup execution
but does not redact secret values.

An independent fake-ASR/in-process ASGI reproduction binds an extension with a
missing required argument and a synthetic credential default. The extension
never executes; the HTTP response contains the default. No real secret was
loaded, printed, or sent. The regression has a strict xfail; `--runxfail` fails
with a boolean assertion and a redacted diagnostic. This is conditional on an
invalid extension signature, not a claim that normal built-in inference leaks.

Owner request: remove default/signature representations from `_invoke` errors;
report required parameter names or a fixed message. Preserve safe actionable
audio validation. Consider the typed `PipelineError` trust boundary when exposing
third-party exceptions. Production changes remain owner work.

## Tracked/staged and artifact evidence

`release_privacy.py` gets candidate paths exclusively through `git ls-files`.
It checks HEAD separately from the current index, so staged deletions do not
hide HEAD blobs and staged additions are included. It never walks ignored or
untracked disk files, reads a worktree environment file, imports ContextVoice,
or calls a secret service. Environment/private/audio/model/cache/run paths are
flagged before blob reads. Files above 10 MiB are flagged; text scanning is
bounded to 2 MiB per file. Non-UTF-8 and NUL-bearing content is not token-scanned.
Recognizable token/private-key patterns and entropy on quoted credential
assignments produce only rule/path/line locations. General high-entropy strings,
hashes, URLs and lockfile integrity values are not credential findings.

The 390-file source base has zero unexpected findings and zero size/path skips
in HEAD and index. One exact path/rule/value-digest exception identifies the
existing synthetic fixture
`tests/doctor/test_doctor.py:134`,
`test_secret_values_and_exception_messages_never_escape`. There is no blanket
test-file exemption; replacing that value would be reported. Final staged audit:
**394 files scanned, zero unexpected findings, zero size/path skips**. Evidence
is `D:/contextvoice-data/runs/release-privacy/audit-final.json`; its revision field
names the source base and its index snapshot includes the four owned additions.

Independently inspected existing artifact:
`D:/contextvoice-data/runs/release-audit/final-1/wheel/contextvoice-0.1.0-py3-none-any.whl`.
SHA256 `50b813d63cc155af4fbbf5cc395556b91cca7a9c44a336da294a248351a6af8d`;
202,489 bytes, 79 members, 78 verified hashed RECORD entries. No flagged
environment/audio/model/cache/run/private payload or credential patterns.
This matches the historical audit artifact for revision `1e9ad87`.

**Current wheel evidence gap:** `web/audio.mjs`, `web/console.css`, and
`web/console.mjs` differ from that wheel's bytes. Four other web assets match
the current tracked worktree bytes. Old-byte proof remains valid for the selected wheel;
current or future web packaging is not proved. The release owner must rebuild
and rerun the existing release audit after web changes; this review does not
build a new wheel or claim a future release is clean.

## Privacy contracts and limits

Read and reused existing context tests: environment/credential filenames,
Git/custom ignores, `.git`, dependency/cache directories, private ignored paths,
symlinks/junctions, token redaction, nested and multiline credential spans.
These checks pass; collection is still heuristic and bounded, and does not
protect against concurrent filesystem replacement. No extra repository clone
was made.

Ordinary unexpected API errors and context-refresh errors use generic messages.
The signature-default exception above is a concrete gap in the typed-error
path. Existing doctor tests verify value/exception-output suppression. Native
HTTP error responses expose status only, not response bodies. Bearer credentials
are sent through Authorization headers; redirects are disabled. Browser UI has
no credential entry/storage/authentication bypass. Cloud LLM stages default off
and require explicit `allow_cloud`; remote-audio permission is independent.

Current configuration defaults still read the main checkout's `.env` and keep
models/data/runs/locks on D:. Worktree tests explicitly route `CONTEXTVOICE_ENV`
to a never-created D: path and `CONTEXTVOICE_DATA` to isolated D: storage. No
actual environment file was opened. The planned `config-paths` owner change is
pending here; preserve the established main environment source and D: layout
while making explicit routing portable. This review makes no claim about its
future implementation.

Known state: local/remote HTTP has no built-in TLS. Focus/modifier/clipboard
guards are not atomic with paste and HWND cannot identify a DOM composer.
Real OS focus/paste, microphone, models, GPU, hosted providers and transport
security were not measured in this review.

## Validation and reproduction

Scoped existing plus owned tests: **190 passed, 1 skipped, 1 strict xfailed**
in **2.64 seconds**. Skip: Windows symlink privilege; junction coverage passes.
The explicit `--runxfail` reproduction fails once at the redacted boolean
privacy assertion. Owned Ruff lint/format and whitespace checks pass.
After scanner changes, owned tests passed again: **13 passed, 1 strict xfailed**
in **0.79 seconds**.

Use shared Python, `PYTHONPATH=<this worktree>/src`, `PYTHONDONTWRITEBYTECODE=1`,
the missing `CONTEXTVOICE_ENV` path above, isolated D: `CONTEXTVOICE_DATA` and
TEMP/TMP/basetemp, zero OpenRouter budget, empty API-key/token environment
variables, offline model flags and empty CUDA visibility. Commands:

```text
python -I -B scripts/release_privacy.py --wheel D:/contextvoice-data/runs/release-audit/final-1/wheel/contextvoice-0.1.0-py3-none-any.whl --output D:/contextvoice-data/runs/release-privacy/audit-final.json
python -B -m pytest tests/release_privacy tests/context tests/app/test_server_cli.py tests/app/test_polish.py tests/web_security_review/test_boundary.py tests/doctor/test_doctor.py -q -p no:cacheprovider --basetemp <fresh D: path>
python -B -m pytest tests/release_privacy/test_error_boundary.py --runxfail -q -p no:cacheprovider --basetemp <fresh D: path>
python -I -B -m ruff check --no-cache scripts/release_privacy.py tests/release_privacy
python -I -B -m ruff format --check --no-cache scripts/release_privacy.py tests/release_privacy
```

Spend $0; no new dependencies, installs, GPU/model/LLM calls, external network,
hosted secret services, real secrets, main writes or pushes. No browser,
observer, listener or server process was started; test workers are closed.
