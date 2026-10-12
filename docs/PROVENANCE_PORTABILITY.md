# Frozen provenance portability review

The initial review below is historical. The accepted implementation follow-up at
the end supersedes its two auditor blockers.

Independent, zero-spend review on `w/provenance-portability`, based on checkout
`36d3e9fd8bbe213fbed3ea56b7949936a584f669` (2026-10-12). Scope is saved
fingerprints, numeric policies, identities and offline response reconstruction.
No audio decoding, ASR/phone/model inference, GPU, downloads, dependency installs,
freeze regeneration, policy selection, or edits to producer artifacts occurred.

## Findings

1. **Resolver-controls v3 has a verifier portability defect, not source drift.**
   Its six repository source entries are four raw-byte matches and two exact
   CRLF-to-LF equivalents: `scripts/resolve_controls.py` and
   `src/contextvoice/resolve/controls.py`. All eight external data/config/report
   entries match raw bytes. Git reports `core.autocrlf=true`, with index LF and
   working tree CRLF for both affected files. A changed threshold, trailing space,
   bare CR, or JSON line ending does not qualify as equivalence.

   `resolve_controls_audit.py` compares `source_hashes()` dictionaries literally.
   The current dictionary also contains this review worktree's absolute paths,
   while the freeze contains the original resolver-controls worktree paths. It
   therefore fails its first `"frozen code/data/config changed"` assertion here.
   Even after remapping those keys, the two raw Python hashes still fail. The
   frozen producer runner's `test` stage uses the same raw dictionary comparison
   and would reject before replay with `"code, config, or source data changed
   after freeze"`. Do not run that stage as a verification workaround: it writes
   reports/rows and may pay for missing cache entries.

2. **Fusion acoustic release source verification is portable in this checkout.**
   The actual `fusion_acoustic.implementation_hashes()` and
   `fusion_acoustic_cohort.fingerprint()` match controls-v3 (10 entries) and
   coding-v2 (11 entries). All entries match after the existing Python CRLF-to-LF
   conversion. Report-to-freeze hashes, byte-exact readiness/source/manifest
   snapshots, producer identity dictionaries and exact row coverage pass for
   controls TEST 69 and coding TEST 171. Numeric config, selected trial, enable
   flags and DEV identities remain equal to their preserved numeric freezes.

   Controls v2 parameter time is 16:42:26.544490 UTC; v3 release time is
   16:46:32.370006 UTC. These timestamps differ intentionally; the numeric policy
   does not. Coding numeric time stays 17:02:56.251616 UTC across v1/v2, with the
   vocabulary release at 17:11:39.843180 UTC. The catalog's source freeze predates
   numeric selection, and all ten catalog hashes pass. This agrees with the
   `review-report/audit-round4.json` source audit: its coding TEST gain is 107
   target hits through orthographic/alias formatting, with zero acoustic
   increment. This review does not reproduce that report's statistics wholesale.

3. **Model-comparison and compatibility readers already handle the resolver
   source issue correctly.** `resolve_model_compare.verify_frozen()` remaps only
   the original resolver-controls repository prefix, then accepts raw bytes or
   exact CRLF-to-LF equivalence for `.py` files. Dataset/config/report/row hashes
   and prompt identities remain constrained. `validate_plan()` and
   `resolve_compat_replay.validate_repair()` pass.

   The existing model audit passes for 500 saved rows / 488 historical requests;
   every saved response is replayed through its unchanged validator. Compatibility
   reproduces all 250 Sonnet rows, with 500 original response checks, matching
   saved reports except their replay timestamp. Transport is explicitly mocked
   to fail unless an individual response replay supplies its saved result.
   The model audit's historical cost printout is **not new spend**.

4. **Public-human all400 saved evidence remains verifiable, but the current full
   audit command has a source-membership blocker.** The READY→report→plan/scored
   hash chain, handoff and producer-recording hashes pass. All 400 cache keys,
   exact key inputs, producer identities and transcript payload hashes pass.
   Saved equality remains 400 plain / 400 aliases; this is a checked historical
   report claim, not a newly executed alias replay.

   Of the 21 saved producer source paths, 20 match raw bytes and only
   `scripts/public_human_run.py` needs LF equivalence. ASR `component_digest()`
   passes. Fusion fails first with
   `KeyError: 'src\\contextvoice\\fusion\\calibration.py'`: the reader enumerates
   today's complete fusion directory, which includes a file absent from the
   historical producer manifest. This is a membership/version assumption, not a
   CRLF mismatch in the frozen alias consumer. Merely normalizing Python bytes
   cannot repair this error.

   Read-only `git show` checks establish that historical audit commit `080c031`
   contains all 21 saved source versions (matching either LF or CRLF checkout
   bytes), the exact saved audit script version, and the six-file historical
   fusion set. Producer plan commit `2b7f27f429b59381d5f0205591c79202de82a098`
   also contains all 21 versions, but predates the audit script.

## Safe fix requests to the lead

- Change only the **unfrozen auditor** `scripts/resolve_controls_audit.py` to
  reuse `resolve_model_compare.verify_frozen(final)` for its initial freeze
  gate, or implement precisely that contract: remap the known old repository
  prefix to the active checkout; compare each saved entry's raw SHA256 first;
  allow only `.py` CRLF→LF SHA256 equality; keep external data and artifact bytes
  exact; validate config, system prompt, DEV report and held-out IDs. Add the
  numeric/whitespace/JSON rejection regressions supplied here. Leave frozen
  `scripts/resolve_controls.py`, resolver implementation, policies and saved
  hashes unchanged. Provide a separate audit destination to avoid overwriting
  the old `audit.json`. The inherited model helper already enforces the essential
  contract; avoid unrestricted basename remapping or general text normalization.
- For public-human, make `component_digest()` report a clear historical-source
  membership error instead of an accidental KeyError, and support an explicitly
  pinned historical source root/version for exact replay. Use the manifest and
  saved producer component identities to validate that source tree. Do not simply
  ignore unlisted files while claiming the entire current implementation equals
  the producer. If manifest-based enumeration is used instead, prove that the
  replay imports/executes no unpinned component source. No producer hash should
  be recomputed from today's directory and substituted into a saved identity.

The documented workaround is this review's bounded reader below, which preserves
the freezes and verifies saved responses and identities. For a future full human
alias replay, the lead can prepare an isolated historical checkout at `080c031`,
verify its bytes against the saved manifest and audit-script hash, and invoke its
`public_human_audit.py` into a fresh owned D: directory. That replay was not run
here; it reads audio and adds work beyond this bounded source audit.

## Commands and limitations

Existing commands were inspected before selecting checks:

- `scripts/fusion_acoustic.py --phase test` and
  `scripts/fusion_acoustic_cohort.py --phase controls-test|test` replay caches but
  write new reports/snapshots. There is no dedicated `verify` action. This review
  checks their actual source-fingerprint gates, immutable policy relationships,
  source snapshots and producer identities without their replay loops.
- `scripts/resolve_controls_audit.py` is offline but fails its raw/path gate and
  writes its audit under the input output directory; it was not invoked to mutate
  that directory.
- `scripts/resolve_model_audit.py` and `resolve_model_compare.py audit` are offline
  but write original-directory audit files. This review calls their reader/replay
  functions with the audit write intercepted in memory.
- `scripts/resolve_compat_replay.py verify` writes `offline-verification` inside
  its original directory. This review validates its existing plan and redirects
  its replay functions into the new reviewer output directory, then compares
  saved reports.
- `scripts/public_human_audit.py --run-dir <fresh-D-path>` checks producer
  membership before audio replay. Its two component gates were exercised
  directly; a full all400 audio replay was not attempted.

```powershell
$env:PYTHONPATH='C:/Users/senni/contextvoice-wt/provenance-portability/src'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
& D:/contextvoice-data/venv/Scripts/python.exe -B scripts/provenance_portability.py `
  --output D:/contextvoice-data/runs/provenance-portability/NEW-AUDIT `
  --replay-verifiers
& D:/contextvoice-data/venv/Scripts/python.exe -B -m pytest `
  tests/provenance_portability -q -p no:cacheprovider `
  --basetemp=D:/contextvoice-data/runs/provenance-portability/NEW-PYTEST
& D:/contextvoice-data/venv/Scripts/python.exe -B -m ruff check `
  scripts/provenance_portability.py tests/provenance_portability --no-cache
```

`NEW-AUDIT` must be a fresh child of the reviewer namespace; the script refuses
existing directories. Results and compatibility rows are written only there.
Tests put temp files and inherited lock isolation in the same namespace.
Thirteen regression tests pass; scoped Ruff check/format pass. New dependencies:
none. New spend: $0. No push.

Final evidence: `D:/contextvoice-data/runs/provenance-portability/verified-20261012/`
contains `audit.json`, `historical-source-check.json`, and fresh `compat-replay/`
rows/reports/frames. Before/after SHA256 checks confirm 42 original top-level
artifacts across the five audited result directories retained their exact bytes.
Regression temporary files are under `provenance-portability/pytest-final-20261012`.

Producer implementation hashes identify the code/backend that generated saved
transcripts/phones. Current consumer hashes identify the code being used to read
or reconstruct them. Their difference is not permission to relabel saved caches
as freshly generated by current code. This audit validates recorded model asset
and audio identities but does not rehash model weights/audio, reload models,
remeasure latency, or establish fresh end-to-end reproducibility.

## Accepted implementation follow-up (2026-10-12)

Only the two unfrozen auditors, this document and owned tests change. The controls
auditor now delegates its source/config/selection gate to the existing strict
`resolve_model_compare.verify_frozen()`. `--audit-path` is mandatory and must be
a fresh D: file outside the input producer directory. Redirecting the truth
dataset root is rejected. The preserved runner and resolver remain untouched.

The human auditor validates every recorded source file, allowing only exact Python
LF/CRLF checkout equivalence. Component identities retain the producer's recorded
path spelling, source membership and byte hashes, even when current checkout line
endings differ. Additions such as `fusion/calibration.py` are recorded separately
in the new plan under `audit_unexecuted_component_additions`. A scoped runtime
guard rejects execution of an unrecorded ContextVoice source file or a component
loaded from another checkout. Added dormant calibration code therefore cannot
bypass changed matcher, scorer, types, configuration or other recorded sources.
The guard restores any prior profiler after success or failure.

Existing backend dependency checks remain mandatory. Cache key inputs, exact
producer identity, audio hash, key digest and payload digest remain checked;
cached transcript structure and text must also equal the producer row. A
self-consistent rehashed substituted transcript is rejected. Reference/target
truth remains outside the alias consumer arguments and enters only scoring.
The alias result must equal the original producer text before a successful audit
is published. No new model calls or protocol changes are introduced.

`tests/provenance_portability/test_auditor_fixes.py` adds adversarial coverage for
dormant versus executed additions, changed used and other recorded sources,
foreign checkout code, LF checkout of CRLF fingerprints, missing/escaping sources,
dependency drift, key/identity/context/audio substitution, scoring-truth fields,
rehashed transcript replacement and redirected truth roots. Together with the
original regression tests, **30 tests pass**. Scoped Ruff check/format pass.

The acceptance driver invokes the fixed controls audit, full current-code all400
human cached replay, unchanged model audit/500-response reconstruction and
250-row compatibility replay. It compares all human variant texts/statuses/metrics
with the preserved all400 scored rows and checks original artifact hashes before
and after. Outputs stay in a fresh `provenance-portability` child directory.

```powershell
# Use the same PYTHONPATH/offline/no-bytecode environment documented above.
& D:/contextvoice-data/venv/Scripts/python.exe -B `
  scripts/resolve_controls_audit.py `
  --audit-path D:/contextvoice-data/runs/provenance-portability/NEW-CONTROLS.json
& D:/contextvoice-data/venv/Scripts/python.exe -B `
  tests/provenance_portability/replay_current.py `
  --output D:/contextvoice-data/runs/provenance-portability/NEW-ACCEPTANCE
& D:/contextvoice-data/venv/Scripts/python.exe -B -m ruff check `
  scripts/resolve_controls_audit.py scripts/public_human_audit.py `
  tests/provenance_portability --no-cache
```

Evidence under `provenance-portability/fixed-acceptance-20261012`: 400 exact human
texts and metrics, 500 original model response replays, 250 compatibility rows and
61 unchanged original artifacts. The standalone human replay also passed with
400 plain / 400 alias matches. All ASR timing remains recorded producer timing;
the new wall time measures cached validation/alias reconstruction only. New
dependencies and new spend remain zero. No push.
