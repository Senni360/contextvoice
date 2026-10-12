# Alpha release checklist

Use this as a gate for a specific commit, environment and pipeline configuration.
Unchecked items remain unverified; a passing inventory or mocked test is not an
acoustic or manual desktop acceptance result. The sprint build cutoff is
**2026-10-12 21:20 CEST**, with the lead's final report due **21:40 CEST**.

## Integration and scope

- [ ] Record the candidate commit and `git status --short --branch`; release from
  a clean branch rebased onto current main, with only assigned changes committed.
- [ ] Runtime doctor, conservative fusion and app-polish are merged. Confirm
  `--no-asr-hints`, `--fusion-mode conservative`, desktop `--output annotated`
  and `--include-system-note` in actual CLI help before advertising them.
- [ ] Read [TEAM.md](TEAM.md), [ARCHITECTURE.md](ARCHITECTURE.md),
  [PLAN.md](PLAN.md), [RUNTIME.md](RUNTIME.md), and [APP.md](APP.md).
- [ ] All dependencies, model assets, datasets, caches and run artifacts live
  under `D:\contextvoice-data`; no secrets, private clips, generated large files,
  `.env`, or reports with sensitive context are staged in Git.
- [ ] New dependencies/shared-file requests have explicit owners. Do not repair
  shared runtime packages during another worker's inference or run `uv sync`.

## Read-only and offline checks

From the release checkout, run the environment setup in
[QUICKSTART.md](QUICKSTART.md), including worktree `PYTHONPATH`, D: caches/temp,
offline hub settings and a zero OpenRouter budget. Then:

```powershell
$checks = 'D:\contextvoice-data\runs\release-guide'
New-Item -ItemType Directory -Force -Path $checks | Out-Null
& $python -m contextvoice.cli --help
& $python -m contextvoice.cli transcribe --help
& $python -m contextvoice.cli serve --help
& $python -m contextvoice.cli desktop --help
& $python -m contextvoice.cli doctor --help
& $python -m contextvoice.doctor --help
& $python -m contextvoice.doctor --metadata-only
& $python -m contextvoice.doctor --json `
  | Set-Content -Encoding utf8 "$checks\doctor.json"
& $python -m pytest tests/app tests/doctor -q -m 'not gpu and not network' `
  -p no:cacheprovider --basetemp "$checks\pytest-temp"
& $python -m ruff check src/contextvoice/cli.py src/contextvoice/app `
  src/contextvoice/doctor.py tests/app tests/doctor --cache-dir "$checks\ruff-cache"
& $python -m ruff format --check src/contextvoice/cli.py src/contextvoice/app `
  src/contextvoice/doctor.py tests/app tests/doctor --cache-dir "$checks\ruff-cache"
git diff --check
```

- [ ] Every command exits successfully; record pass/deselect/skip counts and
  elapsed time for the exact candidate. If a check fails, resolve or disclose it.
- [ ] Read-only doctor report confirms the intended interpreter and D: paths;
  do not treat missing optional packages as a selected pipeline failure.
- [ ] State doctor scope honestly: no `.env` read, network request, model load,
  inference, CUDA allocation/session test, installation or automatic repair.
  Budget is an unlocked snapshot; reservations remain charged.
- [ ] Review doc links, shell quoting and exact commands against the merged CLI.
  CLI help must remain available without microphone, clipboard or model imports.
- [ ] Report offline tests as injected/mocked validation. Never call fixture
  transcripts, fake phones or scorer demonstrations real ASR results.

## Policy checks with injected engines

- [ ] Defaults are ASR hints **off**, fusion **conservative**, no phoneme model,
  decoder or resolver, and plain delivery. Context remains available to fusion.
- [ ] `--asr-hints` and `identifier_dictation` are deliberate, separately recorded
  opt-ins. Parakeet cannot be credited with acoustic context hinting.
- [ ] Annotated output preserves ambiguity; plain output uses accepted choices.
  The interpretation note is optional and requires annotated desktop output.
- [ ] Default desktop avoids clipboard/focus APIs. `--paste` requires original
  window/control focus and released keys, skips unsafe delivery, and never Enter.
- [ ] Remote audio requires `--allow-remote`; non-loopback listeners also require
  a token. Cloud model processing independently requires an enabled LLM stage,
  non-Ollama model and `--allow-cloud` before engines load.
- [ ] API limits, 409 busy behavior, browser-origin rejection, token checks,
  generic provider failures and shutdown/delivery cancellation are covered.
- [ ] Empty heard speech cannot become context-only output or a downstream request.
  Context evidence is not trusted as an instruction; a system note alone is not
  an injection defense.

## Acoustic and performance evidence — separate scheduled work

These checks load models and may use the shared GPU. Run only in an assigned
lane; they are not part of the release-guide worker's $0 read-only verification.

- [ ] Successfully transcribe a known nonempty cached recording with the selected
  model/device. Record actual backend/provider, versions and complete model
  provenance; advertised CUDA alone is insufficient. Keep audio/output on D:.
- [ ] Preserve failures, fallbacks and attempted/succeeded/failed counts. A partial
  run is not a completed baseline, and failed CUDA attempts are not GPU timing.
- [ ] Measure cold load separately from warm held-session inference, and actual
  end-to-end file/API/desktop latency including context, lock waits and delivery.
  Record clip duration, sample count, hardware, contention and cache policy.
- [ ] Explicitly account for per-call CUDA release: the app worker does not hold
  an engine session across requests, so held-session warm timings are not typical
  production response times. Do not promise the plan's <1.5 s goal as achieved.
- [ ] Compare plain ASR, hints, alias-only fusion and recognized-phone fusion on
  matched inputs. Distinguish lexical spelling gains from acoustic-phone gains.
- [ ] Score exact written TermAcc, context-term TermFA, WER and latency together;
  include ordinary-word negatives, unrelated context and silence. Parakeet's
  strict written spelling failures are not automatically semantic failures.
- [ ] Freeze selection on DEV before TEST. Disclose pilot/test exposure, overlap
  exclusions, synthetic generation bias and production context coverage. Paired
  public benchmarks require their declared parent-level scoring, not independent
  rows or pooled condition claims; see [PAIRED_METRICS.md](PAIRED_METRICS.md).
- [ ] Do not claim a robust recognized-phone or LLM win without matched acoustic
  evidence and acceptable negative insertion behavior. Constructed resolver
  fixtures and same-fixture prompt tuning are not held-out speech benchmarks.

## Manual Windows acceptance — record before claiming support

- [ ] File transcription produces inspectable plain/annotated/JSON output from
  the intended checkout; warnings/errors reach stderr and exit status is recorded.
- [ ] A real microphone records correctly, Ctrl+Alt+Space press/release works,
  duration cap/overflow handling works, and Ctrl+C prevents late delivery.
- [ ] Terminal-only desktop mode works without clipboard changes. Explicit paste
  reaches the original composer without submission; focus changes/held keys skip
  it. Check clipboard replacement behavior using disposable text.
- [ ] Local server/client transcription works, including context refresh and
  annotated delivery. Health alone is not acceptance. Check shutdown releases
  engines and microphone resources.
- [ ] If remote or BYOK modes are in release scope, test them under separate
  explicit authorization and budget. Never print tokens or keys. Do not label
  bearer-token HTTP as encrypted/public deployment support.

## Release statement

- [ ] Link measured source reports and state configuration/cohort limits. Preserve
  the distinction between human recordings, publisher TTS, coding TTS, scripted
  scoring artifacts and injected fixtures.
- [ ] State unmeasured items plainly: broad human dictation accuracy, robust noisy
  behavior, recognized-phone/LLM benefit, manual OS delivery and end-to-end latency
  where no acceptance measurement exists.
- [ ] Record dependencies, shared requests, spend and remaining limitations in the
  worker handoff (at most 400 words). No release-guide edits to REPORT/STATUS,
  shared contracts, config, utility, LLM client or project metadata; no push.
