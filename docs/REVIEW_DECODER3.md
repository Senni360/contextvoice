# Independent fusion / acoustic / LLM decoder review three

## Lead closure integration — 2026-10-12 20:19 CEST (18:19 UTC)

`w/review-closure` preserves review commit `25d82b8` as an ancestor. Main's
decoder fix `82cb330` is inherited through `22f149e`; R8 negation and R9 internal
punctuation now pass their unchanged independent assertions. Only their strict
xfail decorators were removed. R1–R7 remain mandatory regression tests.

Scoped independent pytest with `--runxfail` passed **114 tests, 2 Windows
symlink skips** before and after marker removal. Final rerun after adopting
owner web fix `36a868b` and syncing main `e417f16`: **114 passed, 2 skipped
in 4.41 s**. Scope: `tests/fusion_decoder_review`, `tests/web_security_review`,
and the console review's actual `tests/web_review` directory. Scoped Ruff lint
and format checks passed; combined owner/independent Node: **35 passed, no
TODOs**. Logs: `D:/contextvoice-data/runs/review-closure/pytest-webfix-final.txt`
and `node-webfix-final.txt` in the same directory.

This is integration closure of the documented reproductions, with injected
phones and chat fixtures. No new acoustic/model/GPU/cloud execution, real mic,
OS clipboard, dependencies or direct production edits; the tested web source
is inherited unchanged by merge. Spend **$0**. Historical
measurements below are preserved and were not remeasured.

## Historical independent review (preserved)

2026-10-12; worker `w/review-decoder3`, worktree
`C:/Users/senni/contextvoice-wt/review-decoder3`. Read `docs/TEAM.md` and
`docs/ARCHITECTURE.md` fully. Reviewer edits only `tests/fusion_decoder_review/`,
`docs/REVIEW_FUSION_DECODER.md`, and this document. Production fixes are inherited
parents, not reviewer edits. Shared Windows Python 3.12 venv; worktree `src` on
PYTHONPATH; review artifacts on D:. No installs, secrets, acoustic inference,
GPU jobs, live LLM calls, shared-file edits, subagents, or main push; spend $0.

## Original brief, prior findings, and owner response

Independently audit fusion/acoustic/LLM correctness, Windows compatibility,
honest evidence, uncertainty and offsets, and optional dependencies. Prior
`w/review-fusion-decoder` recorded eleven strict xfails across R1–R7: accepted
candidate rollback, public callable routing, punctuation/layout loss, repeated
word alignment, sparse phone coverage, invalid intervals, and forced semantic
aliases. Its original report is preserved as historical evidence in
`REVIEW_FUSION_DECODER.md`; all prior owned files were restored from that branch.

Owner response: `w/decoder-real` reported all 17 independently selected cases
passing with `--runxfail` and 153 decoder/app tests. It added full lexical
alignment, exact exterior offsets, per-word phone evidence, chronological
nonoverlapping intervals, conservative 50% coverage, and ordered fallback.
The app owner repaired public `decode` callable routing. Fusion calibration
added a conservative semantic-alias guard, subsequently including `use state`
and `click house`. These responses close the original reproductions; they do
not establish safety for all possible replacement boundaries.

## Ranked unresolved findings

1. **R8 — High: acoustically present negation can be deleted by the raw decoder.**
   `build_uncertain_spans` groups adjacent low-confidence words and admits a
   context term solely through normalized phone distance. Source `not use state`,
   word windows `[0,.3]`, `[.3,.65]`, `[.65,1]`, all confidence .2, and fixture
   phones `n ɑ t j u z s t eɪ t` covering `[0,1]` at confidence .9 produce
   `useState` after allowed candidate 1 is selected. Distance is **3/11 = .2727**,
   within default .45; coverage passes for every word. The fixture explicitly
   represents the negation phones, but they get swallowed with the group. This is an unsafe
   admissibility defect even though the injected selector deliberately chooses
   the alternative. Remedy request to decoder owner: constrain lexical boundaries
   and preserve negation, selecting a smaller safe span or abstaining.

2. **R9 — Medium: interior punctuation is deleted on successful raw selection.**
   Source `"use; state"` with two aligned low-confidence WordHyps and full
   matching fixture phones becomes `"useState"`, distance 0. Exterior quotes
   survive, but the semicolon inside the grouped lexical interval disappears.
   `spans.py` trims only the exterior lexical core; it does not preserve clause
   separators within that core. Remedy request: split/reject grouping across
   meaningful internal punctuation. Existing R3 quote/comma/layout reproduction
   remains closed.

Both new safety tests use strict xfail with desired behavior. `--runxfail`
exposes the exact incorrect output; no incorrect result is asserted acceptable.
Injected phones and scripted choices are **unit fixtures**, not measured audio
accuracy or evidence that a real model would choose those replacements.

## Closed findings and expanded contract checks

- R1: accepted fusion order survives missing phones; heard-first suggestions
  stay heard-first. Eight mixed-span cases force the error handler to execute
  while another span is accepted, covering invalid schema, timeout, candidate-0
  abstention and missing phones. Rendering, candidate order, subtype, copied
  candidate lists and unmutated inputs are checked.
- R2: public callable receives the exact fused rich input, not its base transcript.
- R3: successful replacement preserves exterior quotes/comma/whitespace/newline.
- R4: missing repeated-word alignment abstains. A complete repeated-word stream
  replaces only the timed uncertain occurrence and preserves neighboring text.
- R5/R6: sparse evidence, malformed intervals and duplicated overlap cannot
  authorize a raw replacement. A deterministic CTC fixture proves blank frames
  cannot inflate coverage and that separate identical phones survive blank runs.
- R7: cloud/Claude, rich/Rich, provider/Provider and the new ambiguous camel-case
  aliases remain heard-first in conservative mode, even with extreme relevance.
- Optional dependencies: a fresh subprocess blocks imports of torch, Whisper,
  CT2, transformers, ONNX, faster-whisper and phonemizer; decoder/adapters import
  and construct lazily, and no-phone decoding abstains. Cached IPA also supports
  injected selection when optional G2P raises ImportError. This does not validate
  fresh real acoustic execution in an environment lacking those dependencies.
- The first related-suite run had 306 pass / one stale app expectation failure:
  `test_real_fusion_and_resolver_with_mocked_local_chat` still expected automatic
  `useState`. Rebase inherited the app owner's `f688fb8` expectation update
  through `0a43eaa`; the final suite has **307 passes**. Reviewer did not modify
  that test. R1 did not reopen.

## Independent audit of actual saved DEV/test evidence

`audit_decoder_evidence.py` reads nine complete final row reports plus the
four-context report under `D:/contextvoice-data/runs/decoder-real`. It recomputes
shared evaluator term/WER counts, validates saved stage medians, allowlisted
selection IDs/text/phone distances, empty failure lists, completion fields where
present, manifest hashes, frozen-policy hashes, and selected pilot split IDs.
All **280** cached ASR records (30 pilot, 250 controls) have verified WAV hashes.
All **42** distinct phone sidecars have matching audio/sidecar hashes, model
revision, CPU provenance, valid chronological nonoverlapping intervals, and
**20 ms** frame boundaries. Independently calculated interval-union coverage
matches every saved word diagnostic. The audit does not re-infer any phones.

**490** referenced exact-request cache records match model IDs and historical
client latency. Full cache keys cannot independently prove the original request
contents because the cache records store ChatResult rather than messages; request
hash construction was inspected in `scripts/decoder_round2.py`. Provenance is
consistent across recorded files, not a substitute for independently rerunning
the models. These audit limits are intentional under the $0/no-inference brief.

The DEV-only grid objective independently selects frozen phone parameters
`[.20,.60,.04,.15]` and n-best weight **1.25**. Pilot test IDs do not overlap
tuning IDs; all **21 dev / 9 test** rows follow manifest split selection.
Research 15% coverage is dev-tuned; production remains **50%** and abstains on
all 30 pilot rows. Sparse CTC nonblank runs do not prove absent speech; G2P
expected counts in diagnostics never become acoustic evidence.

Recomputed pilot test: baseline/n-best **0/10** terms; phone-only **2/10**;
phone-plus-full-context LLM **3/10**, **3 false terms**, WER **35/96**; no-phone
context LLM **4/10**, **4 false terms**, WER **30/96**. Phone LLM stage p50
**75.17 ms** is cached replay including candidate generation; its separate
historical client-call p50 is **1361.58 ms**, all five recorded stage requests
cache hits. No-phone LLM p50 **.543 ms** similarly contrasts with **1133.10 ms**
historical client time. No fresh end-to-end latency is measured, and stage
medians must not be summed.

Recorded pre-guard full controls test: **138 clips / 69 clean-noise pairs**;
context mapping **6/30** terms with **92 false terms**, context LLM **6/30**
with **53 false terms**. Those full-run rows lack phone sidecars. The separate
recognized-phone controls contain only **6 dev + 6 test negative clips**, zero
targets, all phone LLM abstentions; zero false terms there does not measure
positive recall. Four contexts replay the same 138 ASR outputs (**552** replays,
not independent utterances). Wrong-context retained outputs do not validate
unrestricted context selection.

Saved same-backend CPU trie test confirms **0/10** target hits for strength 0
and frozen strength 2, false terms **1 → 2**, WER **41/96 → 40/96**. No-context
matches all zero-strength outputs. Optional real CPU execution is supported by
the saved reports; this reviewer did not run it. Existing tests retain the
pre-softmax cancellation/normalized-probability limitation.

Saved app reports also predate the guard: **6 false terms / 9 pilot test clips**
and **4 / 6 phone-backed negative test clips**. They establish integration
execution on their recorded revision, not current production accuracy.

## Current guard replay and verification

Read-only replay of all 250 cached controls across four independent dataset
contexts writes `D:/contextvoice-data/runs/review-decoder3/controls-guard-replay.json`.
All audio hashes match; no phones or LLM calls are used. Current project and
homophone-weighted test contexts each recover **4/30** terms, **zero false
terms**, WER **55/936**, versus ASR **0/30**, zero false terms, **63/936**.
Empty/unrelated context retains ASR. All **200 no-target rows** across DEV/test
remain unchanged. No-phone decoder preserves all four accepted changes and
the other suggestions. This is measured lexical replay on synthetic controls,
not acoustic improvement or a general safety claim.

Reproduction in the assigned worktree:

```powershell
$env:PYTHONPATH = "$PWD/src"
$env:PYTHONPYCACHEPREFIX = 'D:/contextvoice-data/cache/review-decoder3-pycache'
$env:PYTHONIOENCODING = 'utf-8'
$env:TEMP = 'D:/contextvoice-data/runs/review-decoder3'
$env:TMP = $env:TEMP
$python = 'D:/contextvoice-data/venv/Scripts/python.exe'
& $python -m pytest tests/fusion_decoder_review -q -rx -o cache_dir=D:/contextvoice-data/cache/review-decoder3-pytest --basetemp D:/contextvoice-data/runs/review-decoder3/final-owned
# Explicitly exposes R8/R9 (two expected failures):
& $python -m pytest tests/fusion_decoder_review/test_followup_regressions.py -k 'raw_group_cannot or raw_choice_cannot' --runxfail -q --tb=short -o cache_dir=D:/contextvoice-data/cache/review-decoder3-pytest --basetemp D:/contextvoice-data/runs/review-decoder3/final-open
& $python -m pytest tests/fusion tests/decoder tests/app -q -m 'not gpu and not network' -o cache_dir=D:/contextvoice-data/cache/review-decoder3-related --basetemp D:/contextvoice-data/runs/review-decoder3/final-related
& $python tests/fusion_decoder_review/audit_decoder_evidence.py
& $python tests/fusion_decoder_review/audit_controls.py --output D:/contextvoice-data/runs/review-decoder3/controls-guard-replay.json
& $python -m ruff check tests/fusion_decoder_review --no-cache
& $python -m ruff format --check tests/fusion_decoder_review --no-cache
```

New dependencies: none. Shared-file requests: none. Production requests: decoder
boundary safeguards for R8/R9.

Final owned tests: **41 passed, 2 strict xfailed**; exposing only open regressions
with `--runxfail`: **2 failed, 15 deselected**, exact outputs above. Related offline
fusion/decoder/app suites: **307 passed**. Scoped Ruff check and format check pass.
The historical eleven markers are gone; only the two new defects remain marked.
Logs, replay snapshots and `evidence-audit.json` are under
`D:/contextvoice-data/runs/review-decoder3/`. Initial four-context audit expansion
misread `source_records=250` as selected rows; corrected to independently check
`distinct_utterances=138` and `replay_rows=552` before final successful audit.

Clean rebase onto main **`3cafd24`** completed after the decoder merge `dba66ca`.
Final diff adds only the seven owned review files; no production file differs
from main. The 307-test run used main `02ded72`'s identical fusion/decoder/app
production and tests; later main changes through `3cafd24` affect benchmark
scripts/tests and documentation only. Owned tests, Ruff, and current guard
replay were repeated after the final rebase. Working tree is clean.
