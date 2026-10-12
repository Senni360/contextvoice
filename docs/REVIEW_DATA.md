# Data review: offline artifact and metric validity

**Round-one record:** the ranked findings, evolving full-corpus snapshot and
test totals below are historical. The original tests and audit are integrated
in `w/review-eval-data2`; current closure evidence and unresolved objections are
in [REVIEW_EVAL_DATA2.md](REVIEW_EVAL_DATA2.md). The round-two read-only audit finds
840 public records / 560 unique WAVs / 1,155 targets, and a frozen full coding
corpus of 600 clips / 985 targets. All 30 pilot reference texts occur in the full
corpus; do not pool them. The audit writes only
`D:/contextvoice-data/runs/review-eval-data2/inventory.json`.
Merged public hardening `a6f720b` closes the collision/duplicate-key/provenance
implementation gaps; the original three data xfails passed before removal and
stronger preflight checks now pass. ContextASR historical source-audio verification
remains incomplete. The new paired/lexical companions address the missing scoring
methods, while two companion validation/provenance regressions remain open and
actual ASR remains unmeasured here.

Reviewer: `w/review-data`, 2026-10-12. Scope: four delivered public subsets,
read-only pilot/full synthetic artifacts, and adversarial public-adapter fixtures.
No dataset, builder, shared module, main checkout, or dependency file was edited.
Reviewer spend: **$0**, no network access/downloads, model calls, or GPU use.

The requested names with count suffixes are descriptive: actual directories are
`librispeech-test-clean`, `ami-technical-test`, `contextasr-english`, and
`hearincontext-english` under `D:/contextvoice-data/datasets`.

## Ranked findings and owner requests

1. **P1 — HearInContext needs benchmark-specific, paired scoring.** Its 320
   records represent 20 parents, two voices, two interpretations, and four
   conditions: **40 unique waveforms**, eight records per waveform, 80 records
   per condition. The same waveform legitimately has two homophone references;
   different references here are not an audio-mapping error. Generic TermAcc
   only scores **66 of 80 C3 rows**, with zero targets for C0/C1/U. It cannot
   measure implicit disambiguation. In **48 rows / six branch strings**,
   `branch_word` is lowercase while the reference has proper-name capitalization
   (e.g. `erie` versus `Erie`, `hess` versus `Hess`). All branches occur in their
   references after case folding; none is semantically missing under that check.
   Exact lowercase branch recall would falsely penalize correct written output.
   **14 C3 rows / seven branch strings** lack exact generic targets because of
   reference/history casing. This is a selection effect, not corrupted reference
   text. Eval owner: join scoring-only `records.jsonl` by ID, score branch recall
   with a separately declared case policy, and report each condition independently.
   Retain strict written-form TermAcc separately. Never insert sidecar labels into
   model context. For uncertainty, resample **parent groups**, retaining both
   voices/branches/conditions. Do not count 320 independent audio samples or pool
   C3 gains with C1. C0 has acoustically ambiguous paired references. Generic
   TermFA is uninformative when the context term vocabulary is empty; report
   competing-branch errors separately rather than interpreting zero as safety.

2. **P1 — ContextASR is a narrow oracle/TTS subset, not coding-context evidence.**
   All **120 IDs have the `BANK` prefix**, despite 40 varied domain-label strings.
   The complete source entity list is supplied per utterance, yielding 888 exact
   targets. This is explicit oracle information on publisher-generated TTS;
   it does not demonstrate collecting genuine repository context or performance
   on human dictation. Preserve this label in reports. The source TAR was streamed
   and is not cached: offline comparison confirms original metadata, entity lists,
   archive-member basenames/IDs, and output format, but **not the 120 source
   waveforms**. Provenance pins the HF revision and metadata hash but lacks source
   TAR/member hashes and conversion runtime versions. Data owner: on an authorized
   future build, record archive/member and output hashes plus conversion versions;
   add deterministic domain-balanced subsets rather than presenting this first
   shard sample as broad coverage.

3. **P1 — Adapter basename collisions can silently assign the wrong audio/text.**
   Offline fixtures reproduce two distinct defects. ContextASR keys metadata by
   `Path(audio).name`, so `one/same.wav` can receive `two/same.wav`'s reference.
   HearInContext flattens distinct source paths to `audio/same.wav`, overwriting
   one waveform and assigning it to both rows. Current ContextASR metadata has
   zero basename collisions; no delivered mapping corruption was found in the
   verifiable sources. Data owner: validate unique source keys/output destinations
   or preserve paths before publishing. Reproductions are strict xfails, making
   future fixes visible without modifying another worker's code.

4. **P2 — AMI strict TermAcc measures capitalization and overlapping labels.**
   References and all 22 supplied context terms are uppercase. A lowercase
   transcript can have WER 0 and TermAcc 0. `REMOTE` and `REMOTE CONTROL` can count
   the same phrase twice; 201 target-list entries are not 201 independent spoken
   mentions. Eighteen rows contain both overlapping targets. Eight speakers and
   seven meeting-session IDs from two series in shard order are a narrow jargon
   selection. Eval owner: retain headline spelling-sensitive scores, add a clearly
   named case-insensitive lexical companion, publish the fixed vocabulary, and
   report meeting/speaker strata. Do not silently rewrite preserved references.

5. **P2 — Pilot confounds voice with augmentation and overlaps the growing full
   corpus.** Pilot: 30 clips, 21 dev / nine test, ten repository contexts, eight
   voices, 49 target entries, 161.3233125 seconds. Each voice occurs in exactly one
   condition (clean/noise/room/noise-room), so it cannot estimate independent
   voice/noise effects. Its three test repositories are disjoint from dev:
   click/rich/pytest versus zod/vite/fastapi/flask/express/requests/pydantic. No
   pilot target-string overlap across dev/test was found. Full recipe v2 has all
   four conditions per observed voice; it remains an active build. Partial dev-only
   counts do not establish final test coverage. Pilot/full reuse generated requests;
   do not pool them or tune on pilot test then claim full test is unseen. Contexts
   contain actual repository paths/identifiers from the `standin` regex collector,
   while requests are generated using those same terms. This is repository-derived
   synthetic evaluation, not independently recorded user requests or validation of
   the production context collector. Snapshot details and hashes are in inventory.

6. **P2 — Validation layers have gaps despite clean current artifacts.** Strict
   eval loading checks that targets occur in references, but `evaluate()` does not
   require them to occur in the supplied ContextBundle. An adversarial contextual
   target absent from context still reaches the pipeline and is scored. The public
   validator accepts duplicate JSON keys that the strict eval loader rejects.
   Eval/data owners should close these gaps. The reviewer independently applied
   both validators plus context membership; no delivered row violates membership.

## Measured artifact checks

| Dataset | Records | Unique WAVs | Target entries | Unique audio seconds |
| --- | ---: | ---: | ---: | ---: |
| LibriSpeech | 240 | 240 | 0 | 2148.47525 |
| AMI | 160 | 160 | 201 | 1084.1799375 |
| ContextASR | 120 | 120 | 888 | 5153.3866875 |
| HearInContext | 320 | 40 | 66 | 123.08 |
| Total | **840** | **560** | **1155** | **8509.121875** |

All public rows passed strict eval manifest/context loading, public validation,
reference/context target membership, ID and sidecar alignment, positive non-silent
finite waveform checks, mono PCM16 16 kHz format, exact sidecar duration checks,
and manifest/provenance hashes. All four manifests are test-only. No full reference
sentence was exposed in model snippets/summary. No candidate word was found in
C0/C1/U histories using case-insensitive token boundaries; all supplied histories
and references equal cached publisher metadata. C3 explicitly names targets by
design. No scoring sidecar fields were added to context.

Decoded source PCM was independently converted in memory and compared sample by
sample for **240 LibriSpeech + 160 AMI + 40 HearInContext = 440 WAVs**, with zero
mismatches. LibriSpeech original transcript files and AMI parquet references/speakers
match every selected row. HearInContext source SHA256 checks pass for all 40 files.
ContextASR's 120 source references/entity lists match; its source-audio verification
limit is stated above. This verifies associations and conversion, not publisher
transcription quality or human listening judgments.

Synthetic inspection is read-only: strict loading, repository split assignment,
target/reference/context integrity, written-to-spoken mappings from supplied term
forms, source-path existence, WAV format/signal, recipe hashes, frozen fingerprints
where present, and voice/condition distributions. The audit never calls the synth
validator because that function writes `validation.json`. A changing full manifest
is explicitly marked `stable_manifest=false`; stored hash/count refer to the loaded
snapshot, not a claim about a completed 600-row build.

At the final full-corpus audit snapshot (2026-10-12 15:19:15 UTC), **298 dev rows**
had been published: 60 each for zod/vite/fastapi/flask, 58 for express, **532 target
entries**, five contexts, eight voices, 1525.275375 audio seconds. Augmentation
counts were clean 74, noise 75, room 75, noise-room 74, with every voice represented
in every condition. No test rows had yet been emitted. No context/source-file,
target-coverage, written/spoken, or recipe-hash mismatch was observed. The manifest
changed while being inspected, so these are observed counts only. **15 pilot
reference texts** were already shared with the growing full corpus. Pilot frozen
fingerprints verified without modification. Consult inventory for the exact
manifest hash; further progress can make filesystem counts differ from this review.

## Licenses and real versus synthetic sources

The 400 LibriSpeech/AMI WAVs are real recordings; the 160 unique ContextASR/
HearInContext WAVs are publisher TTS. Synthetic coding audio is Kokoro TTS.
The public source names alone do not encode this distinction, but provenance and
`docs/DATASETS.md` do; reports must carry it through.

LibriSpeech/AMI provenance documents data CC BY 4.0 and attribution. ContextASR's
retained **dataset card** declares MIT; this is not inferred from its code license,
and no separate data LICENSE was retained. Its license URL points at `main` rather
than the pinned revision, so inventory hashes the retained card. HearInContext's
retained data LICENSE/card specify Apache-2.0 for original contributions with
third-party licenses retained; VCTK reference recordings were not redistributed.
Synthetic provenance distinguishes repository licenses, Kokoro model Apache-2.0,
and wrapper MIT. These do not independently constitute a blanket speech-data
license. Keep notices/model cards with exported artifacts. This review inspected
local evidence only; it did not independently recheck websites.

HearInContext retains `source_split=train` in 272 rows, `dev` in 32, and no field in
16 while all evaluation `split` values are `test`. Source lineage alone is not
proof that adaptation data leaked into the test set. Adaptation manifests are not
cached here, so target/group/speaker disjointness against them remains unverified;
do not relabel the rows as training examples based only on that lineage field.

## Fair next experiments

- LibriSpeech: contextless WER sanity; retain the speaker-balanced 240-row subset
  label. AMI: paired fixed-vocabulary/no-context ablation with meeting and speaker
  strata, strict spelling and lexical companion metrics.
- ContextASR: paired no-context/domain-only/full-entity-list ablation on these
  same 120 BANK-family utterances. Report oracle versus coarse context explicitly.
- HearInContext: all four conditions on the same 20 parents, case-policy-aware
  homophone recall, parent-cluster uncertainty, and successful/failed counts.
  A complete strict-C3 companion can use **14 parents / 224 records / 56 C3
  targets**, excluding whole parents with incomplete exact targets rather than
  keeping an unbalanced 66-target collection. Predeclare exclusions and retain
  the all-parent benchmark-specific result alongside it.
- Coding: use dev repositories for choices; freeze the full artifact before
  final auditing, keep test repositories untouched, report voice × augmentation
  and repository strata. Treat pilot as a smoke test. Human recorded coding
  dictation remains a separate unmeasured experiment.

No ASR WER, model TermAcc, or model latency was measured by this reviewer.

## Reproduction and tests

```powershell
$env:PYTHONPATH='C:/Users/senni/contextvoice-wt/review-data/src'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:TEMP='D:/contextvoice-data/runs/review-data'
$env:TMP=$env:TEMP
$python='D:/contextvoice-data/venv/Scripts/python.exe'
& $python tests/data_review/audit.py
& $python -m pytest tests/data_review tests/data_public -q -rx `
  --basetemp D:/contextvoice-data/runs/review-data/pytest-review -p no:cacheprovider
& $python -m ruff check tests/data_review
```

Inventory: `D:/contextvoice-data/runs/review-data/inventory.json`. The audit writes
only that review artifact; source conversion comparisons use in-memory buffers.
Tests use tiny generated adversarial fixtures on D:, with downloads replaced by
local functions. **13 review tests passed, four strict xfails reproduced**;
including the existing 18 public-data tests: **31 passed, four xfailed**. Expected
failures are the two collision cases, eval context membership, and public duplicate
JSON keys; they are not passing fixes. No new dependencies were installed.
