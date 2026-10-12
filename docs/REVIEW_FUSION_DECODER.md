# Fusion / decoder integration review

## Lead closure integration — 2026-10-12 20:19 CEST (18:19 UTC)

**R1–R9 are closed for their documented independent reproductions.** Review
commit `25d82b8` and its historical findings are preserved as ancestry on
`w/review-closure`. Inherited main fix `82cb330` repairs R8/R9; both tests passed
with `--runxfail` before their strict markers were removed. Test bodies remain
intact. All earlier R1–R7 regressions remain mandatory.

Scoped offline integration verification: **114 passed, 2 Windows symlink skips
in 4.41 s**, including the decoder, security and console independent pytest
directories after merging tested web fix `36a868b`. Ruff lint/format passed;
combined owner/independent Node: **35 passed, zero TODOs**. Main `e417f16` is
inherited; decoder source remains unchanged by this worker. See
[REVIEW_DECODER3.md](REVIEW_DECODER3.md) for scope and saved log location.
No new accuracy or acoustic-performance claim; spend **$0**.

## Historical independent review (preserved)

**Status after independent review three (2026-10-12): R1–R7 are closed for their
documented reproductions.** All eleven original strict-xfail cases are now
mandatory assertions. Accepted `useState` fixtures explicitly opt into
`FusionConfig(mode="identifier_dictation")`; conservative `use state` and
`click house` remain heard-first suggestions. The historical findings and
measurements below describe the original reviewed revision, not current defects.
Two newly discovered raw-span boundary defects, R8 (negation) and R9 (internal
punctuation), remain strict xfails. Current proof, owner response, artifact audit,
and limitations are recorded in [REVIEW_DECODER3.md](REVIEW_DECODER3.md).

Reviewed merged `d4ee9fa` on 2026-10-12 in the assigned review worktree.
Read `docs/TEAM.md` and `docs/ARCHITECTURE.md` fully. Changes are confined to
this document and `tests/fusion_decoder_review/`; production fixes belong to
the lead/component owners. CPU fallback only; no network/model calls, GPU,
package installs, or spend. All injected phones below are **test fixtures**,
not recognized audio or accuracy evidence.

## First review: ranked reproducible production defects

1. **R7 — High, observed on recorded real synthetic-audio ASR: exact mappings
   force ordinary words into project terms.** The fixed project context explicitly
   maps `cloud` to `Claude`, `rich` to `Rich`, and `provider` to `Provider`.
   High-confidence correct ASR `The small cloud moved across the sky.` becomes
   `The small Claude moved across the sky.` (`cloud` probability
   0.9834185242652893). Actual `the soup tasted rich after cooking.` becomes
   `the soup tasted Rich after cooking.`; `Ask the provider about the phone service.`
   becomes `Ask the Provider about the phone service.` This is the documented
   exact-mapping exception behaving as implemented, but is a product false-insertion
   defect. Remedy: treat common-language aliases as ambiguous suggestions; require
   additional semantic/acoustic evidence or explicit identifier-dictation mode
   before automatic replacement. Define this policy jointly with R1 rather than
   simply preserving every current exact mapping on decoder abstention.

2. **R1 — High: decoder abstention undoes accepted fusion.**
   `decoder/spans.py:277` reconstructs every ambiguous span with heard ASR first,
   even when fusion has accepted its unique exact context mapping. Without
   phones, `fuse('Edit: "use state"!')` yields `Edit: "useState"!`, but decoding
   yields `Edit: "use state"!`. The actual app `_ClassDecoder("decode")` reproduces
   `rename useState` -> `rename use state`. Remedy: preserve deterministic
   accepted mappings on phone/LLM abstention; distinguish accepted candidates
   from suggestions and define rollback policy for acoustic replacements.

3. **R4 — High: repeated-word alignment can delete untimed words.**
   `decoder/spans.py:118` searches WordHyp labels as a subsequence and absorbs
   unmatched text into neighboring units. Text `use use state` with only the
   second `use` and `state` timed becomes `useState` using phones for the second
   phrase. Remedy: require complete lexical-stream alignment, reject unexplained
   lexical gaps, and preserve character offsets. Fusion already rejects this
   mismatch with exact mappings disabled.

4. **R5 — High: tiny phone evidence permits deleting a whole uncertain group.**
   `decoder/spans.py:58` requires two phones and mean confidence but no coverage.
   `delete user please` (0–3 s) becomes `useState` when seven injected fixture
   phones occupy 1.1–1.2 s. Remedy: require valid chronological timings, midpoint
   selection, union coverage and evidence for every word, as fusion does; choose
   smaller admissible lexical spans rather than arbitrary low-confidence groups.

5. **R3 — High: successful raw span choice loses punctuation/layout.**
   `decoder/spans.py:199` builds heard strings by joining stripped words and uses
   shared space-joined RichTranscript. `  "use state",  now!\n` becomes
   `useState now!`. Remedy: partition original text with character offsets and
   replace lexical cores only, using lossless rendering for both selections
   and abstentions. A missing-phone-only fallback fix does not cover this path.

6. **R2 — Medium: public callable adapter drops fusion's rich input.**
   `app/pipeline.py:342` passes `rich.base` for the parameter named `transcript`,
   whereas public `decoder.decode(transcript: Transcript | RichTranscript)`
   accepts the lossless fused object. A custom decoder delegating to that API
   receives base ASR instead. Remedy: select an explicit rich-input adapter for
   span decoding while retaining Transcript input for n-best rescoring.

7. **R6 — Medium: invalid phone intervals authorize changes.**
   `_observed` relies on overlap-only PhoneSeq.slice and checks probability,
   not interval validity. Both negative `[-1,1]` and reversed `[0.6,0.4]` phone
   intervals inside a `[0,1]` word authorize `user` -> `useState`.
   Remedy: reject malformed/negative timing before slicing and validate ASR
   span intervals too. Do not silently count invalid phones as evidence.

The original review assertions deliberately described desired behavior. Eleven cases used
`xfail(strict=True)` across seven defects: any production fix becomes an XPASS
failure until the corresponding marker is removed and the reproduction reviewed.
No test declares an incorrect production result acceptable.

## Verification and reproduction

Initial review: **9 passed, 8 strict xfailed**. Re-running with `--runxfail`
confirmed **8 failed, 9 passed**, with exact outputs listed above. Seven invalid
JSON/choice batches safely retained the original text (NaN, boolean/out-of-range
IDs, invented text, duplicate keys, missing choices, fenced JSON). Unknown ASR
confidence `1.0` blocked acoustic candidate generation, as specified.

Expanded review: **15 passed, 11 strict xfailed**. Existing merged component suites
`tests/fusion tests/decoder tests/app`: **190 passed**. An initial combined run
had 185 pass / 5 setup errors because the D: basetemp parent did not exist;
after creating that parent through the replay output, the rerun passed fully.
Scoped Ruff check and format check pass. No environment packages were installed.

```powershell
Set-Location C:/Users/senni/contextvoice-wt/review-fusion-decoder
$env:PYTHONPATH = "$PWD/src"
$env:PYTHONPYCACHEPREFIX = 'D:/contextvoice-data/cache/review-fusion-decoder-pycache'
$env:UV_CACHE_DIR = 'D:/contextvoice-data/venv-cache'
$env:UV_LINK_MODE = 'copy'
$python = 'D:/contextvoice-data/lead-check-venv/Scripts/python.exe'
& $python -m pytest tests/fusion_decoder_review -q -rx -o cache_dir=D:/contextvoice-data/cache/review-fusion-decoder-pytest --basetemp D:/contextvoice-data/runs/review-fusion-decoder/pytest-tmp
# Expose the documented failures explicitly:
& $python -m pytest tests/fusion_decoder_review --runxfail -q --tb=short -o cache_dir=D:/contextvoice-data/cache/review-fusion-decoder-pytest --basetemp D:/contextvoice-data/runs/review-fusion-decoder/pytest-tmp
# Stable replay of the reviewed 40 ASR records, no model/network/LLM calls:
& $python tests/fusion_decoder_review/audit_controls.py --recordings D:/contextvoice-data/runs/review-fusion-decoder/controls-source-snapshot.jsonl --output D:/contextvoice-data/runs/review-fusion-decoder/controls-replay.json
```

## Recorded negative-control replay

Source: `D:/contextvoice-data/runs/decoder-real/controls-nbest.jsonl`, snapshot
SHA-256 `bd95e02de72a3dc43107decf37d8b2b9be9cbc158e0479d7626a622ac1720066`.
The 40 successful records cover 20 unique synthetic utterances with paired
clean/noise audio; audio SHA-256 was verified against the dataset for every record.
This is a source-selected diagnostic subset, not a random or held-out accuracy
claim. We reused recorded ASR; no new audio recognition ran in this review.

The replay reads contexts from independent dataset context files; reference text
and target terms enter shared `eval.metrics.score_text` only after predictions.
No recognized phones exist in this source. Artifact and stable source snapshot
are under `D:/contextvoice-data/runs/review-fusion-decoder/`. Each run snapshots
source bytes so a growing upstream recording cannot alter the reviewed input.
All four manifest variants (project, homophones, unrelated, none) use the same
40 ASR records; these are 160 context replays, not 160 independent utterances.

Project context: ASR recovered **2/8** terms with **0 false terms**, WER
**12/274 = 0.0438**. No-phone exact mappings recovered **4/8**, but inserted
**24 false terms / 40 utterances = 0.60**, WER **30/274 = 0.1095**; 26 outputs
changed. Mapping followed by no-phone decoder reverted all 26 changes, returning
ASR's 2/8, zero false terms and 12/274 WER. This is R1 rollback, not a demonstrated
semantic disambiguation win. Of 32 records with no target terms, 24 changed and
introduced a false term (**0.75 false terms/utterance**), with WER 26/224 vs
ASR's 6/224. Case-sensitive false-term scoring captures Rich/Provider insertions
that lowercase WER alone would hide.

The homophones variant increased selected weights to 3 and produced exactly the
same numbers. Empty and unrelated context introduced zero changes/false terms
and retained 2/8 target hits. `exact_mappings=False` also retained ASR exactly.
These comparisons implicate the unconditional unique-alias policy, not an
unbounded acoustic relevance score. Frozen negative examples are in
`test_evidence_policy.py`; fixture confidence is explicitly labelled where it
uses the contract default rather than a recorded probability.

## Research mechanisms, provenance and probability checks

- **True CT2 n-best:** The installed CTranslate2 `Whisper.generate` API confirms
  `num_hypotheses`, `return_scores`, `length_penalty` and `return_no_speech_prob`,
  and exposes no Python logits callback. The merged adapter calls that generator
  once with N hypotheses, deduplicates exact text, and retains higher-is-better
  scores; it is not repeated prompted/greedy pseudo-n-best. Existing adapter
  tests and recorded five-hypothesis control rows support wiring. The ordinary
  faster-whisper generator's first-sequence selection does not expose that n-best.
- **LLM rescoring:** Chooses existing strings only; missing terms cannot be
  invented. Score interpolation `ASR + 0.35 * plausibility` is a heuristic over
  length-normalized ASR scores, not calibrated probability or external-LM
  shallow fusion. Changed full hypotheses clear WordHyp timing, correctly.
- **Phone-constrained choices:** Strict choice JSON, allowlist validation and
  term/text identity checks work, but admissibility alone does not ensure safe
  boundaries (R3–R6). Supplied `Term.ipa` is pronunciation evidence, not proof of
  recognized audio. The actual `PhonemeEngine` consumes waveform/model logits
  with tokenizer `do_phonemize=False`, and collapses CTC runs into PhoneSeq;
  no ASR-text-to-G2P acoustic substitution was found in that production path.
- **Trie:** Stateless per-history replay protects reordered beams, and duplicated
  term rewards use maximum, not sum. Acoustic gating does not apply to logits
  bias. The implementation and docs correctly limit cancellation to accumulated
  pre-softmax deltas. In a six-token zero-logit example with term [1,2], strength
  4, the abandoned sequence [1,3] has diagnostic bonus 0 but log probability
  **-4.79869 vs -3.58352** without bias. After partial [1], an end/control token
  remains at logit 0 while unrelated text gets -2: end-to-unrelated odds increase
  by **exp(2) = 7.389**. Executable tests record these limitations; do not market
  the heuristic as an exact sequence reward or calibrated shallow fusion.
- **Collisions/weights:** Exact shared spoken forms retain ASR even with a 1e12
  versus 0.5 weight gap. High relevance cannot admit acoustically unrelated
  phones. Fusion's lexical-stream alignment rejects the repeated-word mismatch
  used in R4, showing the guard can be shared conceptually with decoder.
- **Leakage/calibration:** The live manifest evaluator loads context files rather
  than reference text/target terms. Fixture contexts/phones and scripted LLM
  choices are hand-authored and inherently curated; fixture scores are not
  accuracy evidence. `fusion_smoke` injects authored phones and G2P explicitly.
  No reference leakage was found in the inspected live paths, but only an actual
  independent acoustic-phone run can establish phonetic fusion gains.
- **Windows/API:** Public raw and Rich decoder APIs execute in the approved
  Windows CPU environment with injected phones/chat. Lazy imports do not require
  torch for these paths. App report handling preserves decoder status, but R2
  remains in generic callable routing. Real PyTorch Whisper hook/runtime
  compatibility and GPU execution are unverified; no torch fallback was added.

## Evidence limitations

Prior reported fake-phone fusion 6/6 vs no-phone 4/6 with zero false alarms in
ten cases remains synthetic wiring evidence. The six actual synthetic-audio
decoder records recovered 5/16 terms before and after n-best, with no actual
phone evidence: **zero demonstrated real-audio gain**. No actual acoustic-fusion
accuracy is measured by this review. Existing reported fullsuite451passed does
not cover the production integration failures above.

Negative controls exist at `D:/contextvoice-data/datasets/coding-controls`:
250 clips / 125 unique utterances, 120 negative, 80 near-homophone, 50 positive;
112 dev / 138 test, 125 clean / 125 noisy. The builder explicitly reports ASR
quality unmeasured. Its fixed fictional context definitions are independent of
 reference snippets. The recorded replay above evaluates real ASR output with
no-phone lexical fusion; it must not be labelled acoustic fusion performance.

New dependencies: **none**. Production/shared-file changes: **none by reviewer**;
the ranked remedies require decoder/app owner fixes. No torch fallback or
shared-venv modification was attempted.
