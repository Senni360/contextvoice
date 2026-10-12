# Fusion / decoder integration review

Reviewed merged `d4ee9fa` on 2026-10-12 in the assigned review worktree.
Read `docs/TEAM.md` and `docs/ARCHITECTURE.md` fully. Changes are confined to
this document and `tests/fusion_decoder_review/`; production fixes belong to
the lead/component owners. CPU fallback only; no network/model calls, GPU,
package installs, or spend. All injected phones below are **test fixtures**,
not recognized audio or accuracy evidence.

## First review: ranked reproducible production defects

1. **R1 — High: decoder abstention undoes accepted fusion.**
   `decoder/spans.py:277` reconstructs every ambiguous span with heard ASR first,
   even when fusion has accepted its unique exact context mapping. Without
   phones, `fuse('Edit: "use state"!')` yields `Edit: "useState"!`, but decoding
   yields `Edit: "use state"!`. The actual app `_ClassDecoder("decode")` reproduces
   `rename useState` -> `rename use state`. Remedy: preserve deterministic
   accepted mappings on phone/LLM abstention; distinguish accepted candidates
   from suggestions and define rollback policy for acoustic replacements.

2. **R4 — High: repeated-word alignment can delete untimed words.**
   `decoder/spans.py:118` searches WordHyp labels as a subsequence and absorbs
   unmatched text into neighboring units. Text `use use state` with only the
   second `use` and `state` timed becomes `useState` using phones for the second
   phrase. Remedy: require complete lexical-stream alignment, reject unexplained
   lexical gaps, and preserve character offsets. Fusion already rejects this
   mismatch with exact mappings disabled.

3. **R5 — High: tiny phone evidence permits deleting a whole uncertain group.**
   `decoder/spans.py:58` requires two phones and mean confidence but no coverage.
   `delete user please` (0–3 s) becomes `useState` when the only two injected
   phones occupy 1.1–1.2 s. Remedy: require valid chronological timings, midpoint
   selection, union coverage and evidence for every word, as fusion does; choose
   smaller admissible lexical spans rather than arbitrary low-confidence groups.

4. **R3 — High: successful raw span choice loses punctuation/layout.**
   `decoder/spans.py:199` builds heard strings by joining stripped words and uses
   shared space-joined RichTranscript. `  "use state",  now!\n` becomes
   `useState now!`. Remedy: partition original text with character offsets and
   replace lexical cores only, using lossless rendering for both selections
   and abstentions. A missing-phone-only fallback fix does not cover this path.

5. **R2 — Medium: public callable adapter drops fusion's rich input.**
   `app/pipeline.py:342` passes `rich.base` for the parameter named `transcript`,
   whereas public `decoder.decode(transcript: Transcript | RichTranscript)`
   accepts the lossless fused object. A custom decoder delegating to that API
   receives base ASR instead. Remedy: select an explicit rich-input adapter for
   span decoding while retaining Transcript input for n-best rescoring.

6. **R6 — Medium: invalid phone intervals authorize changes.**
   `_observed` relies on overlap-only PhoneSeq.slice and checks probability,
   not interval validity. Both negative `[-1,1]` and reversed `[0.6,0.4]` phone
   intervals inside a `[0,1]` word authorize `user` -> `useState`.
   Remedy: reject malformed/negative timing before slicing and validate ASR
   span intervals too. Do not silently count invalid phones as evidence.

The review assertions deliberately describe desired behavior. Eight cases use
`xfail(strict=True)` across six defects: any production fix becomes an XPASS
failure until the corresponding marker is removed and the reproduction reviewed.
No test declares an incorrect production result acceptable.

## Verification and reproduction

Initial review: **9 passed, 8 strict xfailed**. Re-running with `--runxfail`
confirmed **8 failed, 9 passed**, with exact outputs listed above. Seven invalid
JSON/choice batches safely retained the original text (NaN, boolean/out-of-range
IDs, invented text, duplicate keys, missing choices, fenced JSON). Unknown ASR
confidence `1.0` blocked acoustic candidate generation, as specified.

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
```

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
reference snippets. Further no-phone/oracle-text auditing is ongoing and must
not be labelled ASR or acoustic performance.

New dependencies: **none**. Production/shared-file changes: **none by reviewer**;
the ranked remedies require decoder/app owner fixes. No torch fallback or
shared-venv modification was attempted.
