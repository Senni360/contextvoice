# Experimental heard-first speech repair suggestions

Call this API explicitly; production fusion and the application remain unchanged:

```python
from contextvoice.fusion.suggestions import SuggestionConfig, suggest

rich = suggest(transcript, actual_pre_clip_context)
assert rich.plain() == transcript.text
for span in rich.spans:
    if span.ambiguous:
        heard = span.candidates[0]       # ALWAYS the retained ASR text
        alternatives = span.candidates[1:]  # exact supplied context Term.text
```

`suggest(Transcript, ContextBundle | None, *, config=None) -> FusedTranscript` is
for manual uncertainty review or an explicitly selected candidate-only decider.
It never auto-replaces. Candidates have `source="context"`, not `"phonetic"`.
Both strings are phonemized by CPU eSpeak: this is a **text-derived G2P proxy**,
not observed acoustic phones. `phones=None`; no PhoneSeq, model confidence or
calibrated probability is invented. `Candidate.score` is a similarity heuristic:
`0.85 * (1 - proxy_distance) + 0.15 * lexical_similarity`. The heard score of 1
is a retention/ranking convention, not ASR confidence. Context relevance only
orders the bounded search. Cached `Term.ipa` is ignored and recomputed from text.

All original punctuation/whitespace survives, including leading/trailing spaces.
Nonoverlapping spans partition the original character sequence; concatenate
`span.heard` to calculate character offsets. Real ASR timestamps are copied only
when the complete word alignment agrees; unavailable timestamps are `(0, 0)`.
Unchanged spans can have no candidates, with `span.best == span.heard`.

Default limits: 128 eligible terms, 3 forms/term, 3 words/span, 3 alternatives/span,
8 review spans, 256 transcript tokens, 4096 transcript characters and context
terms, 80 characters/term. Configuration validates hard upper limits. Overlong
inputs fail closed. Backend G2P failures discard suggestions and retain the ASR.
Short ordinary words and negation/function/syntax words are excluded. Three-letter
uppercase strings permit acronym errors. Candidate forms require the same token
count, and punctuation/newline/path/snake/hyphen boundaries cannot be swallowed.
Already-correct context terms are protected, including their subspans. A generic stem/inflection guard excludes number, tense, possessive and suffix grammar edits; it may sacrifice genuine lexical repairs.

The caller must supply actual context captured before the clip. The API does not
accept a reference, target label, audio, or synthetic phoneme evidence. It cannot
prove intent, detect all ordinary words, or verify the provenance of supplied
context. It deliberately sacrifices some identifiers containing function words.

## CPU replay and configuration freeze

Run from this worktree using the shared Python environment and local source:

```powershell
$env:PYTHONPATH = 'C:/Users/senni/contextvoice-wt/s2-repair/src'
$env:PYTHONUTF8 = '1'
$repairData = 'D:/contextvoice-data/datasets/s2-hard-human-v000'
& D:/contextvoice-data/venv/Scripts/python.exe scripts/repair_s2.py `
  --manifest "$repairData/manifest.jsonl" `
  --hypotheses "$repairData/hypotheses.jsonl" `
  --fa-inventory "$repairData/fa-inventory.jsonl" `
  --freeze-config D:/contextvoice-data/runs/s2-repair/frozen-v2.json `
  --output D:/contextvoice-data/runs/s2-repair/dev-frozen-v2
```

To replay TEST, replace `--freeze-config` with
`--split test --config D:/contextvoice-data/runs/s2-repair/frozen-v2.json` and use
a separate output directory. TEST requires a frozen configuration and the same
generator source hash (LF-normalized so cherry-picks remain portable). Never tune
on TEST or overwrite a freeze after examining its results. The v2 defaults were
frozen at 2026-10-13 15:38:03 UTC, before its regression replay. Version 1 had already seen these controls and exposed inflection proposals; v2 fixes that safety gap without score tuning. These controls are seen and v2 results are NONBLIND. Later unseen hard lexical TEST data must be reported separately. Initial thresholds were
retained; they were not optimized to these five lexical errors.

Replay checks that ALL fixed FA inventory terms equal the supplied context terms.
References and targets enter measurement only after generator execution. Outputs
are `candidates.jsonl` (exact offsets, heuristic scores, reference-absence and
single-candidate counterfactual risk) and `summary.json` (coverage, lossless,
decoys, unchanged metrics and CPU latency). No ASR/audio/model/cloud work is run.

## v000 measurements and limits

DEV: 19/19 lossless; 5/5 lexical misses offered, 4/4 formatting misses offered.
13 alternatives included 3 absent from the reference. On its 10 negative controls,
3 alternatives occurred across 3 clips; 2 alternatives were reference-absent.
Examples of false alternatives: `write/right -> NITE` and
`check -> chip`. These are opportunities for an erroneous substitution if a
consumer becomes eager. Warm CPU replay p50/p95 was 19.6/33.1 ms; first-pass max
360 ms includes lazy G2P startup. These measurements are generator-only.

Seen TEST control regression with frozen v2: 13/13 lossless; 1/3 formatting misses offered. One alternative
was reference-supported. On its 10 negative controls, no clips
had alternatives. Warm p50/p95 was
20.4/40.1 ms; first-pass max 384 ms. **There are zero lexical TEST errors** in
this version; generalization of lexical repair is unmeasured.

Combined: all 32 clips remain byte-for-byte unchanged as text. Across all 20
controls, 3 clips had alternatives and 2 alternatives were reference-absent.
TermAcc/TermFA of `.plain()` equal raw ASR by construction (25/37 target hits,
0 FA in this stress set). This is candidate coverage, not a human accuracy win.
The five lexical DEV cases are only NXT/NITE in one AMI meeting family, including
overlapping clips. Existing presence/WER metrics also miss incorrect repeated
term occurrences when that term appears elsewhere in the reference. Calibration
or a broad claim needs source/speaker-disjoint hard real lexical TEST data.

Training can obtain safe/unsafe examples by running this exact `suggest` function
inside `make_examples`, retaining offsets and full context inventory. Label only
after generation, and preserve independent source/speaker partitions. No score
may be used as calibrated `p` without a separately validated decider.

Validation: 179 offline CPU fusion tests passed, including 33 suggestion tests;
ruff checked the three owned Python files. No new dependencies, GPU work,
downloads, paid calls or shared-file edits. Run tests with a unique D: basetemp.

Frozen source contract: v2 SHA-256 2de13e43c66d6a419c367cfe072ecef9ebeb394866ace93917c1abdfd90b5ffd is calculated from the committed Git blob after normalizing CRLF to LF. Use git show COMMIT:src/contextvoice/fusion/suggestions.py as the authoritative source, rather than hashing checkout bytes. Freeze metadata and committed source are in D:/contextvoice-data/runs/s2-repair/frozen-v2.json; no source changes after this freeze.

