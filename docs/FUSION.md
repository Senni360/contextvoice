# Conservative transcript fusion

`contextvoice.fusion` implements local context fusion without an LLM, model
download, GPU, or new dependency. It imports the orchestrator's shared contracts.

```python
from contextvoice.fusion import FusionConfig, fuse, fuse_no_phones
from contextvoice.types import ContextBundle, Term, Transcript

ctx = ContextBundle([Term("useState", ["use state"], kind="identifier")])
rich = fuse(Transcript('Please, "use state"!'), None, ctx)
assert rich.plain() == 'Please, "useState"!'

# Real pipeline: pass Transcript with WordHyp timestamps and an audio PhoneSeq.
rich = fuse(transcript, phones, ctx, config=FusionConfig())
print(rich.plain())
print(rich.annotated())

# Explicit lexical/context ablation: no phonetic matching or G2P calls.
baseline = fuse_no_phones(transcript, ctx)
asr_only = fuse_no_phones(transcript, ctx, config=FusionConfig(exact_mappings=False))
```

## API and phonetics integration

```python
fuse(transcript, phones, ctx, *, config=None, g2p=None, distance=None)
fuse_no_phones(transcript, ctx, *, config=None)
```

Both return `FusedTranscript`, a `RichTranscript` subclass. `ctx` and `phones`
may be `None`. Inputs are not mutated. `base` and `phones` retain the supplied
objects; candidates link to their original `Term`.

`g2p(text) -> str` returns IPA. `distance(observed_ipa, term_ipa) -> float`
must return a finite normalized distance in `[0, 1]` (zero is an exact match).
Inject both for deterministic offline tests or alternate engines. Defaults lazily
discover the phonetics worker's public `contextvoice.phonetics.g2p` and
`phone_distance` exports. Native/model imports never happen for exact mappings
or the no-phone ablation. No recognizer is instantiated by fusion.

If the phonetics package or local G2P backend is unavailable, exact mappings
remain functional. Cached `Term.ipa` can produce acoustic alternatives using a
strict normalized IPA character-edit fallback, but **automatic acoustic
corrections require G2P of the ASR phrase** to establish improvement. Missing G2P
therefore fails closed. Injected backend errors and invalid distances raise;
default missing-backend errors disable G2P. The fallback ignores spacing and
stress but is not an articulatory model.

`Term.ipa` describes only the first explicit spoken form, or the written text
when there are no spoken forms. Other variants get their own G2P. Duplicate
written terms combine forms and use the highest-weight representative. Explicit
spoken forms are preferred; without them the written form is used. Fusion does
not invent camel-case pronunciations or transliterations itself.

## Replacement policy

1. Protect already-correct, case-sensitive written context terms, including any
   shorter term inside one. Ignore empty, nonfinite, nonpositive or low-weight
   candidate terms.
2. Enumerate contiguous lexical spans of at most six tokens. Multiword spans
   may contain spaces/tabs, but cannot swallow punctuation or newlines. Skip
   prefixes/suffixes of dotted, snake-case and path-like identifiers to avoid
   duplicated extensions or corrupted paths.
3. A unique exact normalized spoken-form mapping may restore written spelling
   at any ASR confidence, even without words or phones. Normalization folds case
   and apostrophe style; it does not concatenate words. Multiple written terms
   sharing that form retain ASR and expose alternatives, regardless of weight.
4. All other replacements require low mean ASR confidence, reliable word/text
   alignment, timed phones in the span, sufficient phone confidence and
   coverage **for every ASR word**, plausible lexical wording, and close term
   IPA. Phones are selected by midpoint within the ASR time interval; coverage
   uses the union of clipped intervals. Timings must use the same audio origin.
5. Score accepted acoustic candidates as
   `0.76 * (1 - distance) + 0.16 * (1 - asr_confidence) + 0.08 * weight/(1+weight)`.
   Automatic replacement additionally needs the replacement threshold, a
   margin over rival terms, and acoustic improvement over G2P of the heard text.
   True homophones without a deterministic mapping remain ambiguous.
6. Explicit mappings take precedence over acoustic guesses; longer exact
   phrases take precedence over their subphrases, including ambiguous exact
   phrases. Remaining overlapping proposals are selected deterministically;
   each character is replaced at most once.

ASR confidence `1.0` (including engines with no confidence) disables acoustic
correction. Invalid ASR probabilities also fail closed; invalid phone confidence
does not count as evidence. If the transcript's lexical token stream differs
from `WordHyp` labels, fusion does not guess timestamp alignment. Exact mappings
still work. A single multi-token `WordHyp` may only lend its audio to its whole
phrase, not to a partial phrase.

Candidate scores are heuristic support values, not calibrated probabilities.
The first candidate encodes the acceptance policy. When ambiguity retains ASR,
its score is raised to at least the strongest alternative's score. Alternative
terms are tagged `phonetic`; deterministic mappings are tagged `context`.

## Configurable defaults

`FusionConfig` is frozen and validates its values. All policy knobs are exposed:

| Field | Default | Meaning |
| --- | ---: | --- |
| `max_span_words` | 6 | Longest lexical span |
| `max_word_count_delta` | 1 | Maximum token-count difference from a spoken form |
| `max_terms` | 256 | Maximum lexically plausible terms scored acoustically per span |
| `min_term_weight` | 0.25 | Minimum context relevance |
| `max_asr_confidence` | 0.65 | Maximum mean confidence for acoustic candidates |
| `min_phone_confidence` | 0.55 | Minimum duration-weighted phone confidence |
| `min_phone_coverage` | 0.50 | Minimum phone interval coverage of each ASR word and span |
| `min_phones` | 2 | Minimum phone events in the full span |
| `max_phone_distance` | 0.20 | Maximum normalized term distance |
| `min_lexical_similarity` | 0.45 | Minimum normalized wording similarity |
| `min_word_count_similarity` | 0.75 | Stricter wording similarity when token counts differ |
| `min_acoustic_gain` | 0.04 | Minimum distance improvement over the heard phrase |
| `min_candidate_score` | 0.72 | Minimum score to offer an acoustic alternative |
| `min_replace_score` | 0.82 | Minimum score to replace ASR |
| `ambiguity_margin` | 0.06 | Minimum score lead over a competing written term |
| `max_alternatives` | 3 | Maximum context alternatives per selected span, plus ASR |
| `exact_mappings` | `True` | Enable the deterministic mapping exception |

Context relevance saturates, so even a very high weight cannot bypass evidence
gates or resolve a phonetic tie by itself. Acoustic candidate truncation disables
automatic correction for that span; exact ambiguities are checked across all
eligible context terms. Tune thresholds on held-out data using both TermAcc and
TermFA. These defaults have only synthetic regression coverage, not calibration
on real speech.

## Lossless output contract

The shared `RichTranscript.plain()` inserts spaces between spans. Fusion instead
uses a subclass whose `.plain()` and `.annotated()` concatenate contiguous text
chunks. Spans partition `base.text` exactly, including whitespace and punctuation:
`"".join(s.heard for s in rich.spans) == rich.base.text`. Only selected replacement
cores change. Leading/trailing spaces, repeated spaces, quotes, and line breaks
outside those cores remain intact. Untouched spans may contain several words;
their times/confidence summarize aligned ASR words. Punctuation-only chunks and
unaligned chunks have zero timestamps.

Use the returned object's rendering methods. Reconstructing a plain shared
`RichTranscript` from these spans would reintroduce separator spaces. Ambiguous
cores use the existing `[[heard "..." | candidate score | ...]]` format. Scores
below `min_alt_score` can be hidden by `.annotated(min_alt_score=...)`.

## Run offline validation

```powershell
$env:PYTHONPATH = 'C:\Users\senni\contextvoice-wt\fusion\src'
$python = 'D:\contextvoice-data\lead-check-venv\Scripts\python.exe'
& $python -m pytest tests/fusion -q
& $python scripts/fusion_smoke.py
& $python scripts/fusion_smoke.py --context-size 256 --repeat 20
```

Use the shared `D:\contextvoice-data\venv\Scripts\python.exe` when its installation
finishes. The temporary lead-check environment is authorized for CPU tests.

The smoke report compares untouched ASR, exact-mapping no-phone ablation, and
phonetic fusion on ten fixed synthetic cases with six target-term occurrences.
It injects fake G2P/phones and the strict fallback distance; latency excludes
recognition/G2P model loading. It is a regression sanity check, not a real-audio
quality result. Unit cases also cover correct identifiers, homophones, unrelated
context, missing phones/G2P, malformed timings, overlapping replacements,
ambiguous spans, punctuation, capped searches, and configurable thresholds.

Verified 2026-10-12 in the lead-check CPU environment after rebasing onto main
with the phonetics worker merged: **84 tests passed** (including three real
bundled-eSpeak G2P/distance integration cases with fake timed phones); Ruff check
and formatting check passed. The smoke report with `--context-size 256 --repeat
20` recovered 1/6 target occurrences for ASR, 4/6 for no-phone mapping, and 6/6
for phonetic fusion, with zero false context insertions in all three methods.
Exact transcript matches were 5/10, 8/10 and 10/10 respectively. Median local
latency was about 2.1 ms for the no-phone method and 2.8 ms for phonetic fusion.
These small synthetic results do not establish real-speech accuracy or latency.

No shared-file changes or new dependencies are required. Next validation should
use actual recognizer timings/confidences and held-out positive/negative coding
utterances. Forced alignment, punctuation-sensitive spoken forms, long spans,
and globally optimal overlap selection are not implemented in this alpha.
