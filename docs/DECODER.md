# Experimental decoder (idea 2b)

This worker implements three separate mechanisms. Defaults are conservative and
are experimental, not tuned acoustic-decoder improvements. All modified files are
inside `src/contextvoice/decoder/`, `tests/decoder/`, `scripts/decoder_*.py`, and
this document. Shared contracts are unchanged.

## Design and research

1. **Contextual n-best rescoring after ASR.** `NBestRescorer` asks an LLM for
   plausibility scores in [0,1] over existing full-utterance hypotheses. It chooses
   `asr_score + llm_weight * plausibility` (default weight 0.35), considering only
   alternatives within 0.75 of the best ASR score. Scores must already have the
   same length normalization and be higher-is-better. Whisper scores contain its
   internal language prior; these are not acoustic-only log probabilities. LLM
   plausibility is not a calibrated LM log probability. This is reranking, **not
   shallow fusion**. If the base score is missing, it is conservatively treated
   as the highest observed ASR score. Exact text duplicates are merged.
2. **Phoneme-constrained uncertain-span choice.** `ConstrainedSpanDecoder` starts
   with `RichTranscript` candidates or generates them from adjacent ASR words
   below confidence 0.75. Terms must match the overlapping acoustic phone span
   within normalized distance 0.45. At least two recognized phones and mean phone
   confidence 0.45 are required, with midpoint selection, valid chronological
   nonoverlapping intervals and default union coverage 0.50. Every replaced raw
   word requires local evidence. Complete lexical-stream alignment and exact
   character offsets prevent deleting untimed repeated words or punctuation.
   Incoming accepted term-first rich spans are preserved; heard-first suggestions
   remain suggestions on abstention or malformed replies. The heard ASR string
   is candidate 0 for newly requested choices. The
   LLM receives only admissible candidate IDs and can choose or abstain, not write
   words. Responses are validated against the exact per-span allowlist. Noisy
   phones, missing G2P/IPA, and unavailable components lead to ASR abstention.
3. **Logits-level contextual trie biasing.** `PrefixTrieBias` tokenizes written
   context terms and rewards matching prefixes during beam expansion.
   `TokenBiasFilter` changes real next-token logits. Its potential-shaped bonus is
   `completion_reward + next_prefix_potential - previous_prefix_potential`.
   Partial-match bonuses cancel on text-token abandonment in the accumulated
   **pre-softmax deltas**; softmax normalization means this is not an exact additive sequence
   reward in log-probability space. Maximum term weight is 4, default strength 2,
   and duplicate next-token rewards use maximum rather than sum. Each call
   reconstructs states from a bounded history, so beam reordering cannot corrupt
   mutable prefix state. Suppression masks stay `-inf`, prompt tokens are ignored,
   and special/timestamp tokens are never boosted.

Initial prompts and hotwords condition Whisper through prompt tokens. They do
not implement a user-controlled token-score callback. True external-LM shallow
fusion adds `lambda * log P_LM(next_token | prefix, context)` inside beam search,
often alongside contextual finite-state scores. This implementation supplies
contextual finite-state logits boosting; **it does not include a separate neural
LM or claim calibrated external-LM shallow fusion**.

The current [CTranslate2 Whisper generate API](https://opennmt.net/CTranslate2/python/ctranslate2.models.Whisper.html)
supports `num_hypotheses` and returned scores/log probabilities, but no Python
callback to modify each step's logits. Returned logits are observations after
generation, not a decoding hook. The [faster-whisper implementation](https://github.com/SYSTRAN/faster-whisper/blob/master/faster_whisper/transcribe.py)
normally selects `sequences_ids[0]`; a beam width alone is not an exposed n-best
list. `CTranslate2NBestAdapter` calls the underlying generator with
`num_hypotheses=N`, preserving real beam alternatives and normalized scores.

For part (3), `WhisperLogitsAdapter` uses the PyTorch implementation's actual
[DecodingTask logit_filters hook](https://github.com/openai/whisper/blob/main/whisper/decoding.py).
It inserts the trie before timestamp rules and after suppression, and captures
beam hypotheses via a task-local sequence ranker. No global monkey patch is used.
This is a justified executable alternative backend, not a claim that
faster-whisper itself now supports contextual logits callbacks.

Relevant prior work:

- [Zhao et al., Interspeech 2019](https://www.isca-archive.org/interspeech_2019/zhao19d_interspeech.html):
  contextual shallow fusion; evaluate anti-context to detect overbiasing.
- [Sun et al., Interspeech 2023](https://www.isca-archive.org/interspeech_2023/sun23e_interspeech.html):
  Whisper contextual biasing plus GPT-2; trained pointer-generator methods differ
  from this inference-only prototype.
- [Wang et al., Interspeech 2024](https://www.isca-archive.org/interspeech_2024/wang24w_interspeech.html):
  matching-based rewards with cancellation for nonmatching continuations; this
  prototype uses a small trie replay rather than their vectorized KMP machinery.

## APIs

App-facing wrappers return shared contracts, not result wrappers:

```python
from contextvoice.decoder import decode, rescore

transcript = rescore(transcript, ctx, model="ollama/qwen2.5:3b")  # -> Transcript
rich = decode(transcript, phones, ctx, model="ollama/qwen2.5:3b")  # -> RichTranscript
rich = decode(existing_rich, ctx=ctx)  # preserves fusion's lossless subtype
```

Do not run n-best first and then rely on the original word times: when n-best
changes the text it clears word times, so phonetic span generation will abstain
unless the selected hypothesis has been realigned. The two routes can instead be
evaluated independently against the same base transcript.

```python
from contextvoice.decoder import NBestRescorer, ConstrainedSpanDecoder

# transcript.nbest: [(existing_text, comparable_normalized_asr_score), ...]
reranked = NBestRescorer(model="ollama/qwen2.5:3b").rescore(transcript, ctx)
print(reranked.transcript.text, reranked.status)

# Rich candidate spans can come from fusion. The phone gate is reapplied.
chosen = ConstrainedSpanDecoder(model="ollama/qwen2.5:3b").decode(rich, ctx)
print(chosen.rich.plain(), chosen.rich.annotated(), chosen.status)

# Or build grouped low-confidence spans directly from ASR word times.
chosen = ConstrainedSpanDecoder().transcribe(transcript, phones, ctx)
```

`g2p=` and `distance=` accept synchronous callables. Distance must return a finite
normalized value in [0,1], lower is better. Default G2P is a lazy call to
`contextvoice.phonetics.g2p`; cached `Term.ipa` works even before that component is
available. The dependency-free default distance is IPA **character** edit
distance with stress/spacing/length normalization. It is not a feature-weighted
phoneme distance. `Term.spoken_forms` pronunciations are tried as well as cached
IPA. Poor acoustic evidence never permits contextual weight to bypass the gate.

The now-merged phonetics API is compatible directly:
`ConstrainedSpanDecoder(g2p=phonetics.g2p, distance=phonetics.phone_distance)`.
Integration tests also use the merged `FusedTranscript` subtype and verify its
punctuation-preserving rendering survives decoder choices.

`RescoreResult` exposes transcript, selected ID, per-candidate component scores,
status, and measured stage latency. A changed utterance clears stale ASR word
timestamps. `SpanDecodeResult` exposes a copied rich transcript, validated
decisions, status, and stage latency. Input objects are not mutated. LLM-selected
candidates are reordered first and labelled source `llm`; their inherited scores
remain acoustic/matcher evidence, not calibrated LLM probabilities.

```python
from contextvoice.decoder.ct2_adapter import CTranslate2NBestAdapter
from contextvoice.decoder.whisper_adapter import WhisperLogitsAdapter

# True short-chunk n-best; CPU int8 by default, no hotword prompting by default.
engine = CTranslate2NBestAdapter("tiny.en", device="cpu", num_hypotheses=5)
transcript = engine.transcribe(audio_16k_mono)
engine.close()

# Actual trie logits integration; requires optional openai-whisper + torch.
engine = WhisperLogitsAdapter("tiny.en", device="cpu", strength=2)
transcript = engine.transcribe(audio_16k_mono, ctx)
engine.close()
```

Both acoustic adapters explicitly reject empty, nonfinite, multichannel, and
over-30-second inputs. Call shared `types.as_mono16k` first. Whole-file VAD,
segmentation, multilingual decoding, and streaming remain ASR-owned.

## Validation and experiments

Run in the decoder worktree on Windows PowerShell:

```powershell
$env:PYTHONPATH = 'C:/Users/senni/contextvoice-wt/decoder/src'
$env:PYTHONPYCACHEPREFIX = 'D:/contextvoice-data/cache/decoder-pycache'
$python = 'D:/contextvoice-data/lead-check-venv/Scripts/python.exe'
& $python -m pytest tests/decoder -q -o cache_dir=D:/contextvoice-data/cache/decoder-pytest --basetemp D:/contextvoice-data/runs/decoder/pytest-tmp
& $python scripts/decoder_evaluate.py --fixtures --model mock
& $python scripts/decoder_evaluate.py --fixtures --model openai/gpt-4o-mini --output D:/contextvoice-data/runs/decoder/fixtures-gpt4omini.json
```

Offline tests cover invalid/duplicate/missing/boolean IDs, nonfinite scores,
invented response text, acoustic-score gaps, unchanged certain spans, noisy-phone
abstention, failed G2P, multiword candidate generation, beam reordering, actual
NumPy logit changes, masks/control/prompt handling, true CTranslate2 n-best
parameters, lazy imports, local GPU lock, and the hardened shared paid budget.

Fixture files have **hand-authored ASR hypotheses and phones, no audio**. Mock
results use prewritten scripted choices and verify wiring only. On 2026-10-12,
the first real GPT-4o-mini fixture run used six cases (four target terms):

| Method | TermAcc | TermFA/utt | WER | Median stage ms |
|---|---:|---:|---:|---:|
| Hand-authored baseline | 0/4 | 0 | 7/29 = 0.2414 | Not measured |
| Real LLM n-best | 2/4 | 0 | 4/29 = 0.1379 | 1258 |
| Real LLM constrained spans | 3/4 | 0 | 2/29 = 0.0690 | 985 |

Recorded spend for that run: $0.00040995. Results are **fixture/model behavior**,
not evidence of real-audio accuracy, trained phoneme quality, or sprint latency
targets. Conservative n-best interpolation kept two recoverable terms in their
ASR spelling. The constrained route abstained on the deliberately low-confidence
phone fixture, as designed. An anti-context cloud/Claude case stayed unchanged.
Artifacts: `D:/contextvoice-data/runs/decoder/fixtures-{mock,gpt4omini}.json`.

The first six **real synthetic-audio dev** records in the pilot manifest were
then decoded with CPU int8 `tiny.en`, five true CTranslate2 beam hypotheses,
and GPT-4o-mini. After the fallback-formatting correction, measured results were:

| Method | TermAcc | TermFA/utt | WER | Median stage ms |
|---|---:|---:|---:|---:|
| Real tiny.en CPU ASR | 5/16 = 0.3125 | 0 | 26/83 = 0.3133 | 548 |
| Real LLM n-best | 5/16 = 0.3125 | 0 | 26/83 = 0.3133 | 1518 |
| Span route, **no real phone evidence** | Same as ASR | 0 | Same as ASR | 0.026 |

N-best made no output changes in these six utterances: **no real-audio gain was
demonstrated**. The span route abstained; its unchanged score is not a phonetic
decoder accuracy result. These are small dev diagnostics using CPU tiny Whisper,
not held-out test performance or large-v3-turbo results. The initial run exposed
that rebuilding text from word tokens could alter punctuation on abstention;
the fixed rerun preserves the exact base text when phone evidence is missing.
The pre-fix artifact is retained as an audit trail, not the final result.
Final artifact: `D:/contextvoice-data/runs/decoder/synth-pilot-tiny-cpu-fixed.json`.
Rerun recorded spend: $0.00077910; initial pilot: $0.00077910. Together with
fixtures, decoder recorded spend after these experiments is **$0.00196815**.
Logits adapter real-audio accuracy and real recognized-phone span decoding are
**not measured** in this delivery; the lead owns subsequent GPU scheduling.

Current scoped verification: **52 offline tests pass**, and scoped Ruff checks
pass in the lead's CPU fallback environment. The CTranslate2 adapter additionally
executed real model download/inference, beam extraction, and word alignment on
the pilot. PyTorch Whisper adapter hooks are tested with offline fake tasks and
real NumPy logits; real PyTorch/GPU execution awaits the shared environment.

For available real data, use the following; this never constructs context from
reference text or target terms:

```powershell
& $python scripts/decoder_evaluate.py --manifest D:/contextvoice-data/datasets/synth-coding-pilot/manifest.jsonl --backend faster-whisper-nbest --asr-model tiny.en --device cpu --model openai/gpt-4o-mini --split dev --limit 6 --output D:/contextvoice-data/runs/decoder/synth-pilot-tiny-cpu.json
```

`--backend whisper-logits` compares unbiased and trie-boosted PyTorch Whisper
using the same model. `--hypotheses FILE` instead accepts recorded ASR/phones and
optional rich candidates for parallel workers' outputs. Its JSONL rows are:

```json
{"id":"utterance-id","transcript":{"text":"heard","words":[{"text":"heard","start":0,"end":1,"prob":0.5}],"nbest":[["heard",-0.2],["alternative",-0.3]]},"phones":[{"symbol":"h","start":0,"end":0.2,"prob":0.9}],"rich":[{"heard":"heard","start":0,"end":1,"candidates":[{"text":"heard","score":0.5},{"text":"Term","score":0.8,"term":{"text":"Term","ipa":"tɜrm"}}]}]}
```

Without an actual phone sidecar, live acoustic runs evaluate n-best and abstain on
phonetic changes. The runner scores micro TermAcc, context-term false alarms per
utterance, and lowercase punctuation-stripped micro WER. Timing is per stage,
includes network and lock waiting, and is not end-to-end real-time factor. It
selects the first N manifest rows after split filtering and records failures.

## Operational limits and integration

- All LLM model calls use **only** `contextvoice.llm.chat`, default `tag="decoder"`,
  `budget_usd=4` (or a smaller caller cap). Shared price-based reservations and
  serialization include this worker's prior rounds. Round two explicitly uses
  `tag="decoder-real"` and a separate $4 cap. Wrappers accept `tag=` and
  `budget_usd=`. Local Ollama is free and
  every local model call holds `util.gpu_lock`; this includes waiting in stage
  latency. Acoustic GPU loading, decoding, and cleanup also hold that lock.
- The shared client uses main's `.env`; code neither prints nor commits secrets.
  Errors report class names only. Runtime/model/tokenizer caches and result files
  go to `D:/contextvoice-data`. Package/model imports are lazy.
- `chat_fn=` supports offline tests and bounded experimental request replay. A
  live injected callback must still call the shared client with its fixed tag/cap;
  the round-two runner enforces that and reports cache hits explicitly.
  Strict JSON rejects prose, markdown, duplicate
  keys, unknown fields, missing entries and out-of-range IDs. Entire malformed
  choice batches preserve incoming rich candidate order. Accepted term-first
  fusion spans remain accepted; heard-first suggestions remain suggestions.
- N-best cannot recover a term missing from every hypothesis. Phonetic choice
  cannot recover a term absent from candidate/context lists or credible acoustic
  evidence. Exact candidate membership prevents invented strings, **not** wrong
  choices among plausible allowed candidates. Context can still overbias them.
- Prefix boosting may overbias common subword fragments and allows term starts
  at token suffixes, without an extra lexical-boundary model. No phoneme gate is
  applied to trie logits. Tune strength on dev and measure held-out anti-context
  false alarms before enabling by default.
  The filter leaves control/end/timestamp logits unchanged; ending a partial
  match with a control token does not receive explicit score revocation. It is
  a bounded logits heuristic, not an exact WFST sequence-score implementation.
- The PyTorch adapter depends on Whisper internal hooks; constructing each task
  checks expected attributes, but future releases can change behavior. CPU models
  are practical executable references, not latency claims for large-v3-turbo.
- Local model servers may retain VRAM after a call. Shared lock prevents active
  overlap; managing Ollama keep-alive/residency remains a shared-runtime concern.
- Existing shared dependencies suffice for the core and CTranslate2 adapter.
  Fallback environment installed `faster-whisper==1.2.1` and transitive packages;
  it is already in `pyproject.toml`. **Optional new dependency for logits adapter:
  `openai-whisper`**. Do not install torch into the CPU fallback or manipulate the
  shared sync. Round two installed the optional dependency only after the shared
  environment completed: `openai-whisper==20250625`, `more-itertools==11.1.0`,
  `tiktoken==0.14.0`. No shared-file changes requested.

Follow-up: evaluate recorded real acoustic phone spans from phonetics/fusion,
compare real beam n-best vs prompted Whisper vs trie logits, and tune score/phone
thresholds on dev before scoring held-out test sets. First-round fixtures are
deliberately too small and too curated to establish an accuracy win.

## Round two: actual recognized phones and same-backend trie

Full evidence, every variant/dataset metric, source ablations, provenance hashes
and limitations are in [DECODER_REAL_ROUND2.md](results/DECODER_REAL_ROUND2.md).
The frozen research phone method recovers 3/10 pilot test terms, versus 2/10
phone-only, 4/10 no-phone context LLM and 0/10 baseline/n-best. It does not beat
the no-phone method; false terms remain. Production's conservative 50% coverage
default abstains on all 30 sparse-CTC pilot records. Research coverage (15%) was
tuned only on dev and does not replace that default. Trie strength 2 recovers
0/10 test terms, the same as zero strength, and increases false terms 1→2.

Use the completed shared Python, always importing this worktree:

```powershell
Set-Location C:/Users/senni/contextvoice-wt/decoder-real
$env:PYTHONPATH = "$PWD/src"
$env:PYTHONPYCACHEPREFIX = 'D:/contextvoice-data/cache/decoder-real-pycache'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:UV_CACHE_DIR = 'D:/contextvoice-data/venv-cache'
$env:UV_LINK_MODE = 'copy'
$python = 'D:/contextvoice-data/venv/Scripts/python.exe'
$run = 'D:/contextvoice-data/runs/decoder-real'
$pilot = 'D:/contextvoice-data/datasets/synth-coding-pilot/manifest.jsonl'
$phones = 'D:/contextvoice-data/runs/phonetics-real/cpu-onnx'

# True CT2 beam alternatives, two threads, resumable; no reference in decoding.
& $python scripts/decoder_cache_nbest.py --manifest $pilot --output "$run/pilot-nbest.jsonl"

# Dev-only policy freeze, then untouched test scoring. All live model calls use
# shared llm.chat, tag decoder-real, budget_usd=4; exact cache replay is explicit.
& $python scripts/decoder_round2.py --manifest $pilot --hypotheses "$run/pilot-nbest.jsonl" --phones $phones --stage tune --split dev --frozen "$run/phone-frozen-canonical.json" --output "$run/pilot-phone-dev-canonical.json"
& $python scripts/decoder_round2.py --manifest $pilot --hypotheses "$run/pilot-nbest.jsonl" --phones $phones --stage score --split test --frozen "$run/phone-frozen-canonical.json" --output "$run/pilot-phone-test-final.json"

# Controlled same-checkpoint PyTorch CPU comparison. GPU needs a separately
# authorized lead lane; do not use --lead-scheduled without that authorization.
& $python scripts/decoder_trie_protocol.py --download-only
& $python scripts/decoder_trie_protocol.py --manifest $pilot --stage tune --split dev --device cpu --frozen "$run/trie-frozen.json" --output "$run/trie-dev.json"
& $python scripts/decoder_trie_protocol.py --manifest $pilot --stage score --split test --device cpu --frozen "$run/trie-frozen.json" --output "$run/trie-test.json"

# Actual app contracts on real WAVs, with independent recorded acoustic stages.
& $python scripts/decoder_app_replay.py --manifest $pilot --hypotheses "$run/pilot-nbest.jsonl" --phones $phones --output "$run/app-pilot-test.json"
& $python scripts/decoder_context_replay.py --dataset D:/contextvoice-data/datasets/coding-controls --hypotheses "$run/controls-nbest.jsonl" --output "$run/controls-four-contexts-test.json"
& $python -m pytest tests/decoder tests/app -q -o cache_dir=D:/contextvoice-data/cache/decoder-real-pytest --basetemp "$run/pytest-reproduce"
```

The report generator reads final source artifacts, including both pilot final
reports, control test final report, the 12-row phone-control subset and app
replays. `--stage score --split dev` recreates `pilot-phone-dev-final.json` with
the frozen policy, without retuning. `--phones` requires every selected row to
have a matching independent sidecar; incomplete acoustic coverage is reported
as failure rather than silently counted as successful phonetic accuracy.
No-phone control runs omit `--phones`; their missing-phone abstention is labelled.
Source-selected phone-control subset manifest and selection policy are stored
at `D:/contextvoice-data/runs/decoder-real/controls-phone-subset/`.

Final reports expose per-stage current wall time, cache-event counts and separate
original model-call p50 values. Cached API responses are not fresh API latency;
recorded ASR/phone timing is historical, and app replay is not fresh end-to-end
inference. No held-out result is chosen from a test-only parameter sweep.

## Controls follow-up

See [DECODER_CONTROLS.md](results/DECODER_CONTROLS.md) for the conservative
positive-and-negative real-phone comparison, frozen policy, cache contracts and
limitations. This opt-in experiment follows the merged fusion guard and preserves
all round-two pilot observations. It never performs acoustic/GPU inference.

```powershell
Set-Location C:/Users/senni/contextvoice-wt/decoder-controls
$env:PYTHONPATH = "$PWD/src"
$env:PYTHONPYCACHEPREFIX = 'D:/contextvoice-data/cache/decoder-controls-pycache'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$python = 'D:/contextvoice-data/venv/Scripts/python.exe'
$run = 'D:/contextvoice-data/runs/decoder-controls'
$base = 'D:/contextvoice-data/runs/baselines-real'
$dev = "$base/controls-dev-clean/coding-controls-project/manifest.jsonl"

# Cache-only import; refuses partial coverage and overwrites.
& $python scripts/decoder_controls_cache.py --manifest $dev --records "$base/controls-dev-gpu56/coding-controls-project--fusion.jsonl" --split dev --output "$run/controls-dev-pairs.jsonl"

# Freeze once from complete DEV, before requesting/reading new TEST predictions.
# Existing evidence is immutable: use new output names for reproduction.
& $python scripts/decoder_controls_protocol.py --stage tune --split dev --manifest $dev --pairs "$run/controls-dev-pairs.jsonl" --frozen "$run/controls-frozen.json" --output "$run/controls-dev-deterministic.json" --app

# Exact frozen replay; --live permits paid cache misses through shared llm.chat
# only, tag decoder-controls and budget_usd=2. Without --live it is offline.
& $python scripts/decoder_controls_protocol.py --stage score --split dev --manifest $dev --pairs "$run/controls-dev-pairs.jsonl" --frozen "$run/controls-frozen.json" --output "$run/controls-dev-llm-app.json" --llm --live --app

# Complete acoustic coverage audit; no reference-based selection or inference.
& $python scripts/decoder_controls_inventory.py --manifest D:/contextvoice-data/datasets/synth-coding/manifest.jsonl --frozen "$run/controls-frozen.json" --output "$run/full-coding-cache-inventory.json"

# When the lead supplies complete TEST rows, import them with --split test and
# score with --stage score --split test against the same immutable frozen file.
& $python -m pytest tests/decoder tests/app -q -o cache_dir=D:/contextvoice-data/cache/decoder-controls-pytest --basetemp "$run/pytest-final"
& $python -m ruff check src/contextvoice/decoder scripts/decoder*.py tests/decoder
```

`controls_cache.read_stage` verifies StageCache schema/key/payload integrity,
null inference context, pinned recognizer identity and native `prob`/timestamps.
The pipeline never consumes the source worker's already-fused hypothesis.
`controls.matched_fusion` and `matched_choice` apply the same conservative
orthographic allowlist to both routes. The acoustic route additionally requires
recognized-phone gates. Reports distinguish current replay times from historical
ASR/phone timings, expose source hashes and positive/negative denominators, and
record all failed LLM selections rather than silently calling them successful.

### Matched candidates: full-coding DEV110 and held-out TEST

`decoder_matched_cohort.py` snapshots the lead's 64 full-coding DEV rows plus
all 46 original control DEV negatives. Its independent context catalog includes
whole-corpus contexts before TEST prediction access. `matched.common_candidates`
generates one shared shortlist using ASR text, native times and context only;
it never uses recognized or ASR-derived phones. Both routes enforce the same
orthographic/semantic/negation/punctuation restrictions and candidate limits.
The phone route adds genuine per-word local evidence and distance gates.

DEV calibration uses six coverage/distance combinations, fixed conservative
maximum ASR confidence 0.65, and the same $2 tag/cap. Both LLM routes must avoid
increasing false terms or WER on the 46 negative clips versus ASR and guarded
aliases. Among valid trials, selection maximizes phone-LLM recovered terms minus
twice false terms, then fewer word errors; stricter settings win ties. The
completed freeze selects research coverage **0.05**, distance **0.20**; production
coverage remains **0.50**. This is a small DEV diagnostic, not a recommended default.

The initial permissive confidence-1 trial was interrupted after measured shared
client p50 ~30 seconds/max ~161 seconds made its 86 request rows impractical for
the sprint stop. All completed caches and the complete first trial are retained.
The bounded six-trial grid completed before full-171 prediction access. No TEST
result chose thresholds or model settings. Original round-two evidence is untouched.

```powershell
# All paths, source envelopes and context catalog are independently validated.
& $python scripts/decoder_matched_cohort.py --coding-manifest "$base/coding-dev64/synth-coding/manifest.jsonl" --coding-pairs "$run/coding-dev64-pairs.jsonl" --controls-manifest $dev --controls-pairs "$run/controls-dev-pairs.jsonl" --context-catalog D:/contextvoice-data/datasets/synth-coding/contexts --output-dir "$run/matched-dev110"
& $python scripts/decoder_matched_protocol.py --stage tune --split dev --manifest "$run/matched-dev110/manifest.jsonl" --pairs "$run/matched-dev110/pairs.jsonl" --frozen "$run/matched-frozen-dev110.json" --output "$run/matched-dev110-bounded-llm.json" --live --app

& $python scripts/decoder_controls_cache.py --manifest "$base/holdout-wave2/synth-coding/manifest.jsonl" --records "$base/coding-heldout171-gpu-acoustics/synth-coding--acoustics.jsonl" --split test --output "$run/coding-heldout171-pairs.jsonl"
& $python scripts/decoder_matched_protocol.py --stage score --split test --manifest "$base/holdout-wave2/synth-coding/manifest.jsonl" --pairs "$run/coding-heldout171-pairs.jsonl" --frozen "$run/matched-frozen-dev110.json" --output "$run/matched-heldout171-llm-app.json" --live --app
& $python scripts/decoder_matched_protocol.py --stage score --split test --manifest "$base/controls-test-clean/coding-controls-project/manifest.jsonl" --pairs "$run/controls-test-pairs.jsonl" --frozen "$run/matched-frozen-dev110.json" --output "$run/matched-controls69-llm-app.json" --live --app
```

The sprint deadline defaults to **2026-10-12T19:20:00Z (21:20 CEST)**. Later
reproduction needs an explicit `--deadline-utc` and new artifact names; existing
frozen files/reports are immutable. Drop `--live` for exact offline replay.
App routes reuse validated recorded acoustic stages and exact cached LLM replies;
their wall times are replay, not fresh end-to-end inference. Current code/source
checks reject policy drift; historical early reports belong to their recorded
commits and remain evidence rather than silently adapting to new source.

The commands above record the original experiment. The final research guard
also rejects declared ambiguous identifier aliases when their stored spoken
forms are missing or alternate. `decoder_matched_bind.py` verified unchanged
common inventories on all 350 rows without labels entering generation or any
model calls. Its source binding retains every original DEV scalar and trial;
the original freeze and measured reports remain immutable. Current-source
offline replay uses the final rebased binding and new output names. That binding
also records the independently owned, unused `fusion/calibration.py` added on
main; all 350 inventories and all 240 held-out outputs remain identical:

```powershell
& $python scripts/decoder_matched_protocol.py --stage score --split test --manifest "$base/holdout-wave2/synth-coding/manifest.jsonl" --pairs "$run/coding-heldout171-pairs.jsonl" --frozen "$run/matched-frozen-dev110-rebased-source.json" --output "$run/matched-heldout171-offline-reproduction-new.json" --app
& $python scripts/decoder_matched_protocol.py --stage score --split test --manifest "$base/controls-test-clean/coding-controls-project/manifest.jsonl" --pairs "$run/controls-test-pairs.jsonl" --frozen "$run/matched-frozen-dev110-rebased-source.json" --output "$run/matched-controls69-offline-reproduction-new.json" --app
```

`decoder_matched_audit.py --report <report> --output <new-D-path>` audits metrics,
paired StageCache provenance, candidate allowlists, exact reply receipts, and
direct/app equality without model execution. The source binding was created
after scoring for the unit-driven guard fix; it is not a new pre-TEST freeze or
an additional policy selection.
