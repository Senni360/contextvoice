# Phonetics

Owned by the phonetics worker. Public imports:

```python
from contextvoice.phonetics import (
    PhonemeEngine, Wav2Vec2PhonemeEngine,
    g2p, phone_distance, search, PhoneLexicon, PhoneMatch,
)
from contextvoice.types import Phone, PhoneSeq, Term
```

## Stable API

`g2p(text: str, language="en-us") -> str` returns space-separated, unstressed IPA.
It splits camelCase/snake_case before phonemizing. Use explicit `Term.spoken_forms`
for abbreviations, unusual identifiers, or intentional pronunciations. Empty input
returns an empty string. Results and language backends are cached. Native calls
are serialized for thread safety.

The [espeakng-loader wheel](https://github.com/thewh1teagle/espeakng-loader)
provides the DLL and voice data. No globally installed eSpeak executable is
required. The adapter sets `EspeakWrapper.set_library` and `ESPEAK_DATA_PATH`;
on newer phonemizer versions it also sets `EspeakWrapper.set_data_path`. This
supports the scaffold's upstream phonemizer without replacing it with a fork.

`phone_distance(a, b, *, normalized=True) -> float` accepts IPA strings,
`PhoneSeq`, or iterables of IPA strings / `Phone` objects. It uses weighted
Levenshtein distance: gaps cost 1, substitutions compare consonant place/manner/
voicing or vowel height/backness/rounding. A voicing-only change costs 0.2.
Normalization divides by the longer phone sequence; results range from 0 to 1.
`normalized=False` returns raw edit cost. Stress and tie bars are ignored;
length and diacritics have a small cost. Unsupported phones receive ordinary
unit substitution cost. The feature table is English-oriented, not a complete
multilingual articulatory inventory. Compact IPA segmentation is heuristic;
prefer phone-separated input.

`PhoneLexicon(terms, *, language="en-us")` prepares a reusable pronunciation
trie. `terms` may be an iterable of shared `Term` objects or `ContextBundle`.
It uses `Term.ipa` when provided for the primary form and also indexes remaining
spoken forms. It does not mutate the Terms. Fully prephonemized Terms with no
additional spoken forms need no native dependencies.

`search(phones, terms, *, top_k=5, max_distance=0.45, substring=False)` returns
`list[PhoneMatch]`, best first, at most one match per written term. `terms` may
be `PhoneLexicon`, `ContextBundle`, or iterable of Terms. `lexicon.search` is
equivalent. Reuse a lexicon across queries to avoid G2P/build work.

The default compares a provided span against whole term pronunciations using
the same normalization as `phone_distance`. `substring=True` searches each
term's best weighted alignment inside a longer utterance; its raw edit cost is
divided by term length. It reports the best occurrence per term, rather than all
repeated occurrences. Prefix rows and substitution costs are shared in the trie;
distance thresholds allow safe pruning. There is no per-query model/G2P call.

`PhoneMatch` has `term`, `text` (property), `distance`, `score=1-distance`, `ipa`,
`phone_start` (inclusive), `phone_end` (exclusive), `start` and `end`. Indices refer
to the supplied PhoneSeq's original phones, even when a model's composite token
is normalized into multiple units. Seconds are available with timed inputs;
otherwise `start`/`end` are None. Similarity scores are not calibrated confidence.
`Term.weight` breaks acoustic-distance ties only.

```python
terms = [Term("useState", ipa="j uː z s t eɪ t"),
         Term("useEffect", ipa="j uː z ɪ f ɛ k t")]
lexicon = PhoneLexicon(terms)
hit = search("j uː s s t eɪ t", lexicon)[0]
assert hit.text == "useState"
```

## Acoustic recognizer

`PhonemeEngine(model_id=..., device="auto", cache_dir=None,
local_files_only=False, chunk_seconds=20, gpu_timeout=120)` exposes
`recognize(audio) -> PhoneSeq` and `close()`. `Wav2Vec2PhonemeEngine` is an alias.
Input must be a mono float32 NumPy array at 16 kHz (`types.as_mono16k` handles
conversion). Model/torch/transformers imports are lazy. The default model is
[facebook/wav2vec2-xlsr-53-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft),
Apache-2.0, emitting eSpeak IPA via CTC. The tokenizer's text phonemization is
disabled because acoustic decoding does not require a native G2P backend.

Weights download into `D:\contextvoice-data\models\phonetics` by default;
shared config sets the HF cache on D:. Pass a local checkpoint directory and
`local_files_only=True` for offline operation. CPU model weights stay cached.
Every CUDA transfer/inference holds `contextvoice.util.gpu_lock`; weights return
to CPU and CUDA cache is released before the lock exits, including on failure.
The lock timeout is configurable. Avoid wrapping `recognize` in another GPU lock.

Phone times cover greedy nonblank CTC frame runs, using the model convolution
stride (20 ms for the default checkpoint). They are approximate acoustic
evidence, not forced-aligned boundaries. Confidence is mean token posterior
over that run. Repeated IDs collapse; a blank separates repeated phones. Default
20-second chunks cap GPU activation memory, but recognition near chunk edges
can lose context. Very short inputs (<400 samples) produce no phones. Latency
includes loading on the first call and lock wait / GPU transfers on each call.

## Run and validate on Windows

```powershell
Set-Location C:\Users\senni\contextvoice-wt\phonetics
$env:PYTHONPATH = "$PWD\src"
$python = 'D:\contextvoice-data\venv\Scripts\python.exe'
& $python -m pytest tests/phonetics -q
& $python scripts/phonetics_benchmark.py --terms 1000 --queries 30
& $python scripts/phonetics_smoke.py --synthesize --device cuda
# Or: --audio D:\contextvoice-data\datasets\example.wav
# Add --local-files-only after downloading the model once.
```

The smoke helper uses Windows' built-in SAPI on CPU for a short phrase if
`--synthesize` is supplied. Audio/results live in `D:\contextvoice-data\runs\phonetics`.
Neither script makes LLM/OpenRouter calls. Tests are synthetic/offline and run
without GPU; the real bundled G2P test skips if native packages are absent.
Dependencies are all already declared in the scaffold: numpy, torch,
transformers, phonemizer, espeakng-loader, filelock, python-dotenv; smoke audio
loading/resampling also uses soundfile/librosa. No shared-file changes required.

## Measurements

Validated on Windows using the lead's fallback Python 3.12 environment:

- `pytest tests/phonetics -q`: **25 passed**, 3.15 s. Includes native G2P and
  threaded calls (phonemizer 3.4.0, espeakng-loader 0.2.4, NumPy 2.2.6), CTC
  timing/blank tests, CPU-only mocked CUDA lock/cleanup checks, and exhaustive
  distance comparisons validating trie pruning over randomized phone terms.
- Synthetic benchmark, seed 42, 1,000 ten-phone terms, 30 queries with at most
  one voicing substitution: **30/30 top-1 correct**, **34.48 ms median search**,
  49.99 ms maximum, 29.74 ms lexicon build. This measures phone matching only;
  acoustic accuracy and end-to-end latency are not measured.
- Native `g2p("useState")`: `j uː s s t eɪ t`; real G2P query "use state"
  ranked `useState` first with similarity 1.0 over `useEffect` (0.575).
- Ruff check/format pass; final test rerun: **25 passed**, 1.15 s.
- Windows SAPI smoke fixture generated successfully: mono PCM16, 22,050 Hz,
  2.809 s at `D:\contextvoice-data\runs\phonetics\smoke-sapi.wav`. The smoke
  helper converts it to the shared 16 kHz float32 contract before recognition.

Real wav2vec2/GPU inference was not run in this first handoff: the shared
`uv sync` is still downloading the 2.6 GiB CUDA torch wheel. The fallback env
intentionally has no torch. `phonetics_smoke.py` is ready for the GPU follow-up
once the initial sync finishes. No extra packages were installed by this worker;
no LLM calls or spend. Benchmark JSON is on D: under `runs/phonetics`.
