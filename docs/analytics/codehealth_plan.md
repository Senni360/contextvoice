Ordered by payoff per unit of risk. Line counts are from the generated inventory; all moves
should use `git mv` so blame survives, one item per PR, with the affected `tests/<area>/` run
before and after.

**1. Collapse the five `suggest()` implementations (audio-free, highest payoff).**
`fusion/suggestions.py` (377), `fusion/code_suggestions.py` (200), `fusion/lexicon_candidates.py`
(274), `fusion/spoken_forms.py` (144) and `context/spoken_candidates.py` (391) all expose
`suggest(transcript, ctx, *, config) -> FusedTranscript`; each later module imports the previous one
as `v2` and calls its privates (`v2._WORDS`, `v2._inflection_change`, `v2._tokens`). ~1.4k lines for
one contract, and only three of the five are reachable from the CLI (`--fusion
suggestions|code-suggestions|lexicon`).
*Do:* one `fusion/suggest.py` with a rule registry (plain / code-shaped / acronym-pair /
dotted-token / lexicon) selected by `--fusion`, `code-suggestions` as the default. *Risk:* the
modes differ in safety policy (`identifier_dictation` vs `conservative`, function-word exclusion),
so port one mode at a time and keep re-export shims for a sprint; `asr/hybrid.py`, `asr/fast_audio.py`
and `resolve/generative.py` import `code_suggestions.suggest` directly and must move in the same PR.

**2. One OpenRouter transport.** `llm.py` (8 call sites, ledger) is the only module that keeps the
spend ledger, yet `asr/audio_catalog.py` re-fetches the OpenRouter model list (23 refs),
`asr/cloud.py` posts on its own and `cloud_chunks.py`, `fast_audio.py`, `openrouter_transcribe.py`
import its privates (`_wav`, `_require_opt_in`, `_CloudEngine`, `_context`) — 7 of the 35 private
cross-imports. *Do:* `llm.py` owns HTTP + ledger + model catalog; `asr/cloud.py` becomes a thin
engine base with a public `encode_wav()`/`require_opt_in()`; `audio_catalog.fetch_catalog` calls
`llm.model_catalog()`. *Risk:* the audio path deliberately bypasses the chat ledger's token
accounting — keep the audio cap (`--asr-budget-usd`) wired to the same ledger before deleting
anything.

**3. One text-normalisation module.** 11 modules define their own normaliser
(`fusion.matcher._normal`, `fusion.suggestions._normal`, `context.spoken_candidates.normal`,
`context.personal_memory.normalized_heard`, `data.features.normal`, `eval.metrics.normalize_words`,
`data.user_review._normalize`, `asr.fast_audio._norm`, `fusion.lexicon_candidates`…). *Do:* a shared
`contextvoice/text.py` with `casefold_tokens()`, `strip_punctuation()`, `identifier_forms()`; the
scorers (`eval/metrics.py`, `decoder/metrics.py`, `data/controls_score.py`) call it too. *Risk:*
WER and TermAcc numbers were produced with today's normalisation — pin the old behaviour in a test
vector file before switching, or the sprint-1/2 headline numbers stop reproducing.

**4. Move research/eval out of the product package.** 11.3k of 33.5k LOC (34%) is reached only from
`scripts/`: `data/` 7207, `decoder/` 1020 (7 of 12 modules), `training/` 1046, `eval/` 2917,
`context/audio_candidates.py` 374, `context/spoken_candidates.py` 391, `fusion/calibration.py` 238,
`resolve/controls.py` 244, `phonetics/diagnostics.py` + `onnx_engine.py` 176, `acoustic_verify/uncertain.py`
114, `asr/audio_catalog.py` 241. *Do:* `research/` (or `contextvoice.research.*`) with the eval
harness, leaving in the wheel only the modules the CLI reaches. *Risk:* `app/pipeline.py` imports
`contextvoice.eval` inside `as_evaluator()`; keep that adapter and move the rest. Labelling these
"research" is not "delete": the reviewer runs `scripts/eval_*` from the same repo.

**5. Delete what is provably dead.** `context/ranking.py:clear_cache` (never called; `close()` is),
`data/hard_human.py:reclassify` (one-off corpus fix), `fusion/lexicon_candidates.py:indexed_forms`
(property never read), `context/audio_verify_adapter.py` (94 lines, imported by tests only). Replace
the 5 `_symbol(["a:b", "c:b"])` fallbacks with the surviving path, and give `Pipeline.stream_raw`
(pipeline.py:734) a real caller — today it is reachable only through the string in
`product_stream.py:64`, so no static tool, including a rename, can see it.

**6. Fix the fusion/context package boundary.** `fusion.matcher` and `fusion.suggestions` expose 9
privates (`_normal`, `_tokens`, `_timing`, `_prepare`, `_protected`, `_phone_evidence`, `_SYNTAX`);
`context/collector.py` (1126 lines) exports `_clean`, `_Collector`, `_repo`, `_safe_path` to
`project_lexicon.py` and `t3_terms.py`. *Do:* a public `fusion/features.py` and a public collector
API (`collector.clean/collect_repo`), then make the privates private again. *Risk:* low, but touch
`collector.py` and `project_lexicon.py` in one commit — the private names are the interface today.

**Sequencing.** 5 and 6 are quick and independent (do them early, low risk). 1 is the big structural
win but changes product behaviour, so land it behind `--fusion` after the sprint-3 default is frozen
in tests. 2 then 3 keep the money and the metrics honest. 4 last: it is mechanical but touches the
most import lines. **Guardrail:** the CLI dispatch strings in `app/pipeline.py` are the real
interface between flags and modules — any move without updating that table silently turns a feature
off, and no test covers the flag-to-module mapping end to end today (see the `cli flags` column in
[codehealth_modules.md](codehealth_modules.md)).
