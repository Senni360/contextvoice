# Useful historical branch closure

Audit date: 2026-10-12, offline, spend $0. Reviewed TEAM and ARCHITECTURE.
Worker: `w/branch-closure`; only this document, `scripts/branch_closure.py`,
and `tests/branch_closure/` are owned. All other branches/worktrees were read-only.

**No critical historical implementation, document or regression is missing from
the seven assigned superseded branches at pinned main
`22ba9a4c9030fdcaae376f85e793f1645e77c005`.** Their 32 changed files are present.
The original failed ASR worktree's six modified/untracked source files are also
recovered with the contracts described below. No content cherry-pick is needed.
The remaining gap is ancestry: none of the seven original heads is an ancestor
of the audited main. Preserve current fixes when recording that ancestry.

This is content/contract recovery evidence, not a new model, accuracy, latency,
release-readiness or full-suite measurement. Pending QA/report work belongs to
the lead. Baseline `fdc6763`, decoder-controls integration `d91891e`, and trie
integration `7f07ce2` are already in the pinned main history; queued lint or newer
work is outside this historical closure decision.

## Pinned heads and decisions

| Historical branch | Exact head | Changed files | Recovered useful content / decision |
|---|---|---:|---|
| `w/asr-gpu` | `26d77f9cb14f12c53ea6fb01782cedaf23490580` | 1 | Original CPU smoke/backend diagnostics patch is already recovered; ancestry only. |
| `w/performance-release` | `b0c41f6fbfe92d8423b5bbe3169524ffb7510acb` | 10 | Four original commits have identical stable patch IDs to main commits; current tools retain further lifetime/measurement fixes; ancestry only. |
| `w/review-app2` | `985633c55d6ae731c450157d78ddc494d0e8614e` | 6 | Report restored byte-for-byte, all test names/assertions retained; ancestry only. |
| `w/review-asr-context` | `d0f78f2045faa68a2ed876282fc71951ff6c94e9` | 3 | Historical report and original integration assertions restored with current CPU/API fixtures; ancestry only. |
| `w/review-data` | `e4efd95413fdf84d3ef958a5b9900fb11eb6818b` | 3 | Historical audit/report restored; collision tests now require specific rejection or exact distinct PCM instead of broad exception success; ancestry only. |
| `w/review-eval` | `f764b18311b3bd2f68fd45e90cff85946f83c726` | 5 | All eight original data/eval files are present across this branch and review-data, plus the new round-two regression file; repaired benchmark contracts strengthen five renamed tests; ancestry only. |
| `w/review-fusion-decoder` | `b7cc45fd25a93e27becca68c16e4b7454cfead0c` | 4 | All original assertions and recorded-control audit retained; explicit identifier policy and mandatory regression markers incorporate repaired contracts; ancestry only. |

`w/review-closure` head `9a618636cf660e518d71f40b086df84aacab4b08`
**is already an ancestor** of this main, through integration `4fe1b68`.
That preserves decoder review three, console/security reviews and tested web fix
ancestry. It does not make the original superseded review heads ancestors.

## Exact content and contract evidence

The JSON inventory records every historical head, merge base, unique commit,
changed path, historical/target SHA-256, absent test name and removed assertion
count. Python is parsed with AST only; historical code is never imported/run.
Assertion equality ignores formatting, while test renames or changed assertions
remain flagged for manual review. Equal names alone are not recovery proof.

### ASR and performance implementation

Stable Git patch IDs match for all five original implementation commits below;
the recovered commits are ancestors of the target. Full SHAs and patch IDs are
in `equivalent_recovered_commits` in the saved JSON.

| Original | Recovered in main | Useful patch |
|---|---|---|
| `26d77f9` | `daa86f0` | CPU-capable smoke and backend/provider diagnostics |
| `385716e` | `8047424` | Frozen duration-blind DEV protocol/selection |
| `5a17395` | `c0c09c3` | Actual worker/loopback benchmark, quality and lifetime checks |
| `b6c30b5` | `7c5fc02` | Bounded batches, native cancellation and frozen audio |
| `b0c41f6` | `108c203` | Measured multi-voice CPU results and honest CUDA-pending evidence |

`performance_bounded.py`, `performance_cli.py`, `performance_lifecycle.py`,
`test_bounded.py`, and `test_protocol.py` are byte-identical to the old branch.
Current `performance_protocol.py` adds a configurable output root.
Current `performance_run.py` closes the ASR model before releasing its batch GPU
lock, adds model state/lifetime-event observations, bounded lock timeout and
explicit hints-OFF metadata, and honors the later retained-session priority.
`test_lifecycle.py` retains every original assertion and adds snapshot coverage.
Do not overwrite these changes with the old benchmark files.

All historical nonblank lines of `docs/PERFORMANCE.md` remain. The results
document replaces only its old "CUDA pending" heading and appends later GPU
evidence/limitations. Its original CPU measurements remain historical evidence.

### Original independent reviews

- **App:** `docs/REVIEW_APP2.md` and `test_cache.py` are byte-identical to the
  original branch. Every original test name and assertion expression in the
  other five review files remains. Formatting, candidate fixture routing and
  removal of proven strict-xfail markers account for the differences. Current
  REVIEW_APP3 records the seven original R1-R4 cases passing before marker
  removal; the verbatim APP2 findings describe historical behavior.
- **ASR/context:** every historical nonblank report line and every original
  assertion/test name remains. `measure_context.py` changes only its D: output
  destination. The original tests explicitly mock zero CT2 CUDA devices and
  import the integrated app directly, removing old sibling-source discovery.
  REVIEW_ACOUSTIC2 records 22 restored original cases and the later independent
  lifetime/probability findings and closures. Review restoration is visible in
  main commit `5ab0306`, with round-two follow-up `b56c1c7`.
- **Data/eval:** restoration `c2ddc10`, follow-ups `f0b8301`/`7ffe80f`, and merged
  round-two ancestry `2b5d618` preserve all eight original files. The ninth file,
  `test_round2_integration.py`, adds the newer independent regressions. REVIEW_EVAL and
  REVIEW_DATA append explicit historical/closure context; only reproduction
  interpreter/Ruff paths change in the historical text. Data's two removed
  assertion expressions belonged to the old ContextASR fallback that accepted
  either any ValueError or a successful manifest. The replacement requires
  `Duplicate source audio basename`, no dataset and no staging artifact.
  Hear must build two distinct files with exact original PCM, rather than
  accepting any ValueError. Duplicate keys and absent-context targets remain
  ordinary mandatory regressions.
- **Eval's five renamed tests are intentional repaired contracts:** perfect
  reference-oracle scores now become three AttributeError failures/null quality;
  copied run IDs now reject; measurement/provenance now survive aggregation;
  null context is a labelled control with strict-mode rejection; undeclared
  execution/cache/startup remain explicitly unknown. Frozen/slotted inference
  requests exclude truth, targets, spoken text, root and context path. Forged
  counts, unknown statuses, incompatible WER policies and missing declared
  targets are still rejected. `test_metrics_and_failures.py` is byte-identical.
  Scripted answers replace use of a reference oracle in unrelated valid-score
  fixtures. Do not restore assertions that require the old defects.
- **Fusion/decoder:** every original test name/assertion expression remains in
  both test modules; the old negative-control audit adds producer code hashes.
  Accepted mappings explicitly select `identifier_dictation`; conservative
  common-language examples remain suggestions. All original eleven xfail cases
  are mandatory. REVIEW_DECODER3 and combined closure preserve additional
  negation/interior-punctuation regressions and their owner fix. The historical
  report changes one present-tense sentence to past tense; all findings,
  recorded metrics and probability/trie limitations remain.

Legacy TermFA completeness and independent model-execution/startup proof remain
known limits, not missing historical fixes. Reported full-suite and model
results in these preserved documents were not rerun by this audit.

## Failed ASR worktree: uncommitted source recovered

Read only the six whitelisted Python paths in
`contextvoice-wt/asr-gpu`; no `.env`, model files or environment secrets were
opened. Four tracked paths are modified and two paths are untracked. The JSON
records local content hashes and comparisons with pinned main.

- `_common.py`: lazy effective-device detection, CPU avoiding the GPU guard,
  avoiding backend-free close work, and CUDA release behavior are present in
  current source. Later retained-exception and session cleanup is stronger.
- `parakeet.py`: provider/actual-CUDA detection, CPU fallback without Torch and
  explicit provider choice are present. Current bounded threads/workspace and
  failed-backend cleanup are additional fixes.
- `whisper.py`: auto CPU selects int8, CUDA selects float16; backend receives
  effective device. Iterator close and clearing `segments`, segment, word,
  info and close references before GPU unlock are present. Current probability
  validation and hint-token budgeting must be retained.
- Local `asr_smoke.py` differs from its committed head by formatting only; current
  main retains the smoke and adds verified dual-engine completion gating.
- Untracked `asr_pilot.py` is present on main; its sole textual addition is
  per-condition `hint_diagnostics`. Original frozen manifest cohort, paired
  no-context/hints predictions, backend diagnostics and score-after-inference
  flow remain.
- Untracked `test_runtime.py`: all original test names and assertion expressions
  survive. CPU/provider fixtures add bounded-thread checks; generator/conversion
  cleanup expands to close failure, explicit sessions and retained exceptions;
  additional Parakeet and unavailable-Torch tests strengthen the contract.

Recovery is traceable through `d0ef328`, `62d5f38`, `9cbf391`, `25698c4` and
`f0476b8` on main. **Critical unrecovered source needs: none found in this scope.**
The failed worktree is deliberately left untouched; do not commit or merge its
dirty source to prove closure.

## Exact remaining lead action

No content cherry-pick from the seven old heads is recommended. After confirming
their heads have not changed and that the lead's final tree still contains these
recoveries, record only the remaining ancestry. These are recommendations, not
commands executed by this worker. On the lead's main checkout, preserve its tree
with one explicit ours-strategy merge of the audited historical heads:

```powershell
git merge -s ours --no-ff -m 'Record superseded branch ancestry after content recovery audit' 26d77f9cb14f12c53ea6fb01782cedaf23490580 b0c41f6fbfe92d8423b5bbe3169524ffb7510acb 985633c55d6ae731c450157d78ddc494d0e8614e d0f78f2045faa68a2ed876282fc71951ff6c94e9 e4efd95413fdf84d3ef958a5b9900fb11eb6818b f764b18311b3bd2f68fd45e90cff85946f83c726 b7cc45fd25a93e27becca68c16e4b7454cfead0c
```

Use `-s ours` (whole-tree preservation), not `-X ours` (conflict preference).
The lead can instead record separate merges of these same pinned heads. Verify
each with `git merge-base --is-ancestor <head> main` and verify that the merge's
tree equals its first parent's tree. No ancestry action is needed for
`9a618636cf660e518d71f40b086df84aacab4b08`.

## Reproduce and verification

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
& D:/contextvoice-data/venv/Scripts/python.exe scripts/branch_closure.py --target 22ba9a4c9030fdcaae376f85e793f1645e77c005 --asr-worktree C:/Users/senni/contextvoice-wt/asr-gpu
& D:/contextvoice-data/venv/Scripts/python.exe -m unittest discover -s tests/branch_closure -v
& D:/contextvoice-data/venv/Scripts/python.exe -m ruff check scripts/branch_closure.py tests/branch_closure
& D:/contextvoice-data/venv/Scripts/python.exe -m ruff format --check scripts/branch_closure.py tests/branch_closure
```

Saved artifact: `D:/contextvoice-data/runs/branch-closure/audit.json`, plus this
document copied to `recovery-evidence.md` there. All worktree labels and branch
heads are inventoried; absolute checkout paths, source bodies, Git stderr and
environment values are excluded from the JSON. Read-only Git sets
`GIT_OPTIONAL_LOCKS=0`. The script writes only its requested audit artifact.

Seven meaningful stdlib unit tests pass: absent content, removed tests/assertions,
duplicate assertions, formatting-only changes, changed-contract review, historical
doc-line retention, and avoiding execution/serialization of audited source.
Scoped Ruff lint and format pass. No packages installed, shared-file changes,
model/GPU/LLM/network calls or new accuracy measurements.
