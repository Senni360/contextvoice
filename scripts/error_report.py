"""Render aggregate evidence and exactly five DEV examples; no TEST examples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path("D:/contextvoice-data/runs/error-analysis")


def render(data: dict, dev: list[dict]) -> str:
    groups = {(g["artifact"], g["split"], g["method"]): g for g in data["groups"]}

    def group(artifact, split, method):
        return groups[(artifact, split, method)]

    def table(artifact, split, methods):
        lines = [
            "| Method | Clips | Exact targets | FA total / new / retained | WER errors/words |",
            "|---|---:|---:|---:|---:|",
        ]
        for method in methods:
            g = groups.get((artifact, split, method))
            if g is None:
                lines.append(f"| {method} | pending | pending | pending | pending |")
                continue
            new = g["new_false_terms"] if g["base_audited_rows"] == g["rows"] else "unmatched"
            lines.append(
                f"| {method} | {g['rows']} | {g['hits']}/{g['targets']} | "
                f"{g['false_terms']} / {new} / {g['preexisting_retained']} | "
                f"{g['word_errors']}/{g['reference_words']} |"
            )
        return "\n".join(lines)

    def example(artifact, method, id):
        r = next(r for r in dev if (r["artifact"], r["method"], r["id"]) == (artifact, method, id))
        if r["split"] != "dev":
            raise ValueError("examples must be DEV")
        return r

    a = "decoder-real/pilot-phone-dev-final"
    examples = [
        (
            a,
            "context_exact",
            "synth-zod-0000",
            (
                "The lexical errors `in fur input/output` remain; restoring `z4Schema` does not recover "
                "`InferInput` or `InferOutput`. Those two targets are absent from recorded phone candidates."
            ),
        ),
        (
            a,
            "context_exact",
            "synth-pydantic-0002",
            "`field` → `Field` is a case correction. Both phone-only and phone+LLM leave this target missed.",
        ),
        (
            a,
            "context_exact",
            "synth-flask-0001",
            (
                "`template filter` → `template_filter` is code orthography. The generic first occurrence is "
                "also rewritten; `The` is a new strict case-sensitive false term, despite equivalent lowercase WER."
            ),
        ),
        (
            "resolver-controls/v3/dev",
            "context_rich_resolver",
            "controls-v1-claude-integration-00-clean",
            (
                "`cloud` → `Claude` changes lexical identity and requires semantic intent; this is not code "
                "spacing. The unrelated ASR deletion `Ask` → `As` remains."
            ),
        ),
        (
            "resolver-controls/v3/dev",
            "biased_asr",
            "controls-v1-preferences-00-clean",
            (
                "Ordinary `use state preferences` becomes `useState Preferences`, a new false identifier. "
                "The frozen context resolver retains the original sentence on this DEV row."
            ),
        ),
    ]
    example_lines = []
    for artifact, method, id, explanation in examples:
        r = example(artifact, method, id)
        example_lines.append(
            f"- **{id} ({method})**: reference “{r['reference']}”; base “{r['base']}”; "
            f"output “{r['output']}”. {explanation}"
        )

    gpu = group("baselines-real/paired-dev-whisper-gpu-asr/synth-coding", "dev", "plain")
    hints = group("baselines-real/paired-dev-whisper-gpu-asr/synth-coding", "dev", "hints")
    prod_label = "baselines-real/paired-dev-whisper-gpu-asr/synth-coding-production"
    production_hints = groups.get((prod_label, "dev", "hints"))
    prod_progress = (
        (
            f"{production_hints['rows']}/420 completed DEV clips, "
            f"{production_hints['hits']}/{production_hints['targets']} targets, "
            f"{production_hints['false_terms']} false terms "
            f"({production_hints['new_false_terms']} new relative to matched unhinted ASR)"
        )
        if production_hints
        else "no completed DEV hints output"
    )
    prod_status = data["metadata"].get(prod_label, {}).get("status", "unknown")
    kinds = gpu["target_error_kinds"]
    candidate = group(a, "dev", "phone_llm")
    cov = data["metadata"]["production_context_coverage"]["coverage"]
    coverage_lines = []
    for split in ["dev", "heldout_test"]:
        p, s = cov[split]["production"], cov[split]["standin"]
        coverage_lines.append(
            f"| {split} | {p['utterances']} | {p['full']['covered_occurrences']}/"
            f"{p['target_occurrences']} | {s['full']['covered_occurrences']}/{s['target_occurrences']} | "
            f"{p['top16']['covered_occurrences']}/{p['target_occurrences']} |"
        )
    settings = data["metadata"]["baselines-real/paired-dev-whisper-gpu-asr/synth-coding"][
        "metadata"
    ]
    cfg = settings["config"]
    perf = {k: v for k, v in data["metadata"].items() if k.startswith("performance-release/")}
    cuda = {
        k: v.get("settings", {})
        for k, v in perf.items()
        if v.get("settings", {}).get("device") == "cuda"
    }
    perf_gpu = (
        (
            "Performance GPU artifact settings: `" + json.dumps(cuda) + "`. "
            "Requested settings alone do not establish actual execution/model identity."
        )
        if cuda
        else (
            "No completed performance-release CUDA output was present. Its delivery declares CUDA and "
            "joint quality/latency evidence pending; available smoke/session files use CPU tiny.en."
        )
    )
    source_limits = (
        "Decoder reports do not expose original per-record full-context byte hashes; their "
        "derived inventory hashes and fixed within-report methods are matched, and current source "
        "contexts are snapshotted and inventory-checked. Historical summary/snippet bytes cannot "
        "be independently reconstructed. Fusion's recorded full-context/source/phone snapshot "
        "hashes and resolver's input/output hashes are verified."
    )
    return f"""# Error analysis of recorded outputs

Evidence snapshot: {data["created_at"]}. Offline analysis, $0 spend, no inference, GPU, network,
model execution, installations or parameter selection. `{len(data["groups"])}` separate method/split
groups and `{len(data["sources"])}` pinned source files; full denominators are in
`D:/contextvoice-data/runs/error-analysis/current/denominators.tsv`.

## Selection and measurement contract

Every exposed pilot row is exploratory, including its original nine TEST labels. The full holdout
is **171 records / 234 targets**, excluding nine written-or-spoken pilot overlaps. No holdout
examples or term names appear here. New holdout output cannot select thresholds or prompts.
Controls TEST figures are descriptive; previous reviews exposed some of that set. Synthetic voices,
repeated templates and clean/noise pairs limit independence. Source-selected public subsets are not
full-dataset estimates. DEV examples below are observations, not requests to change frozen policies.

Scores use shared Unicode-word-bounded, literal case-sensitive TermAcc/FA and normalized WER.
Case-only, tokenized identifier orthography and lexical-or-missing categories are mutually exclusive;
the last category does not prove a semantic error. New false terms are per-record set differences
against recorded base ASR using the **same context inventory**. Case-sensitive FA can count a
capitalization change in an ordinary word; it is not automatically a novel semantic insertion.
Hints compare against matched unhinted outputs where available; unpaired hints have no attributed
new-FA denominator. No ASR backends, subsets, fusion revisions or timing regimes are pooled.
{source_limits}

## Completed full DEV GPU ASR

{table("baselines-real/paired-dev-whisper-gpu-asr/synth-coding", "dev", ["plain", "hints"])}

Plain's {gpu["targets"] - gpu["hits"]} misses comprise **{kinds["case_only"]} case-only,
{kinds["orthography"]} orthography and {kinds["lexical_or_missing"]} lexical/missing** errors.
Hints leave {hints["targets"] - hints["hits"]} misses; this is an ASR-prompt comparison, not phone evidence.
Common plain DEV misses: {", ".join(f"`{t}` ({n})" for t, n in gpu["dev_common_misses"])}.

## Pilot decoder: each method uses the same recorded CT2 tiny.en n-best/audio/context

DEV (21 clips, 39 targets):

{table(a, "dev", ["baseline", "nbest", "context_exact", "context_llm", "phone_only", "phone_default", "phone_llm"])}

Original TEST label (9 clips, 10 targets), **exploratory pilot; descriptive only**:

{table("decoder-real/pilot-phone-test-final", "test", ["baseline", "nbest", "context_exact", "context_llm", "phone_only", "phone_default", "phone_llm"])}

No-phone lexical+LLM recovers 18 DEV targets: 17 orthographic and one case-only, zero lexical
recoveries. Research phone+LLM recovers 11: nine orthographic and two lexical/missing. Its
**{candidate["candidate_absent_misses"]}/{candidate["candidate_audited_misses"]} remaining DEV misses**
have no exact target in the recorded research phone candidates. Candidate presence is required
for constrained selection; absence is not proof that speech lacked the term. The default 50% phone
coverage gate leaves every pilot output unchanged. Reversed-phone control does too. Research
phone-only vs lexical mapping differs on 16/21 DEV and 6/9 original TEST outputs; these methods
also differ in policy/candidate generation, so this is a conditional contrast, not isolated acoustic gain.
Same-backend PyTorch tiny.en trie: DEV zero/frozen strength2 = 12/39 → 13/39, zero FA;
original TEST = 0/10 → 0/10, FA 1 → 2 across nine clips. CT2 is a different backend.

## Guarded fusion and resolver controls

Frozen fusion with actual recognized phones vs its no-phone ablation: **0/30 output changes**,
31/49 hits, three false terms (two new, one preexisting ASR false term). DEV 28/39, original TEST
3/10. All 19 gained targets are orthographic. The two new false terms are generic code phrase
rewrites; the single preexisting term must not be attributed to fusion. Same frozen configuration,
audio hashes and contexts; this is the direct phone ablation.

Clean controls, guarded fusion:

{table("fusion-calibration/controls-dev-v2", "dev", ["baseline", "guarded_fusion"])}

{table("fusion-calibration/controls-test-frozen", "test", ["baseline", "guarded_fusion"])}

Frozen resolver v3 DEV:

{table("resolver-controls/v3/dev", "dev", ["base_unhinted", "biased_asr", "biased_rich_resolver", "context_rich_resolver"])}

Frozen resolver v3 TEST, descriptive:

{table("resolver-controls/v3/test", "test", ["base_unhinted", "biased_asr", "biased_rich_resolver", "context_rich_resolver"])}

Resolver TEST negative-insertion clips: biased ASR 17/54, biased rich 7/54, context rich 3/54.
Its five DEV lexical recoveries include semantic alias corrections, whereas identifier spacing/case
gains in coding/public data do not demonstrate semantic intent recovery.

The older, unguarded decoder controls artifact is a separate fusion revision: 138 clips (69
clean/noise requests), baseline 0/30 targets and zero FA; lexical mapping 6/30 and **92 new FA**;
lexical+LLM 6/30 and **53 new FA**. Of those 53, 40 are strict case-only reference variants. All
138 lack recognized phones; missing-phone abstention is not acoustic accuracy. The source-selected
phone controls have six DEV and six TEST clips, all negative: zero phone-method new FA, but no
positive-recall denominator. These overlap the larger controls and are never pooled.

## Public recordings: dataset-specific alias behavior

| Recorded Parakeet CPU subset | Clips | Plain → aliases targets | New false terms | WER errors/words |
|---|---:|---:|---:|---:|
| HearInContext English | 320 | 32/66 → 36/66 | 0 | 180/2128 unchanged |
| AMI technical | 12 | 0/15 → 15/15 | 0 | 8/185 unchanged |
| ContextASR English | 12 | 34/86 → 38/86 | 0 | 208/1317 unchanged |
| LibriSpeech test-clean negative control | 12 | no targets | 0 | 7/387 unchanged |

Every gained public target is case-only. These are not lexical or acoustic recoveries. HearInContext
has 254 negative clips; LibriSpeech has 12. Zero insertions describe these observed denominators.

## Production absent-target confounding

| Split | Clips | Production full coverage | Standin full coverage | Production top16 |
|---|---:|---:|---:|---:|
{chr(10).join(coverage_lines)}

Synthetic references were generated from standin contexts; production misses reflect a different
candidate inventory. **329/741 DEV targets** are absent from production context; 291 of 619 plain
ASR misses are absent. Identical 420 plain hypotheses score 25 FA under standin and 217 under
production: changing the context inventory changes FA even without any output change. These
217 are preexisting ASR matches under production scoring, not 217 new fusion insertions.
Production hints: **{prod_progress}**; source report status `{prod_status}`. Remaining outputs
are pending until all planned rows complete. Do not compare a partial hints subset to all 420 plain rows.

## Five representative DEV examples

{chr(10).join(example_lines)}

## Metadata, latency and pending evidence

Full DEV ASR metadata declares engine `{cfg["engine"]}`, model `{cfg["model"]}`, device
`{cfg["device"]}`, beam `{cfg["beam_size"]}`, requested compute type `{cfg["compute_type"]}`,
local-files-only, max 16 hints, two-thread environment, CT2
`{settings["packages"]["ctranslate2"]}` and faster-whisper `{settings["packages"]["faster-whisper"]}`.
GPU inventory declares RTX 3060 12 GB. Component hashes, commit and complete settings are pinned
in summary metadata. A null requested compute type does not independently prove the actual
compute precision or checkpoint revision; no additional model/GPU job was run to audit it.

{perf_gpu}
Some performance files carry requested float16/beam5 alongside `tiny_settings` declaring
tiny.en/int8/beam1/16 hints; use the actual engine settings when comparing. Plain smoke configured
with fusion `none` is distinct from guarded `auto` product behavior. Existing `auto` CPU performance
outputs precede later guard revisions and are not release validation for current code. Decoder
stage/cache replay timings are not fresh end-to-end latency; original recorded network timings
also cannot be added to median ASR/phone timings to construct E2E.

Completed independent 171-row accuracy outputs, complete matched production-context hint/fusion
outputs, and production GPU joint accuracy/latency remain **pending** in this snapshot. The runner
discovers new baseline row files on rerun; final decoder/fusion/resolver adapters preserve their
frozen revisions. It fails on source/metric identity mismatches rather than silently joining data.

## Reproduction and verification

From the error-analysis worktree, set `PYTHONPATH` to its `src` and use shared Python:

```powershell
$env:PYTHONPATH = (Get-Location).Path + '/src'
$env:PYTHONDONTWRITEBYTECODE = '1'
& D:/contextvoice-data/venv/Scripts/python.exe scripts/error_analysis.py --output D:/contextvoice-data/runs/error-analysis/current
& D:/contextvoice-data/venv/Scripts/python.exe scripts/error_report.py
```

Review `current/report.md`, then copy it to this owned document when artifacts complete. Pinned
source bytes, configs/hashes, aggregates, contrasts and TSV stay on D:. `dev-records.json` contains
DEV only; TEST examples remain in original restricted evidence snapshots, never in worker-facing
examples. Offline integrity tests cover case/boundary/symbol scoring, false-term attribution,
duplicate/mixed split rejection, source snapshots, incompatible joins and TEST export suppression.
No new dependencies or shared-file changes.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "current")
    args = parser.parse_args()
    if not args.input.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("report artifacts must stay under error-analysis on D:")
    data = json.loads((args.input / "summary.json").read_text(encoding="utf-8"))
    dev = json.loads((args.input / "dev-records.json").read_text(encoding="utf-8"))
    (args.input / "report.md").write_text(render(data, dev), encoding="utf-8")
    print(args.input / "report.md")


if __name__ == "__main__":
    main()
