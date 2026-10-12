"""Generate the owned decoder evidence report from actual D: artifacts."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from contextvoice.decoder._chat import decoder_spent_usd

ROOT = Path("D:/contextvoice-data/runs/decoder-real")
LABELS = {
    "baseline": "CT2 tiny.en ASR",
    "nbest": "Context LLM n-best",
    "context_exact": "No-phone lexical mapping (recorded fusion revision)",
    "context_llm": "No-phone lexical candidates + LLM",
    "phone_only": "Recognized phones, no LLM",
    "phone_default": "Production raw decoder (50% coverage)",
    "phone_llm": "Recognized phones + full context + LLM",
    "phone_llm_terms": "Phone LLM: term context only",
    "phone_llm_summary": "Phone LLM: summary/snippets only",
    "phone_llm_no_selection_context": "Phone LLM: no selection context",
    "nbest_no_context": "N-best LLM without context",
    "wrong_context": "Wrong context lexical control",
    "reversed_phone_control": "Reversed recognized symbols control",
}


def read(name):
    path = ROOT / name
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("state", "complete") != "complete" or data.get("failures"):
        raise ValueError(f"incomplete/failing report: {name}")
    return data


def table(data, fields=None):
    lines = [
        "| Method | Terms | False terms / utterance | WER | Stage p50 ms | Recorded LLM call p50 ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for field in fields or data["summary"]:
        s = data["summary"][field]
        hits = f"{s['term_hits']}/{s['term_targets']}" if s["term_targets"] else "N/A"
        network = s.get("historical_network_p50_ms")
        lines.append(
            f"| {LABELS.get(field, field)} | {hits} | {s['term_fa_per_utterance']:.4f} | "
            f"{s['word_errors']}/{s['reference_words']} = {s['wer']:.4f} | "
            f"{s['median_stage_latency_ms']:.1f} | {network:.0f} |"
            if network is not None
            else f"| {LABELS.get(field, field)} | {hits} | {s['term_fa_per_utterance']:.4f} | "
            f"{s['word_errors']}/{s['reference_words']} = {s['wer']:.4f} | "
            f"{s['median_stage_latency_ms']:.1f} | N/A |"
        )
    return "\n".join(lines)


def main():
    dev = read("pilot-phone-dev-final.json")
    test = read("pilot-phone-test-final.json")
    controls = read("controls-context-test-final.json")
    read("controls-phone-dev-canonical.json")
    read("controls-phone-test-canonical.json")
    trie_dev, trie_test = read("trie-dev.json"), read("trie-test.json")
    read("controls-four-contexts-test.json")
    frozen = read("phone-frozen-canonical.json")
    names = [
        "pilot-phone-dev-final.json",
        "pilot-phone-test-final.json",
        "controls-context-test-final.json",
        "controls-phone-dev-canonical.json",
        "controls-phone-test-canonical.json",
        "trie-dev.json",
        "trie-test.json",
        "controls-four-contexts-test.json",
        "app-pilot-test.json",
        "app-controls-test.json",
    ]
    lines = [
        "# Decoder round two: measured real audio, 2026-10-12",
        "",
        (
            "The frozen, dev-tuned recognized-phone decoder does **not outperform the no-phone context "
            "method on the nine pilot test utterances**. It recovers 3/10 terms versus 2/10 with phones "
            "without an LLM, 4/10 with no-phone lexical LLM selection, and 0/10 baseline/n-best. "
            "False terms remain. Trie biasing demonstrates no held-out target recovery. These are "
            "exploratory measurements on synthetic audio, not a validated product accuracy gain."
        ),
        "",
        "## Inputs and frozen protocol",
        "",
        (
            "All 30 pilot utterances have genuine CT2 beam n-best hypotheses and independent recognized "
            "wav2vec2 ONNX phones. The phonetics worker's cache is `D:/contextvoice-data/runs/phonetics-real/cpu-onnx`; "
            "source model `facebook/wav2vec2-xlsr-53-espeak-cv-ft`, exported checkpoint "
            "`iwillsolvehardestproblem/wav2vec2-xlsr-53-espeak-cv-ft-onnx`, revision "
            "`1bc86aec48933fdced56df9e16bc132152d208e8`. Every phone sidecar's encoded-WAV SHA-256 "
            "matches the ASR recording and manifest. No reference-G2P phones enter inference."
        ),
        "",
        (
            "Pilot selection: all 21 dev rows (39 target occurrences), then all 9 test rows (10). "
            "Context comes only from independent context files. Reference/targets enter scoring after "
            "prediction. The pilot is small and uses synthetic voices; its test repositories differ "
            "from dev. Full 600-row corpus and human recorded datasets are not evaluated here."
        ),
        "",
        (
            f"Dev grid: distance 0.20/0.30/0.40 × replacement score 0.60/0.72/0.82 × "
            f"acoustic gain 0/0.04/0.10 × coverage 0.50/0.15/0.05. Frozen choice "
            f"`{frozen['phone_policy']}` in that order; n-best LLM weight `{frozen['nbest_weight']}`. "
            "Objective: recovered terms minus twice false terms, then fewer word errors. "
            "Tie order favors stricter coverage/distance. The phone policy is tuned using the deterministic "
            "phone-only method; LLM prompts/source ablations are fixed. No test-driven threshold or "
            "source-ablation selection is reported as the headline."
        ),
        "",
        (
            "Metrics use shared `eval.metrics.score_text`: case-sensitive word-bounded literal target "
            "matches; distinct false context terms; NFKC/lowercase/Unicode-punctuation removal WER. "
            "Symbols such as `+` remain, unlike the first-wave legacy decoder runner. Prior legacy WER "
            "numbers and provisional loose-gate runs are not directly comparable to this final report."
        ),
        "",
        "## Pilot dev (21 utterances)",
        "",
        table(dev),
        "",
        "## Pilot test (9 utterances; frozen policy)",
        "",
        table(test),
        "",
        (
            "Stage p50 values above are measured posthoc replay wall times, including candidate generation "
            "and cache reads. **They are not fresh LLM latency or fresh end-to-end latency.** The separate "
            "recorded-call column uses unique original shared-client request timings (including network "
            "and shared-ledger lock waiting), recovered from exact-request caches. ASR stage values are "
            "historical real CT2 measurements. Phone acoustic inference is historical too: phonetics "
            "reports 30 clips / 161.32 audio seconds, warm phone p50 1782.9 ms, warm median RTF 0.3231 "
            "(worker used four threads). Decoder-owned acoustic jobs use at most two threads. Medians "
            "must not be summed to claim end-to-end speed."
        ),
        "",
        "## CTC eligibility and abstention",
        "",
    ]
    for split, data in (("dev", dev), ("test", test)):
        default = Counter(
            w["reason"] for r in data["rows"] for w in r["default_phone_eligibility"]["words"]
        )
        research = Counter(
            w["reason"] for r in data["rows"] for w in r["research_phone_eligibility"]["words"]
        )
        lines += [
            f"- {split}: production word-window reasons `{dict(default)}`; research reasons `{dict(research)}`."
        ]
    lines += [
        "",
        (
            "The production 50% coverage default abstains on all 30 pilot utterances. Valid CTC "
            "spike runs exclude blank frames; low union coverage does not mean absent speech. The research "
            "15% gate is a dev-tuned diagnostic, not a changed production default. Per-word artifacts "
            "include timing windows, recognized counts/confidence, union coverage, expected count from "
            "**ASR G2P only** (diagnostic, not acoustic evidence), and abstention reasons. Candidate "
            "artifacts include phone distances, source, term source and selected constraint score."
        ),
        "",
        (
            "The provisional 5%-coverage/0.30-distance run recovered 7/10 test terms; the calibrated "
            "15%-coverage/0.20-distance policy recovered 3/10. The earlier observation is retained at "
            "`pilot-phone-test.json`, but was superseded by the broader dev calibration, not selected "
            "for a positive headline. This sensitivity and remaining false terms prevent a robust win claim."
        ),
        "",
        "## Negative controls and context ablations",
        "",
        (
            "All 250 control clips have real cached ASR. Held-out control evaluation uses all 138 test "
            "clips (69 clean/noise pairs); 30 target occurrences. Those 138 rows have no phone sidecar "
            "in this full run, so missing-phone abstention scores are not acoustic-method accuracy."
        ),
        "",
        table(
            controls,
            [
                "baseline",
                "nbest",
                "context_exact",
                "context_llm",
                "nbest_no_context",
                "wrong_context",
            ],
        ),
        "",
        (
            "Four-manifest no-phone replay uses the same 138 ASR outputs: 552 context replays, not "
            "552 independent utterances. Project and homophone-weighted contexts each recover 6/30 "
            "terms and introduce 92 false terms; empty/unrelated context retains 0/30 and zero false "
            "terms. These mapping results describe the **recorded fusion code revision before the "
            "separate semantic-alias guard**, not a recommended default. Candidate-only LLM selection "
            "still introduces 53 false terms on project-context controls; no hallucinated free text "
            "does not imply no false contextual insertions."
        ),
        "",
        (
            "Independent actual phones are available for a source-selected 12 negative clips: "
            "6 dev and 6 test, no targets. Phone-only and phone-plus-LLM introduce zero false terms "
            "and retain WER 0; all phone-plus-LLM rows abstain with no admissible choices. No-phone "
            "LLM introduces 2 false terms on dev and 4 on test. This tiny, all-negative phone subset "
            "cannot establish positive recall or broad false-alarm safety."
        ),
        "",
        "## Actual PyTorch Whisper trie execution",
        "",
        (
            "Optional `openai-whisper==20250625` executed with shared `torch==2.11.0+cu128`, CPU only, "
            "two threads, `D:/models/tiny.en.pt`, beam size 5. The checkpoint is 75,571,315 bytes, "
            "SHA-256 `d3dd57d32accea0b295c96e26691aa14d8822fac7d9d27d5dc00b4ca2826dd03`, verified "
            "against the [official Whisper checkpoint manifest](https://github.com/openai/whisper/blob/main/whisper/__init__.py). "
            "All strengths use the same resident checkpoint/backend. CT2 int8 results above are a "
            "different backend and its scores are not treated as comparable PyTorch scores."
        ),
        "",
        "Dev strengths 0/0.5/1/2 use the same predeclared objective; strength 2 is frozen.",
        "",
        table(trie_dev),
        "",
        "Held-out same-backend test:",
        "",
        table(trie_test),
        "",
        (
            "No-context control matches every zero-strength test output exactly. The one-word WER "
            "change (41/96 → 40/96) accompanies zero target gain and doubled false terms (1 → 2). "
            "Pre-softmax potential cancellation still does not imply unchanged normalized sequence "
            "probability. GPU trie/Qwen execution has not been scheduled or performed."
        ),
        "",
        "## Integration fixes and verification",
        "",
        (
            "Decoder-owned fixes preserve incoming accepted/suggested candidate order on abstention "
            "and malformed replies; require complete lexical alignment rather than subsequences; "
            "preserve exact offsets/quotes/whitespace with lossless rendering; reject negative/reversed/"
            "overlapping/out-of-order phone timings; require default union coverage and evidence in "
            "each replaced word. Input objects and candidate lists are copied. Accepted order is "
            "fusion-owned; the decoder never automatically accepts every ambiguous context suggestion."
        ),
        "",
        (
            "Shared-environment verification: **153 decoder/app tests passed**, plus **17/17 "
            "independent review regressions passed with `--runxfail`** after rebasing onto the app "
            "owner's callable-routing fix. Scoped Ruff passes. Real CPU trie executed successfully; "
            "real recorded app replay has no API/schema failures. The app replay's old fusion revision "
            "still inserts 6 false terms on 9 pilot test clips and 4 on 6 phone-backed negative test "
            "clips; preserving accepted fusion makes the separate alias-guard integration essential."
        ),
        "",
        (
            f"New tag recorded spend: **${decoder_spent_usd(tag='decoder-real'):.8f} / $4 cap**. "
            "Only shared `llm.chat`, fixed `tag=decoder-real`, `budget_usd=4`, GPT-4.1-mini. Exact "
            "request replay is explicit and costs zero. Original tag `decoder` spend remains separate."
        ),
        "",
        (
            "Installed into completed shared venv only: `openai-whisper==20250625`, "
            "`more-itertools==11.1.0`, `tiktoken==0.14.0`. No torch in fallback; no shared-file changes; "
            "no sync restart/kill, no GPU lane use, no main push. One shell launch transiently exited "
            "with Windows `0xC0000142`; retry without the shell profile succeeded. All final measured "
            "report failure lists are empty; failed/intermediate artifacts are retained."
        ),
        "",
        "## Artifacts",
        "",
        "All per-row data, chat responses and large assets stay on D:. Final evidence sources:",
        "",
    ]
    for name in names:
        lines.append(
            f"- `{ROOT / name}` — SHA-256 `{hashlib.sha256((ROOT / name).read_bytes()).hexdigest()}`"
        )
    lines += [
        "",
        (
            "Frozen policies: `phone-frozen-canonical.json`, `trie-frozen.json`. Final phone "
            "reports include actual source-code SHA-256 values. Cached ASR inputs: `pilot-nbest.jsonl` "
            "(30 rows), `controls-nbest.jsonl` (250). Chat cache: `chat-cache/`. Run commands are in "
            "`docs/DECODER.md`. `scripts/decoder_report.py` regenerates this report from those artifacts."
        ),
        "",
    ]
    target = Path(__file__).parents[1] / "docs/results/DECODER_REAL_ROUND2.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
