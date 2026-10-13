"""Frozen acoustic AFTER generative replay; unsupported edits preserve generation."""

from __future__ import annotations

import json
from time import perf_counter

from wildcard_round2 import ROOT, acoustic_rows, sources
from wildcard_s2 import digest, read, summarize, write

from contextvoice.acoustic_verify.policy import AcousticResult, VerifiedSpan
from contextvoice.eval.metrics import score_text


def main():
    _, selected = sources("fresh", "test")
    generation = {r["id"]: r for r in read(ROOT / "fresh-frozen-sol/rows.jsonl")}
    acoustic, source_path = acoustic_rows("fresh", "test")
    output = ROOT / "fresh-sol-post-acoustic"
    if output.exists():
        raise ValueError("preserve previous replay")
    output.mkdir()
    rows = []
    for item, raw, inventory in selected:
        before, cached = generation[item["id"]], acoustic[item["id"]]
        if cached["heard"] != raw["heard_text"] or cached["audio_sha256"] != raw["audio_sha256"]:
            raise ValueError("acoustic source mismatch")
        result = AcousticResult(
            cached["heard"],
            cached["proposals"],
            [VerifiedSpan(**span) for span in cached["verified_spans"]],
        )
        start = perf_counter()
        try:
            text = result.apply(before["text"])
            status = "applied" if text != before["text"] else "unchanged"
        except ValueError:
            text, status = before["text"], "fallback:unsupported_generated_edits"
        row = {
            "id": item["id"],
            "split": "test",
            "cohort": raw["cohort"],
            "status": "ok",
            "stack_status": status,
            "text": text,
            "latency_ms": (perf_counter() - start) * 1000,
            "metrics": score_text(item["text"], text, item["target_terms"], inventory).to_dict(),
        }
        rows.append(row)
    (output / "rows.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    summary = summarize(rows)
    summary["statuses"] = {
        status: sum(r["stack_status"] == status for r in rows)
        for status in sorted({r["stack_status"] for r in rows})
    }
    summary["scope"] = (
        "CPU compatibility replay over genuine cached audio scores; not fresh GPU or E2E"
    )
    summary["inputs_sha256"] = {
        "generation": digest(ROOT / "fresh-frozen-sol/rows.jsonl"),
        "acoustic": digest(source_path),
    }
    write(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
