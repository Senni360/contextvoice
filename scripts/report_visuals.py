"""Offline, pinned report charts. No inference, network, or third-party plotting deps."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
from pathlib import Path

from contextvoice.eval.metrics import score_text

ROOT = Path(__file__).resolve().parents[1]
RUNS = Path("D:/contextvoice-data/runs")
DATASETS = Path("D:/contextvoice-data/datasets")
FIGURES = ROOT / "docs/results/figures"
TOTAL_KEYS = ("target_hits", "target_count", "term_fa", "word_errors", "reference_words")


class Sources:
    """Read once, retain hashes, and reject changes before publishing derived data."""

    def __init__(self):
        self.pins = {}

    def read(self, path: Path, *, lines=False):
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        key = path.resolve().as_posix()
        if key in self.pins and self.pins[key] != digest:
            raise ValueError(f"Source changed during extraction: {path}")
        self.pins[key] = digest
        return [json.loads(s) for s in raw.splitlines() if s.strip()] if lines else json.loads(raw)

    def verify(self):
        verify_pins(self.pins)


def verify_pins(pins):
    for path, expected in pins.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Pinned source differs: {path}")


def percentile(values, q):
    if not 0 <= q <= 1 or not values or any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("Percentiles require finite nonnegative actual samples")
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    low, high = math.floor(index), math.ceil(index)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def keyed(rows):
    output = {}
    for row in rows:
        if row["id"] in output:
            raise ValueError("Duplicate row ID")
        output[row["id"]] = row
    return output


def score_rows(rows, manifest, contexts):
    totals = dict.fromkeys(TOTAL_KEYS, 0)
    false = {}
    for row in rows:
        source = manifest[row["id"]]
        if row["status"] != "ok" or row.get("error"):
            raise ValueError("Only completed successful rows are eligible")
        for left, right in (
            ("reference", "text"),
            ("target_terms", "target_terms"),
            ("context_id", "context_id"),
            ("split", "split"),
        ):
            if row[left] != source[right]:
                raise ValueError(f"Reference/target/context/split mismatch: {row['id']}")
        inventory = contexts[row["context_id"]]
        if row["context_terms"] != inventory:
            raise ValueError("Scoring inventory differs from matching dataset context")
        measured = score_text(row["reference"], row["hypothesis"], row["target_terms"], inventory)
        for field in TOTAL_KEYS:
            value = getattr(measured, field)
            if row["metrics"][field] != value:
                raise ValueError(f"Saved metric mismatch: {field}")
            totals[field] += value
        false[row["id"]] = set(measured.false_terms)
    return totals, false


def extract(runs=RUNS, datasets=DATASETS):
    sources = Sources()
    audit = sources.read(runs / "review-report/audit-round4.json")
    paired_audit = sources.read(runs / "report-draft/paired-audit-1951.json")
    if paired_audit["mismatches"]:
        raise ValueError("Independent paired audit has unresolved mismatches")
    quality = runs / "baselines-real/paired-heldout171-whisper-quality"
    producer = sources.read(quality / "report.json")
    if producer["status"] != "complete" or not producer.get("finished_at"):
        raise ValueError("Quality producer has not completed")
    frozen = sources.read(runs / "fusion-acoustic/coding-heldout171-frozen-v2.json")
    views = {}
    shared_ids = None
    reference_bindings = None
    shared_plain = None
    for name, dataset in (("standin", "synth-coding"), ("production", "synth-coding-production")):
        manifest = keyed(sources.read(datasets / dataset / "manifest.jsonl", lines=True))
        contexts = {}
        context_counts = {}
        for context_id in sorted({r["context_id"] for r in manifest.values()}):
            bundle = sources.read(datasets / dataset / "contexts" / f"{context_id}.json")
            terms = [t["text"] for t in bundle["terms"]]
            if len(terms) != len(set(terms)):
                raise ValueError("Duplicate inventory terms")
            contexts[context_id] = terms
            context_counts[context_id] = len(terms)
        variants = {}
        raw = {}
        false_sets = {}
        for variant in ("plain", "aliases", "fusion"):
            path = quality / f"{dataset}--{variant}.jsonl"
            rows = sources.read(path, lines=True)
            by_id = keyed(rows)
            ids = set(by_id)
            if len(ids) != 171 or (shared_ids is not None and ids != shared_ids):
                raise ValueError("Requires all 171 identical successful held-out IDs")
            shared_ids = ids
            bindings = {
                key: tuple(
                    json.dumps(by_id[key][f], sort_keys=True)
                    for f in ("reference", "target_terms", "audio_sha256")
                )
                for key in ids
            }
            if reference_bindings is not None and reference_bindings != bindings:
                raise ValueError("Paired audio/reference/target mismatch")
            reference_bindings = bindings
            totals, false = score_rows(rows, manifest, contexts)
            if (totals["target_count"], totals["reference_words"]) != (234, 1603):
                raise ValueError("Full scoring denominators must remain 234/1603")
            independent = [
                r
                for r in audit["baseline"]
                if r["run"] == quality.name and r["dataset"] == dataset and r["variant"] == variant
            ]
            if len(independent) != 1 or independent[0]["state"] != "complete":
                raise ValueError("Independent completed audit unavailable")
            if any(independent[0][k] != totals[k] for k in TOTAL_KEYS):
                raise ValueError("Independent audit disagrees")
            second = [
                r for r in paired_audit["paired"] if Path(r["path"]).resolve() == path.resolve()
            ]
            if len(second) != 1 or second[0]["totals"] != totals:
                raise ValueError("Report arithmetic audit disagrees")
            if second[0]["sha256"] != sources.pins[path.resolve().as_posix()]:
                raise ValueError("Report audit source hash differs")
            raw[variant], false_sets[variant] = by_id, false
            variants[variant] = {
                **totals,
                "n": len(ids),
                "source": path.as_posix(),
                "new_false_terms": sum(len(false[i] - false_sets["plain"][i]) for i in ids),
                "inherited_false_terms": sum(len(false[i] & false_sets["plain"][i]) for i in ids),
            }
        plain = {i: r["hypothesis"] for i, r in raw["plain"].items()}
        if shared_plain is not None and plain != shared_plain:
            raise ValueError("Plain ASR must match across context views")
        shared_plain = plain
        phone_changes = sum(
            raw["aliases"][i]["hypothesis"] != raw["fusion"][i]["hypothesis"] for i in shared_ids
        )
        if phone_changes:
            raise ValueError("This chart's no-phone-increment claim no longer holds")
        available = sum(
            t in contexts[r["context_id"]]
            for r in raw["plain"].values()
            for t in dict.fromkeys(r["target_terms"])
        )
        views[name] = {
            "dataset": dataset,
            "context_counts": context_counts,
            "cap": 100 if name == "standin" else 500,
            "available_targets": available,
            "variants": variants,
            "phone_dependent_text_changes": phone_changes,
        }
    latency = []
    matching_clips = None
    latency_ids = None
    selection_hash = None
    for engine in ("whisper", "parakeet"):
        for lifetime in ("app", "session"):
            path = runs / "performance-gpu" / f"{engine}-{lifetime}-pipeline-dev12.json"
            report = sources.read(path)
            if report["status"] != "completed" or not report["worker_closed"]:
                raise ValueError("Incomplete diagnostic latency source")
            if report["release"]["loaded"] is not False:
                raise ValueError("Completed diagnostic did not verify native model release")
            settings = report["settings"]
            if (settings["engine"], settings["lifetime"], settings["transport"]) != (
                engine,
                lifetime,
                "pipeline",
            ):
                raise ValueError("Diagnostic backend/lifetime/transport label mismatch")
            rows = [r for r in report["records"] if r["context_mode"] == "cached"]
            ids = set(keyed(rows))
            if len(rows) != 12 or len(ids) != 12:
                raise ValueError("Requires all 12 cached DEV requests")
            if latency_ids is not None and ids != latency_ids:
                raise ValueError("Diagnostic clip IDs differ")
            latency_ids = ids
            if selection_hash is not None and report["selection_sha256"] != selection_hash:
                raise ValueError("Diagnostic selection freeze differs")
            selection_hash = report["selection_sha256"]
            if any(r["stage_status"]["context"] != "hit" for r in rows):
                raise ValueError("Requires verified actual cached-context hits")
            if report["settings"]["fusion"] != "none" or report["engine_settings"]["asr_hints"]:
                raise ValueError("Diagnostic settings no longer match labeled protocol")
            if any(
                report["engine_settings"][field] != "none"
                for field in ("phonetic", "decoder", "resolver")
            ):
                raise ValueError("Diagnostic optional-stage settings no longer match protocol")
            bindings = {r["id"]: (r["context_sha256"], r["text"]) for r in rows}
            # Hypotheses differ between ASR backends; bind within each backend only.
            if lifetime == "app":
                matching_clips = bindings
            elif matching_clips != bindings:
                raise ValueError("Lifetime comparison must match context/text per clip")
            p95 = percentile([r["wall_ms"] for r in rows], 0.95)
            latency.append(
                {
                    "engine": engine,
                    "lifetime": lifetime,
                    "n": len(rows),
                    "p95_ms": p95,
                    "samples_ms": [r["wall_ms"] for r in rows],
                    "including_preparation_p95_ms": percentile(
                        [r["wall_ms"] + r["context_preparation_ms"] for r in rows], 0.95
                    ),
                    "session_load_ms": report.get("model_session_load_ms"),
                    "revision": report["revision"],
                    "engine_settings": report["engine_settings"],
                    "source": path.as_posix(),
                }
            )
    sources.verify()
    return {
        "schema_version": 1,
        "scope": "completed frozen synthetic holdout and DEV diagnostics",
        "freezes": {
            "numeric_policy_sha256": frozen["numeric_freeze_sha256"],
            "released_catalog_sha256": frozen["frozen_sha256"],
            "release_at_utc": frozen["release_at_utc"],
            "latency_selection_sha256": selection_hash,
        },
        "protocol": {
            "quality": "171 common successful TEST clips, 234 targets, 1603 words; "
            "Kokoro TTS; nine pilot overlaps excluded; plain unhinted turbo ASR; "
            "frozen conservative aliases vs independently recognized phones; cache replay",
            "scoring": "case-sensitive bounded exact terms; distinct false terms per row; "
            "micro WER (NFKC/lowercase/punctuation removal); full absent-target denominator",
            "latency": "12 cached-context DEV Pipeline requests each, eight TTS voices, "
            "4.864–5.120s; CUDA; plain fusion; hints/phones/decoder/resolver OFF; "
            "linear-interpolated p95; preparation outside request; different revisions; "
            "not complete production HTTP, not controlled speedup or population tail",
        },
        "views": views,
        "latency": latency,
        "sources_sha256": sources.pins,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--extract", action="store_true", help="Refresh from completed local sources"
    )
    parser.add_argument("--verify-sources", action="store_true")
    parser.add_argument("--data", type=Path, default=FIGURES / "report-data.json")
    parser.add_argument("--output-dir", type=Path, default=FIGURES)
    args = parser.parse_args()
    if args.extract:
        data = extract()
        args.data.parent.mkdir(parents=True, exist_ok=True)
        args.data.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    else:
        data = json.loads(args.data.read_text(encoding="utf-8"))
    if args.verify_sources:
        verify_pins(data["sources_sha256"])
    render(data, args.output_dir)
    print(
        json.dumps(
            {
                "data": str(args.data),
                "output": str(args.output_dir),
                "sources": len(data["sources_sha256"]),
                "cost_usd": 0,
            }
        )
    )


def render(data, output):
    """Deterministic editorial SVG, not a publication/statistical confidence claim."""
    output.mkdir(parents=True, exist_ok=True)
    charts = (recall_svg(data), tradeoff_svg(data), latency_svg(data))
    names = ("exact-term-recall", "quality-tradeoff", "cached-latency")
    for name, chart in zip(names, charts, strict=True):
        (output / f"{name}.svg").write_text(chart, encoding="utf-8")
    provenance = "".join(
        f'<li><code>{html.escape(path)}</code><br><code class="hash">{digest}</code></li>'
        for path, digest in data["sources_sha256"].items()
    )
    dataset_digest = hashlib.sha256((json.dumps(data, indent=2) + "\n").encode("utf-8")).hexdigest()
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ContextVoice · pinned evidence</title>
<style>
:root {{ color-scheme:light; --ink:#24332d; --muted:#58655e; --green:#28654b;
--rule:#d7ded7; --paper:#f7f7f0; }}
* {{ box-sizing:border-box; }}
html,body {{ margin:0; background:transparent; color:var(--ink);
font-family:Segoe UI,Arial,sans-serif; }}
main {{ max-width:960px; margin:0 auto; }}
.eyebrow {{ margin:18px 0 8px; color:var(--muted); font-size:12px;
letter-spacing:.13em; text-transform:uppercase; }}
h1 {{ font-family:Georgia,serif; font-size:31px; font-weight:400;
line-height:1.16; margin:0 0 12px; }}
.intro {{ font-size:15px; line-height:1.6; margin:0 0 22px; max-width:760px; }}
section {{ padding:18px 0; border-top:1px solid var(--rule); }}
.number {{ color:var(--green); font-size:12px; letter-spacing:.1em; }}
h2 {{ margin:7px 0; font:400 23px/1.25 Georgia,serif; }}
.caption {{ margin:8px 0; color:var(--muted); line-height:1.6; font-size:13px; }}
.chart {{ background:var(--paper); padding:16px; border-radius:6px; }}
svg {{ display:block; width:100%; height:auto; }}
.note {{ margin:12px 0 0; font-size:13px; line-height:1.6; }}
strong {{ font-weight:600; }}
details {{ border-top:1px solid var(--rule); padding:16px 0; font-size:12px;
line-height:1.65; color:var(--muted); }}
summary {{ cursor:pointer; color:var(--ink); font-size:13px; }}
li {{ margin-bottom:12px; }}
code {{ overflow-wrap:anywhere; font-family:Consolas,monospace; font-size:11px; }}
ul {{ padding-left:18px; }}
.hash {{ color:#66746c; }}
footer {{ font-size:12px; color:var(--muted); padding:8px 0 16px; line-height:1.6; }}
@media(max-width:500px) {{ h1 {{ font-size:26px; }} h2 {{ font-size:21px; }}
.chart {{ padding:16px; overflow-x:auto; }} svg {{ min-width:560px; }} }}
</style></head><body><main>
<p class="eyebrow">ContextVoice / frozen evidence / 12 October 2026</p>
<h1>Context quality shapes identifier recovery.</h1>
<p class="intro">On the same 171 synthetic coding clips, conservative aliases recover
<strong>22.2% of exact targets with production context</strong>. Target-selected
stand-in context reaches 55.1%. Independently recognized phones add no text changes
in either view. These are frozen TTS diagnostics, separate from human audio benchmarks.</p>
<section><span class="number">01 / EXACT SPELLING</span>
<h2>A context mismatch changes the headline.</h2>
<p class="caption">171 common successful held-out clips · 234 targets in every denominator
· unhinted Whisper large-v3-turbo</p>
<div class="chart">{charts[0]}</div>
<p class="note">Stand-in inventories are capped at 100 terms per repo (actual 26 or 100);
production inventories contain 500. Production covers <strong>140/234 targets</strong>;
the 94 absent targets remain in the score. Nine exposed pilot overlaps are excluded.</p></section>
<section><span class="number">02 / QUALITY TRADEOFF</span>
<h2>Less word error, with some new false terms.</h2>
<p class="caption">Micro WER uses the same 1,603 reference words. New false terms count
distinct terms per clip, paired to raw ASR within each matching dataset inventory.</p>
<div class="chart">{charts[1]}</div>
<p class="note">Final false-term totals: stand-in <strong>18 = 8 inherited + 10 new</strong>;
production <strong>85 = 81 inherited + 4 new</strong>. The two inventories differ;
their raw false-term totals are not a treatment comparison. Aliases and phones
are identical in all 171 clips in each view.</p></section>
<section><span class="number">03 / LATENCY DIAGNOSTIC</span>
<h2>Retaining a model reduces cached-request p95.</h2>
<p class="caption">12 cached-context DEV Pipeline requests per configuration · CUDA
· eight TTS voices · 4.864–5.120 second clips · plain fusion, hints and phones off</p>
<div class="chart">{charts[2]}</div>
<p class="note"><strong>This is not complete production HTTP.</strong> Context preparation
and retained-session startup are outside these request times. Including each request’s
own preparation gives retained p95 <strong>2,859 ms Whisper / 2,729 ms Parakeet</strong>.
Session model loads are <strong>9,243 / 15,916 ms</strong>, separate from requests.
Different code revisions and host contention prevent a controlled speedup claim;
12 samples do not establish population tail latency or joint release acceptance.</p></section>
<details><summary>Source fingerprints and protocol</summary>
<p>Scored data SHA256: <code>{dataset_digest}</code>. Reproduce using
<code>python scripts/report_visuals.py --verify-sources</code>. No fresh inference was run.</p>
<p>{html.escape(data["protocol"]["quality"])}</p>
<p>{html.escape(data["protocol"]["scoring"])}</p>
<p>{html.escape(data["protocol"]["latency"])}</p><ul>{provenance}</ul></details>
<footer>Offline extraction · two independent audit checks · $0 cost · no external assets.
Deterministic SVG report graphics; no confidence intervals or publication-quality claim.</footer>
</main></body></html>"""
    (output / "report-visuals.html").write_text(document, encoding="utf-8")


INK, MUTED, GREEN, STANDIN, RULE = "#24332d", "#58655e", "#28654b", "#82917b", "#d7ded7"


def text(x, y, label, *, size=14, color=INK, weight=400, anchor="start"):
    return (
        f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
        f'font-weight="{weight}" text-anchor="{anchor}">{html.escape(str(label))}</text>'
    )


def line(x1, y1, x2, y2, *, color=RULE, dash=""):
    return (
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
        f'stroke="{color}" stroke-dasharray="{dash}"/>'
    )


def rect(x, y, width, height, color):
    return f'<rect x="{x}" y="{y}" width="{width:.3f}" height="{height}" fill="{color}" rx="2"/>'


def svg(body, height, title, description, data):
    meta = data
    identity = hashlib.sha256(title.encode()).hexdigest()[:12]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 {height}" '
        f'role="img" aria-labelledby="title-{identity} desc-{identity}" '
        'font-family="Segoe UI,Arial,sans-serif">'
        f'<title id="title-{identity}">{html.escape(title)}</title>'
        f'<desc id="desc-{identity}">{html.escape(description)}</desc>'
        f"<metadata>{html.escape(json.dumps(meta, sort_keys=True))}</metadata>"
        + "".join(body)
        + "</svg>"
    )


def recall_svg(data):
    body = [text(0, 18, "Exact target recall (%)", size=13, color=MUTED)]
    start, width = 0, 590
    views = data["views"]
    rows = [
        ("Raw ASR · both views", views["standin"]["variants"]["plain"], INK),
        ("Stand-in context · aliases = phones", views["standin"]["variants"]["aliases"], STANDIN),
        (
            "Production context · aliases = phones",
            views["production"]["variants"]["aliases"],
            GREEN,
        ),
    ]
    for y, (label, result, color) in zip((56, 131, 206), rows, strict=True):
        hits, total = result["target_hits"], result["target_count"]
        body += [
            text(start, y, label, size=15),
            rect(start, y + 11, width, 21, "#e8ece3"),
            rect(start, y + 11, width * hits / total, 21, color),
            text(678, y + 28, f"{hits / total:.1%}", size=18, weight=600, anchor="end"),
            text(678, y + 48, f"{hits}/{total}", size=12, color=MUTED, anchor="end"),
        ]
    for p in (0, 25, 50, 75, 100):
        body.append(
            text(
                start + width * p / 100,
                285,
                str(p),
                size=12,
                color=MUTED,
                anchor="middle" if p else "start",
            )
        )
    body += [
        line(0, 303, 680, 303),
        text(
            0,
            329,
            "0 / 171 phone-dependent text changes in each context view",
            color=GREEN,
            weight=600,
        ),
    ]
    return svg(
        body,
        343,
        "Full171 exact-term recall",
        "Raw ASR 22/234; stand-in aliases and "
        "phones 129/234; production aliases and phones 52/234. Frozen synthetic TTS.",
        data,
    )


def tradeoff_svg(data):
    body = [
        rect(0, 4, 12, 12, INK),
        text(20, 15, "Raw ASR", size=12),
        rect(130, 4, 12, 12, GREEN),
        text(150, 15, "Aliases = phones", size=12),
        text(0, 54, "Word error rate (%) · lower is better", size=13, color=MUTED),
        text(490, 54, "NEW false terms", size=13, color=MUTED),
    ]
    for y, name, label in ((89, "standin", "Stand-in"), (226, "production", "Production")):
        variants = data["views"][name]["variants"]
        plain, aliases = variants["plain"], variants["aliases"]
        body.append(text(0, y, label, size=16, weight=600))
        for dy, result, color in ((23, plain, INK), (64, aliases, GREEN)):
            fraction = result["word_errors"] / result["reference_words"]
            body += [
                rect(0, y + dy, 310 * fraction / 0.6, 17, color),
                text(330, y + dy + 14, f"{fraction:.2%}", size=15, weight=600),
                text(330, y + dy + 31, f"{result['word_errors']}/1603", size=11, color=MUTED),
                rect(490, y + dy, 115 * result["new_false_terms"] / 10, 17, color),
                text(638, y + dy + 14, str(result["new_false_terms"]), size=16, weight=600),
            ]
        body.append(
            text(
                490,
                y + 112,
                f"{aliases['new_false_terms']} terms · {aliases['new_false_terms'] / 171:.3f}/clip",
                size=12,
                color=MUTED,
            )
        )
    body += [
        text(0, 382, "WER axis: 0–60%", size=12, color=MUTED),
        text(490, 382, "New-term axis: 0–10", size=12, color=MUTED),
    ]
    return svg(
        body,
        397,
        "Matched WER and new false-term tradeoff",
        "Stand-in WER815/1603 "
        "to636/1603, ten new false terms; production WER815/1603 to765/1603, four new "
        "false terms. Compare within matching inventories only.",
        data,
    )


def latency_svg(data):
    body = [
        rect(0, 4, 12, 12, INK),
        text(20, 15, "Per-clip load / release", size=12),
        rect(205, 4, 12, 12, GREEN),
        text(225, 15, "Retained diagnostic session", size=12),
        text(0, 51, "Cached request p95 (ms) · n = 12 each", size=13, color=MUTED),
    ]
    start, width = 125, 425
    threshold = start + width * 1500 / 10000
    body += [
        line(threshold, 68, threshold, 283, color="#9ba897", dash="4 4"),
        text(threshold + 5, 74, "1,500", size=11, color=MUTED),
    ]
    for y, engine, label in ((106, "whisper", "Whisper"), (207, "parakeet", "Parakeet")):
        body.append(text(0, y + 8, label, size=16, weight=600))
        for dy, lifetime, color in ((0, "app", INK), (38, "session", GREEN)):
            result = next(
                r for r in data["latency"] if r["engine"] == engine and r["lifetime"] == lifetime
            )
            body += [
                rect(start, y + dy - 8, width * result["p95_ms"] / 10000, 23, color),
                text(
                    672, y + dy + 10, f"{result['p95_ms']:,.0f}", size=18, weight=600, anchor="end"
                ),
            ]
    for value in (0, 5000, 10000):
        body.append(
            text(
                start + width * value / 10000,
                308,
                f"{value:,}",
                size=12,
                color=MUTED,
                anchor="middle",
            )
        )
    body += [
        line(0, 326, 680, 326),
        text(
            0,
            351,
            "Preparation + session startup excluded · Pipeline, not production HTTP",
            size=13,
            weight=600,
        ),
    ]
    return svg(
        body,
        365,
        "Cached Pipeline latency diagnostic",
        "Whisper per-clip p95 4466ms "
        "versus retained1035ms; Parakeet8529ms versus898ms; n12 each. Context preparation "
        "and session startup excluded. Not complete production HTTP.",
        data,
    )


if __name__ == "__main__":
    main()
