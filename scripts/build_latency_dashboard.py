"""Aggregate public latency measurements into docs/analytics/latency.{html,md}."""

from __future__ import annotations

import json
import re
import statistics
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
DATA = Path(r"D:\contextvoice-data")
COORD = DATA / "sprint3-coordination"
RUNS = DATA / "runs"
PRIVATE_INDEX = DATA / "analytics" / "latency" / "index.json"
OUT_MD = REPO / "docs" / "analytics" / "latency.md"
OUT_HTML = REPO / "docs" / "analytics" / "latency.html"

STAGES = [
    "capture_end",
    "encode",
    "upload",
    "asr",
    "context",
    "correction",
    "paste",
]

TARGET_MS = 1500


def pctl(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * q
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def iter_jsonl(path: Path):
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def git_s3_latency_commits(limit: int = 12) -> list[dict[str, str]]:
    cmd = [
        "git",
        "-C",
        str(Path(r"C:\Users\senni\contextvoice")),
        "log",
        "--oneline",
        "--grep=latency",
        "-i",
        f"-{limit}",
        "--branches=w/s3-*",
    ]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError:
        return []
    rows = []
    for line in out.splitlines():
        if not line.strip():
            continue
        sha, _, subject = line.partition(" ")
        rows.append({"sha": sha, "subject": subject})
    return rows


@dataclass
class PathRow:
    id: str
    label: str
    kind: str  # measured_e2e | measured_component | replay_estimate
    boundary: str
    n: int | None
    e2e_p50_ms: float | None
    e2e_p95_ms: float | None
    stages_p50_ms: dict[str, float | None] = field(default_factory=dict)
    source: str = ""
    notes: str = ""


def coord_paths() -> list[PathRow]:
    rows: list[PathRow] = []

    vstream = load_json(COORD / "s3-v-stream.json") or {}
    m = (vstream.get("measured") or {}).get("overall") or {}
    rows.append(
        PathRow(
            id="local-whisper-stream",
            label="Local Whisper streaming (paced replay)",
            kind="measured_component",
            boundary="Stop → returned local text (no correction, no composer)",
            n=m.get("attempted"),
            e2e_p50_ms=m.get("stop_to_returned_text_ms_p50"),
            e2e_p95_ms=m.get("stop_to_returned_text_ms_p95"),
            stages_p50_ms={
                "capture_end": 0,
                "encode": 0,
                "upload": 0,
                "asr": m.get("stop_to_returned_text_ms_p50"),
                "context": 0,
                "correction": 0,
                "paste": 0,
            },
            source="sprint3-coordination/s3-v-stream.json",
            notes=f"Pre-stop commit frac p50 {m.get('committed_before_stop_fraction_p50')}; startup excluded.",
        )
    )

    cloud = load_json(COORD / "s3-cloud-stream.json") or {}
    om = (cloud.get("measurements") or {}).get("overall") or {}
    rows.append(
        PathRow(
            id="cloud-scribe-chunks",
            label="Cloud Scribe overlapping chunks (paced replay)",
            kind="measured_component",
            boundary="Last audio sample → backend text",
            n=om.get("attempted"),
            e2e_p50_ms=om.get("stop_to_backend_text_ms_p50"),
            e2e_p95_ms=om.get("stop_to_backend_text_ms_p95"),
            stages_p50_ms={
                "capture_end": om.get("capture_max_lag_ms"),
                "encode": None,
                "upload": None,
                "asr": om.get("stop_to_backend_text_ms_p50"),
                "context": 0,
                "correction": 0,
                "paste": 0,
            },
            source="sprint3-coordination/s3-cloud-stream.json",
            notes="Incremental ASR during speech; stop wall is tail finalize + last chunk RTT.",
        )
    )

    prod = load_json(COORD / "s3-product.json") or {}
    ld = (prod.get("measurements") or {}).get("local_dev") or {}
    rows.append(
        PathRow(
            id="product-local-dev",
            label="Product pipeline local DEV (paced saved audio)",
            kind="measured_e2e",
            boundary=ld.get("boundary", "Stop → editable DOM"),
            n=ld.get("successful"),
            e2e_p50_ms=ld.get("p50_ms"),
            e2e_p95_ms=ld.get("p95_ms"),
            stages_p50_ms={
                "capture_end": 0,
                "encode": None,
                "upload": None,
                "asr": None,
                "context": None,
                "correction": None,
                "paste": None,
            },
            source="sprint3-coordination/s3-product.json",
            notes=f"Startup {ld.get('startup_ms')} ms measured separately.",
        )
    )

    vfast = load_json(COORD / "s3-v-fast.json") or {}
    dev = ((vfast.get("cloud_extension") or {}).get("dev_summary") or {}).get("overall") or {}
    rows.append(
        PathRow(
            id="cloud-gated-correction",
            label="Scribe chunks + gated incremental correction (DEV)",
            kind="measured_component",
            boundary="Stop → returned corrected text (no browser paste)",
            n=dev.get("n"),
            e2e_p50_ms=dev.get("successful_stop_p50_ms"),
            e2e_p95_ms=dev.get("successful_stop_p95_ms"),
            stages_p50_ms={
                "capture_end": 0,
                "encode": 0,
                "upload": None,
                "asr": None,
                "context": None,
                "correction": dev.get("final_correction_p50_ms"),
                "paste": 0,
            },
            source="sprint3-coordination/s3-v-fast.json",
            notes=f"Final correction p50 {dev.get('final_correction_p50_ms')} ms; pre-stop commit n {dev.get('pre_stop_commit_n')}.",
        )
    )

    paced = load_json(RUNS / "s3-v-fast" / "paced-real-dev-warm-01" / "summary.json") or {}
    rows.append(
        PathRow(
            id="incremental-correction-only",
            label="Incremental resolver on paced real audio (warm)",
            kind="measured_component",
            boundary="Stop → returned text (streaming + correction)",
            n=paced.get("n"),
            e2e_p50_ms=paced.get("successful_stop_returned_p50_ms"),
            e2e_p95_ms=paced.get("successful_stop_returned_p95_ms"),
            stages_p50_ms={s: None for s in STAGES},
            source="runs/s3-v-fast/paced-real-dev-warm-01/summary.json",
            notes=paced.get("scope", ""),
        )
    )

    wintent = load_json(COORD / "s3-w-intent.json") or {}
    for model, stats in ((wintent.get("measurements") or {}).get("test_agent_component_ms") or {}).items():
        if not stats or stats.get("p50") is None:
            continue
        rows.append(
            PathRow(
                id=f"agent-render-{model}",
                label=f"Agent-mode render call ({model}, shared-U pilot TEST)",
                kind="measured_component",
                boundary="Cloud agent identifier pass (not Stop→editable)",
                n=stats.get("n"),
                e2e_p50_ms=float(stats["p50"]),
                e2e_p95_ms=float(stats["p95"]) if stats.get("p95") is not None else None,
                stages_p50_ms={"correction": float(stats["p50"])},
                source="sprint3-coordination/s3-w-intent.json",
                notes="Stacks after ASR; agent mode only.",
            )
        )

    acoustic = load_json(COORD / "s3-acoustic.json") or {}
    warm = (acoustic.get("measurements") or {}).get("warm_real") or {}
    rows.append(
        PathRow(
            id="acoustic-verify",
            label="Acoustic proposal verify (warm real batch)",
            kind="measured_component",
            boundary="Proposal scoring component only",
            n=warm.get("measured_batches"),
            e2e_p50_ms=warm.get("measured_component_p50_ms"),
            e2e_p95_ms=warm.get("measured_component_p95_ms"),
            stages_p50_ms={
                "capture_end": 0,
                "encode": None,
                "upload": 0,
                "asr": warm.get("forced_score_p50_ms"),
                "context": 0,
                "correction": warm.get("measured_component_p50_ms"),
                "paste": 0,
            },
            source="sprint3-coordination/s3-acoustic.json",
            notes="Not on Stop→editable path; stacks after ASR proposals.",
        )
    )

    # Sprint 1–2 documented baselines (seconds in docs → ms)
    rows.extend(
        [
            PathRow(
                id="warm-local-asr-http",
                label="Warm local Whisper HTTP (balanced TECH, sprint 2)",
                kind="measured_component",
                boundary="HTTP ASR request wall",
                n=None,
                e2e_p50_ms=427,
                e2e_p95_ms=589,
                stages_p50_ms={"asr": 427, "upload": None, "encode": None},
                source="docs/REPORT2.md",
                notes="Replay warm service; not Stop→editable.",
            ),
            PathRow(
                id="hybrid-serial-estimate",
                label="Hybrid saved-local + cloud (hard-clip serial replay estimate)",
                kind="replay_estimate",
                boundary="Estimated serial local then cloud",
                n=6,
                e2e_p50_ms=3170,
                e2e_p95_ms=30750,
                stages_p50_ms={
                    "asr": 4890,
                    "upload": None,
                    "correction": None,
                    "context": 5290,
                },
                source="docs/HYBRID2.md",
                notes="Completed-call wall p50 12.05 s; hard-clip replay p50 3.17 s.",
            ),
            PathRow(
                id="sol-resolver-text",
                label="Sol generative resolver (text, sprint 2 balanced)",
                kind="measured_component",
                boundary="Client resolver wall",
                n=None,
                e2e_p50_ms=3000,
                e2e_p95_ms=None,
                stages_p50_ms={"correction": 3000},
                source="docs/REPORT2.md",
                notes="~3.0 s latency cited for Sol; stacks on ASR.",
            ),
            PathRow(
                id="flash-resolver-text",
                label="Gemini Flash spans resolver (fresh TEST)",
                kind="measured_component",
                boundary="Client resolver wall",
                n=45,
                e2e_p50_ms=2200,
                e2e_p95_ms=None,
                stages_p50_ms={"correction": 2200},
                source="docs/REPORT2.md",
                notes="161/237 terms at ~2.2 s; text-only step.",
            ),
            PathRow(
                id="gemini-lite-asr",
                label="Gemini 3.1 Lite ASR (fresh TEST HTTP)",
                kind="measured_component",
                boundary="Cloud ASR client wall",
                n=219,
                e2e_p50_ms=1567,
                e2e_p95_ms=2083,
                stages_p50_ms={"upload": None, "asr": 1311, "encode": None},
                source="docs/REPORT2.md",
                notes="HTTP p50 1311 ms; total client 1567 ms.",
            ),
            PathRow(
                id="t3-mic-browser-warm",
                label="T3 mic fork browser (warm single sample)",
                kind="measured_e2e",
                boundary="Browser Stop → editable composer",
                n=1,
                e2e_p50_ms=1008,
                e2e_p95_ms=1448.5,
                stages_p50_ms={},
                source="docs/T3_MIC.md",
                notes="One warm success 1008 ms; earlier sample 1448.5 ms.",
            ),
            PathRow(
                id="audio-llm-gemini",
                label="One-shot Gemini audio ASR (balanced client)",
                kind="measured_component",
                boundary="Cloud audio LLM client wall",
                n=None,
                e2e_p50_ms=2143,
                e2e_p95_ms=10434,
                stages_p50_ms={"upload": None, "asr": 2143},
                source="docs/REPORT2.md",
                notes="Balanced warm client p50 2.143 s.",
            ),
        ]
    )

    return rows


def enrich_from_runs(rows: list[PathRow]) -> None:
    # Product cloud TEST Stop→editable from records
    cloud_ms = [
        r["stop_editable_ms"]
        for r in iter_jsonl(RUNS / "s3-product" / "real-test-cloud-chunks-v2" / "records.jsonl")
        if r.get("stop_editable_ms")
    ]
    if cloud_ms:
        sample = next(iter_jsonl(RUNS / "s3-product" / "real-test-cloud-chunks-v2" / "records.jsonl"), {})
        enc = (sample.get("asr_metadata") or {}).get("encoding_ms")
        srv = sample.get("server_ms")
        rows.append(
            PathRow(
                id="product-cloud-test",
                label="Product cloud chunks TEST console (paced)",
                kind="measured_e2e",
                boundary=sample.get("boundary", "Stop → editable DOM"),
                n=len(cloud_ms),
                e2e_p50_ms=pctl(cloud_ms, 0.5),
                e2e_p95_ms=pctl(cloud_ms, 0.95),
                stages_p50_ms={
                    "capture_end": 0,
                    "encode": enc,
                    "upload": max(0, (srv or 0) - (enc or 0)) if srv and enc else None,
                    "asr": sample.get("stop_text_ms"),
                    "context": 0,
                    "correction": (sample.get("stream_metrics") or {}).get("correction_ms"),
                    "paste": max(0, (sample.get("stop_editable_ms") or 0) - (sample.get("stop_text_ms") or 0))
                    if sample.get("stop_editable_ms") and sample.get("stop_text_ms")
                    else None,
                },
                source="runs/s3-product/real-test-cloud-chunks-v2/records.jsonl",
                notes="Per-clip stage breakdown from first record; aggregate p50/p95 over cohort.",
            )
        )

    # Batch cloud ASR upload→text (u-eval)
    by_arm: dict[str, list[float]] = {}
    for rec in iter_jsonl(RUNS / "s3-u-eval" / "records.jsonl"):
        v = rec.get("client_latency_ms")
        if v is None:
            continue
        by_arm.setdefault(rec.get("arm", "?"), []).append(float(v))
    for arm, vals in sorted(by_arm.items(), key=lambda kv: pctl(kv[1], 0.5) or 1e9)[:4]:
        rows.append(
            PathRow(
                id=f"batch-asr-{arm.replace('/', '-')}",
                label=f"Batch cloud ASR ({arm})",
                kind="measured_component",
                boundary="Encode + upload + ASR → text (batch)",
                n=len(vals),
                e2e_p50_ms=pctl(vals, 0.5),
                e2e_p95_ms=pctl(vals, 0.95),
                stages_p50_ms={"encode": None, "upload": None, "asr": pctl(vals, 0.5)},
                source="runs/s3-u-eval/records.jsonl",
                notes="Not Stop→editable; dev sweep n=16 per arm.",
            )
        )

    # V-fast text correction micro-benchmarks (public fixtures)
    vf = load_json(COORD / "s3-v-fast.json") or {}
    cmp_ = vf.get("real_dev_fast_comparison") or {}
    for model, line in [("Lite", cmp_.get("Lite")), ("Groq", cmp_.get("Groq")), ("Cerebras", cmp_.get("Cerebras"))]:
        if not line:
            continue
        m = re.search(r"tail(\d+)ms", line.replace(" ", ""))
        batch_m = re.search(r"batch(\d+)ms", line.replace(" ", ""))
        tail = float(m.group(1)) if m else None
        batch = float(batch_m.group(1)) if batch_m else None
        rows.append(
            PathRow(
                id=f"correction-{model.lower()}",
                label=f"Incremental correction tail ({model}, saved Scribe ASR)",
                kind="measured_component",
                boundary="New stable suffix → corrected text",
                n=16,
                e2e_p50_ms=tail or batch,
                e2e_p95_ms=None,
                stages_p50_ms={"correction": tail or batch},
                source="sprint3-coordination/s3-v-fast.json",
                notes=line,
            )
        )


def savings_opportunities(rows: list[PathRow]) -> list[dict[str, Any]]:
    """Top latency savings with rough ms estimates."""
    return [
        {
            "title": "Skip cloud correction when no prior context",
            "ms": 2170,
            "evidence": "V-fast cloud-gated DEV: no-prior p50 1239 ms vs prior-context p50 3407 ms.",
        },
        {
            "title": "Use fast pinned correction (Groq/Cerebras) vs Gemini Lite",
            "ms": 830,
            "evidence": "Public fixture tail p50 ~587–596 ms vs Lite tail ~1429 ms.",
        },
        {
            "title": "Stream local Whisper during speech (tail-only at Stop)",
            "ms": 600,
            "evidence": "Local streaming stop p50 643 ms vs product local E2E p50 1254 ms (different boundaries, overlapping work).",
        },
        {
            "title": "Prewarm model owner before Stop measurements",
            "ms": 23000,
            "evidence": "V-stream cold failures; warm startup 23.7 s excluded from stop stats but blocks first clip.",
        },
        {
            "title": "Prefer AssemblyAI batch vs slow Gemini raw on same clips",
            "ms": 18000,
            "evidence": "U-eval dev p50 ~897 ms (assemblyai) vs ~19 s (gemini-3.1-flash-lite raw).",
        },
    ]


def realistic_target_paths(rows: list[PathRow]) -> list[str]:
    hits = []
    for r in rows:
        if r.e2e_p50_ms is None:
            continue
        if r.kind == "measured_e2e" and r.e2e_p50_ms <= TARGET_MS:
            hits.append(f"{r.label} (p50 {r.e2e_p50_ms:.0f} ms, n={r.n})")
        if r.id == "local-whisper-stream":
            hits.append(
                "Local streaming + minimal paste, no correction: component p50 643 ms; E2E not fully measured yet."
            )
        if r.id == "product-local-dev" and r.e2e_p50_ms <= TARGET_MS * 1.1:
            hits.append(
                f"Product local paced Stop→editable p50 {r.e2e_p50_ms:.0f} ms — nearest measured E2E; needs physical mic confirm."
            )
    return hits


def write_md(rows: list[PathRow], generated: str, commits: list[dict[str, str]]) -> None:
    lines = [
        "# Latency analytics (agent: latency)",
        "",
        f"Generated UTC: {generated}",
        "",
        "## Question",
        "Can ContextVoice reach **Stop → editable text ≤ 1.5 s p50** on real dictation paths?",
        "",
        "## Method",
        "Aggregate sprint 1–3 public artifacts: `D:/contextvoice-data/runs`, "
        "`sprint3-coordination/*.json`, and `docs/REPORT*.md`, `HYBRID2.md`, `T3_MIC.md`. "
        "Distinguish **measured E2E**, **measured component**, and **replay estimates**. "
        "Rebuild: `python scripts/build_latency_dashboard.py`.",
        "",
        "## Headline numbers (p50 ms unless noted)",
        "",
        "| Path | Kind | n | p50 | p95 | Boundary |",
        "|---|---|--:|--:|--:|---|",
    ]
    for r in sorted(rows, key=lambda x: x.e2e_p50_ms or 1e12):
        p50 = f"{r.e2e_p50_ms:.0f}" if r.e2e_p50_ms is not None else "—"
        p95 = f"{r.e2e_p95_ms:.0f}" if r.e2e_p95_ms is not None else "—"
        lines.append(
            f"| {r.label} | {r.kind} | {r.n or '—'} | {p50} | {p95} | {r.boundary} |"
        )
    lines.extend(["", "## Top 5 savings (estimated)", ""])
    for i, s in enumerate(savings_opportunities(rows), 1):
        lines.append(f"{i}. **{s['title']}** — ~{s['ms']} ms. {s['evidence']}")
    lines.extend(["", "## Paths that can realistically hit ≤ 1.5 s", ""])
    for h in realistic_target_paths(rows):
        lines.append(f"- {h}")
    lines.extend(["", "## Recent w/s3-* latency commits", ""])
    for c in commits[:8]:
        lines.append(f"- `{c['sha']}` {c['subject']}")
    lines.extend(
        [
            "",
            "## Product meaning",
            "Streaming local ASR already meets the stop tail budget in replay, but integrated "
            "Stop→editable is still ~1.25–2.5 s on paced product paths once HTTP + DOM are included. "
            "Full-quality cloud correction remains >2 s p50.",
            "",
            "## Next steps",
            "Finish physical mic Stop→editable on warmed local streaming; keep correction off the hot path "
            "for no-context utterances; publish stage fields on all u-eval rows.",
            "",
        ]
    )
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines)
    if len(text.splitlines()) > 120:
        text = "\n".join(text.splitlines()[:118] + ["", "_(truncated; see latency.html for full table.)_"])
    OUT_MD.write_text(text, encoding="utf-8")


def write_html(rows: list[PathRow], generated: str, commits: list[dict[str, str]]) -> None:
    savings = savings_opportunities(rows)
    target_hits = realistic_target_paths(rows)

    def bar(row: PathRow) -> str:
        total = row.e2e_p50_ms or 1
        parts = []
        cum = 0.0
        colors = {
            "capture_end": "#94a3b8",
            "encode": "#64748b",
            "upload": "#475569",
            "asr": "#2563eb",
            "context": "#7c3aed",
            "correction": "#db2777",
            "paste": "#059669",
        }
        known = {k: v for k, v in row.stages_p50_ms.items() if v is not None and v > 0}
        if not known:
            w = min(100, (total / 4000) * 100)
            parts.append(
                f'<div class="seg unknown" style="width:{w:.1f}%" title="total p50 {total:.0f} ms"></div>'
            )
        else:
            stage_sum = sum(known.values()) or total
            scale = total / stage_sum if stage_sum else 1
            for st in STAGES:
                v = known.get(st)
                if not v:
                    continue
                vw = (v * scale / total) * min(100, (total / 4000) * 100)
                parts.append(
                    f'<div class="seg" style="width:{max(vw,0.5):.1f}%;background:{colors[st]}" '
                    f'title="{st}: {v*scale:.0f} ms"></div>'
                )
        mark = ""
        if row.e2e_p50_ms and row.e2e_p50_ms <= TARGET_MS:
            mark = '<span class="ok">≤1.5s</span>'
        elif row.kind == "replay_estimate":
            mark = '<span class="est">estimate</span>'
        return (
            f'<tr><td>{row.label}<div class="sub">{row.boundary}</div></td>'
            f'<td>{row.kind.replace("_", " ")}</td><td>{row.n or "—"}</td>'
            f'<td><div class="bar">{"".join(parts)}</div>'
            f'<div class="val">{row.e2e_p50_ms:.0f} ms p50 {mark}</div></td>'
            f'<td class="src">{row.source}</td></tr>'
        )

    commit_li = "".join(f"<li><code>{c['sha']}</code> {c['subject']}</li>" for c in commits[:10])
    save_li = "".join(
        f"<li><strong>{s['title']}</strong> (~{s['ms']} ms)<br><span class='sub'>{s['evidence']}</span></li>"
        for s in savings
    )
    hit_li = "".join(f"<li>{h}</li>" for h in target_hits)

    rows_sorted = sorted(rows, key=lambda r: r.e2e_p50_ms or 1e12)
    body_rows = "".join(bar(r) for r in rows_sorted)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>ContextVoice latency waterfall</title>
<style>
:root {{ font-family: system-ui, Segoe UI, sans-serif; background:#0f172a; color:#e2e8f0; }}
body {{ margin: 1.5rem; max-width: 1200px; }}
h1 {{ font-size: 1.35rem; margin-bottom: .25rem; }}
.meta {{ color:#94a3b8; font-size:.9rem; margin-bottom:1rem; }}
.grid {{ display:grid; grid-template-columns: 1fr 1fr; gap:1rem; margin:1rem 0; }}
@media (max-width:900px) {{ .grid {{ grid-template-columns:1fr; }} }}
.card {{ background:#1e293b; border-radius:8px; padding:1rem; }}
table {{ width:100%; border-collapse:collapse; font-size:.85rem; }}
th, td {{ border-bottom:1px solid #334155; padding:.45rem .35rem; vertical-align:top; }}
th {{ text-align:left; color:#cbd5e1; }}
.bar {{ height:14px; background:#334155; border-radius:4px; overflow:hidden; display:flex; }}
.seg {{ height:100%; }}
.seg.unknown {{ background:#64748b; }}
.val {{ font-size:.75rem; color:#cbd5e1; margin-top:.2rem; }}
.sub {{ font-size:.72rem; color:#94a3b8; }}
.src {{ font-size:.7rem; color:#64748b; max-width:14rem; word-break:break-all; }}
.legend span {{ display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:4px; }}
.ok {{ color:#4ade80; margin-left:.35rem; }}
.est {{ color:#fbbf24; margin-left:.35rem; }}
.target {{ border-left:3px solid #f87171; padding-left:.5rem; margin:.5rem 0; }}
ul {{ padding-left:1.1rem; }}
</style>
</head>
<body>
<h1>Stop → editable latency waterfall</h1>
<p class="meta">Generated {generated} · target p50 ≤ {TARGET_MS} ms · agent latency / w/s3-an-latency</p>
<p class="target">Solid bars: measured p50 where available. Hatched/single block: total p50 without per-stage split. Orange “estimate”: replay/modelled serial bounds from HYBRID2.</p>
<div class="legend card">
<strong>Stages</strong>
<span style="background:#94a3b8"></span>capture
<span style="background:#64748b"></span>encode
<span style="background:#475569"></span>upload
<span style="background:#2563eb"></span>ASR
<span style="background:#7c3aed"></span>context
<span style="background:#db2777"></span>correction
<span style="background:#059669"></span>paste/DOM
</div>
<div class="grid">
<div class="card"><h2>Top 5 savings</h2><ol>{save_li}</ol></div>
<div class="card"><h2>≤ 1.5 s realism</h2><ul>{hit_li}</ul></div>
</div>
<table>
<thead><tr><th>Pipeline path</th><th>Measurement</th><th>n</th><th>p50 waterfall</th><th>Source</th></tr></thead>
<tbody>{body_rows}</tbody>
</table>
<div class="card" style="margin-top:1rem"><h2>Recent w/s3-* latency commits</h2><ul>{commit_li}</ul></div>
</body></html>"""
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")


def main() -> None:
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = coord_paths()
    enrich_from_runs(rows)
    commits = git_s3_latency_commits()
    PRIVATE_INDEX.parent.mkdir(parents=True, exist_ok=True)
    PRIVATE_INDEX.write_text(
        json.dumps({"generated": generated, "path_count": len(rows), "commits": commits}, indent=2),
        encoding="utf-8",
    )
    write_md(rows, generated, commits)
    write_html(rows, generated, commits)
    print(f"Wrote {OUT_MD} and {OUT_HTML} ({len(rows)} paths)")


if __name__ == "__main__":
    main()
