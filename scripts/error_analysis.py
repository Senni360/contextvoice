"""Offline, read-only descriptive analysis of recorded ContextVoice outputs.

No engine/client imports. TEST exports contain aggregates only. Source bytes are
snapshotted on D: so an unfinished producer can advance without changing evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from contextvoice.eval.metrics import contains_term, false_context_terms, score_text
from contextvoice.types import ContextBundle, Term

RUNS = Path("D:/contextvoice-data/runs")
OUT = RUNS / "error-analysis"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def lexical_parts(term: str) -> list[str]:
    term = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", term)
    term = re.sub(r"([A-Z])([A-Z][a-z])", r"\1 \2", term)
    return re.findall(r"[^\W_]+", term.lower())


def error_kind(text: str, term: str) -> str:
    if contains_term(text, term):
        return "exact"
    if contains_term(text.casefold(), term.casefold()):
        return "case_only"
    if any(unicodedata.category(c).startswith("S") for c in term):
        return "lexical_or_missing"
    # Separate token boundaries prevent useState matching 'abuse state'.
    parts = lexical_parts(term)
    if parts and re.search(
        r"(?<!\w)" + r"[\W_]*".join(map(re.escape, parts)) + r"(?!\w)",
        text.casefold(),
    ):
        return "orthography"
    return "lexical_or_missing"


@dataclass(frozen=True)
class Record:
    id: str
    split: str
    reference: str
    targets: tuple[str, ...]
    context: tuple[str, ...]
    base: str | None
    output: str
    audio_hash: str | None = None
    context_hash: str | None = None
    candidates: tuple[str, ...] | None = None


def summarize(records: list[Record]) -> dict:
    if len({r.split for r in records}) > 1:
        raise ValueError("DEV and TEST must have separate denominators")
    seen = set()
    counts = Counter()
    kinds = Counter()
    recovery = Counter()
    new_false_kinds = Counter()
    misses = Counter()
    for r in records:
        if r.id in seen:
            raise ValueError(f"duplicate record in one method: {r.id}")
        seen.add(r.id)
        m = score_text(r.reference, r.output, r.targets, r.context)
        before = (
            set(false_context_terms(r.reference, r.base, r.context))
            if r.base is not None
            else set()
        )
        after = set(m.false_terms)
        if r.base is not None:
            new_false_kinds.update(error_kind(r.reference, t) for t in after - before)
        counts.update(
            rows=1,
            targets=m.target_count,
            hits=m.target_hits,
            false_terms=len(after),
            preexisting_retained=len(before & after),
            new_false_terms=len(after - before) if r.base is not None else 0,
            removed_false_terms=len(before - after),
            base_audited_rows=int(r.base is not None),
            base_false_terms=len(before),
            word_errors=m.word_errors,
            reference_words=m.reference_words,
            changed=int(r.base is not None and r.base != r.output),
            negative_rows=int(not r.targets),
            negative_new_insertion_rows=int(
                r.base is not None and not r.targets and bool(after - before)
            ),
            audio_hash_rows=int(bool(r.audio_hash)),
            context_hash_rows=int(bool(r.context_hash)),
            false_case_only_reference=sum(error_kind(r.reference, t) == "case_only" for t in after),
        )
        for term in dict.fromkeys(r.targets):
            kind = error_kind(r.output, term)
            kinds[kind] += 1
            if r.base is not None and kind == "exact" and not contains_term(r.base, term):
                recovery[error_kind(r.base, term)] += 1
            if kind != "exact":
                counts["misses"] += 1
                counts["misses_absent_context"] += term not in r.context
                if r.candidates is not None:
                    counts["candidate_audited_misses"] += 1
                    counts["candidate_absent_misses"] += term not in r.candidates
                # No TEST term names/IDs/strings leave the aggregate function.
                if r.split == "dev":
                    misses[term] += 1
        counts["targets_absent_context"] += sum(t not in r.context for t in r.targets)
    return {
        **dict(counts),
        "target_error_kinds": dict(kinds),
        "new_exact_hits_by_base_error": dict(recovery),
        "new_false_term_reference_kinds": dict(new_false_kinds),
        "dev_common_misses": misses.most_common(8),
    }


def match_records(left: Record, right: Record, *, context_change: bool = False) -> None:
    """Reject accidental backend/subset joins; callers also pin artifact settings."""
    if (left.id, left.reference, left.targets, left.audio_hash) != (
        right.id,
        right.reference,
        right.targets,
        right.audio_hash,
    ):
        raise ValueError("record/audio/reference identity mismatch")
    if not left.audio_hash:
        raise ValueError("matched contrast requires an audio hash")
    if not context_change and (left.context, left.context_hash) != (
        right.context,
        right.context_hash,
    ):
        raise ValueError("context identity mismatch")


class Evidence:
    def __init__(self, output: Path):
        self.output = output
        self.sources = {}
        self.groups = defaultdict(list)
        self.notes = []
        self.contrasts = []
        self.metadata = {}
        self.loaded = {}

    def read(self, path: Path):
        if str(path) in self.loaded:
            return self.loaded[str(path)]
        data = path.read_bytes()
        sha = digest(data)
        snapshot = self.output / "sources" / (sha + path.suffix)
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        if not snapshot.exists():
            snapshot.write_bytes(data)
        self.sources[str(path)] = {"sha256": sha, "bytes": len(data), "snapshot": str(snapshot)}
        raw = data.decode("utf-8-sig")
        value = (
            [json.loads(s) for s in raw.splitlines() if s.strip()]
            if (path.suffix == ".jsonl")
            else json.loads(raw)
        )
        self.loaded[str(path)] = value
        return value

    def verified(self, path: Path, expected: str | None):
        value = self.read(path)
        if expected and self.sources[str(path)]["sha256"] != expected:
            raise ValueError(f"source hash mismatch: {path}")
        return value

    def add(self, artifact: str, method: str, record: Record):
        self.groups[(artifact, record.split, method)].append(record)

    def contrast(
        self,
        artifact: str,
        name: str,
        left: list[Record],
        right: list[Record],
        *,
        context_change: bool = False,
    ):
        a, b = {r.id: r for r in left}, {r.id: r for r in right}
        common = a.keys() & b.keys()
        for key in common:
            match_records(a[key], b[key], context_change=context_change)
        self.contrasts.append(
            {
                "artifact": artifact,
                "contrast": name,
                "matched_rows": len(common),
                "left_only": len(a.keys() - b.keys()),
                "right_only": len(b.keys() - a.keys()),
                "changed_outputs": sum(a[k].output != b[k].output for k in common),
                "intentional_context_change": context_change,
            }
        )


def baseline(e: Evidence):
    root = RUNS / "baselines-real"
    for p in sorted(root.glob("*/*--*.jsonl")):
        report_path = p.parent / "report.json"
        if not report_path.exists():
            e.notes.append(f"Skipped unattested baseline {p}")
            continue
        report = e.read(report_path)
        label = "baselines-real/" + p.parent.name + "/" + p.stem.split("--")[0]
        e.metadata[label] = {
            "status": report.get("status"),
            "metadata": report.get("metadata"),
            "selection": report.get("plan", {}).get("selection"),
            "row_counts": e.metadata.get(label, {}).get("row_counts", {}),
        }
        dataset = p.stem.split("--")[0]
        entry = next(x for x in report["plan"]["datasets"] if x["dataset"] == dataset)
        manifest_path = Path(entry["manifest"])
        e.verified(manifest_path, entry["manifest_sha256"])
        contexts = {}
        recorded = e.read(p)
        e.metadata[label]["row_counts"][p.stem.split("--")[1]] = {
            "attempted": len(recorded),
            "succeeded": sum(r.get("status") == "ok" for r in recorded),
            "expected": entry["selected_count"],
            "failed": sum(r.get("status") != "ok" for r in recorded),
        }
        for r in recorded:
            if r.get("status") != "ok":
                e.notes.append(f"Failed baseline row excluded from success denominator: {p.name}")
                continue
            cid = r["context_id"]
            if cid not in contexts:
                cp = manifest_path.parent / "contexts" / (cid + ".json")
                ctx = e.read(cp)
                bundle = ContextBundle(
                    terms=[Term(**t) for t in ctx.get("terms", [])],
                    snippets=ctx.get("snippets", []),
                    summary=ctx.get("summary", ""),
                )
                sha = digest(
                    json.dumps(asdict(bundle), sort_keys=True, ensure_ascii=False).encode()
                )
                contexts[cid] = (tuple(t.text for t in bundle.terms), sha)
            terms, sha = contexts[cid]
            if r.get("context_sha256") and r["context_sha256"] != sha:
                raise ValueError(f"baseline context hash mismatch {label}")
            if "context_terms" in r and tuple(r["context_terms"]) != terms:
                raise ValueError(f"baseline context inventory mismatch {label}")
            e.add(
                label,
                r["variant"],
                Record(
                    r["id"],
                    r["split"],
                    r["reference"],
                    tuple(r["target_terms"]),
                    terms,
                    None
                    if r["variant"] == "hints"
                    else (r.get("base_transcript", {}).get("text", r["hypothesis"])),
                    r["hypothesis"],
                    r.get("audio_sha256"),
                    r.get("context_sha256"),
                ),
            )
    # Hinting changes the ASR itself; its base_transcript is not unhinted ASR.
    for (label, split, method), rows in list(e.groups.items()):
        if method != "hints":
            continue
        plain = {r.id: r for r in e.groups[(label, split, "plain")]}
        matched = []
        for r in rows:
            if r.id in plain:
                match_records(r, plain[r.id])
                r = Record(**{**r.__dict__, "base": plain[r.id].output})
            matched.append(r)
        e.groups[(label, split, method)] = matched
        e.contrast(label, "plain vs hints", list(plain.values()), matched)
    for (label, split, method), rows in list(e.groups.items()):
        if label.endswith("/synth-coding-production") and method == "plain":
            standin = label.removesuffix("-production")
            e.contrast(
                label,
                "standin vs production inventory, plain outputs",
                rows,
                e.groups[(standin, split, method)],
                context_change=True,
            )


def decoder(e: Evidence):
    root = RUNS / "decoder-real"
    names = [
        "pilot-phone-dev-final",
        "pilot-phone-test-final",
        "controls-context-test-final",
        "controls-phone-dev-canonical",
        "controls-phone-test-canonical",
        "trie-dev",
        "trie-test",
    ]
    for name in names:
        p = root / (name + ".json")
        if not p.exists():
            e.notes.append(f"Pending {p}")
            continue
        d = e.read(p)
        label = "decoder-real/" + name
        e.metadata[label] = {k: v for k, v in d.items() if k not in {"rows", "summary"}}
        if d.get("manifest_sha256"):
            manifest = {r["id"]: r for r in e.verified(Path(d["manifest"]), d["manifest_sha256"])}
            e.metadata[label]["context_hash_scope"] = (
                "derived recorded term inventory; original full-context byte hash unavailable"
            )
        if d.get("frozen_sha256"):
            e.verified(Path(d["frozen"]), d["frozen_sha256"])
        for r in d["rows"]:
            if d.get("manifest_sha256"):
                ref = manifest[r["id"]]
                if (ref["text"], ref["target_terms"]) != (r["reference"], r["target_terms"]):
                    raise ValueError("decoder manifest/reference mismatch")
                cp = Path(d["manifest"]).parent / "contexts" / (ref["context_id"] + ".json")
                ctx = e.read(cp)
                if [t["text"] for t in ctx["terms"]] != r["context_terms"]:
                    raise ValueError("decoder context inventory mismatch")
            phone = r.get("phone_provenance", {})
            if phone.get("status") == "recognized":
                e.verified(Path(phone["path"]), phone["sha256"])
            base_key = "strength_0.0" if name.startswith("trie") else "baseline"
            base = r[base_key]["text"]
            candidates = tuple(
                c["text"] for span in r.get("phone_candidates", []) for c in span["candidates"]
            )
            for method, value in r.items():
                if not isinstance(value, dict) or "text" not in value:
                    continue
                status = value.get("status", "ok")
                if status.startswith(("error", "failed")):
                    e.notes.append(f"Failed decoder output excluded: {label}/{method}")
                    continue
                e.add(
                    label,
                    method,
                    Record(
                        r["id"],
                        r.get("split", d["split"]),
                        r["reference"],
                        tuple(r["target_terms"]),
                        tuple(r["context_terms"]),
                        base,
                        value["text"],
                        r.get("audio_sha256"),
                        digest(json.dumps(r["context_terms"]).encode()),
                        candidates
                        if method.startswith("phone")
                        and method != "phone_default"
                        and r.get("phone_provenance", {}).get("status") == "recognized"
                        else None,
                    ),
                )
        if not name.startswith("trie"):
            split = d["split"]
            for left, right in [
                ("context_exact", "phone_only"),
                ("context_llm", "phone_llm"),
                ("baseline", "phone_default"),
                ("baseline", "reversed_phone_control"),
            ]:
                e.contrast(
                    label,
                    left + " vs " + right,
                    e.groups[(label, split, left)],
                    e.groups[(label, split, right)],
                )


def manifest_records(e: Evidence, pilot: bool):
    root = (
        RUNS
        / "baselines-real"
        / "freeze-wave1"
        / ("synth-coding-pilot" if pilot else "../freeze-controls/coding-controls-project")
    )
    return {r["id"]: r for r in e.read(root / "manifest.jsonl")}, root


def fusion(e: Evidence):
    root = RUNS / "fusion-calibration"
    for name in [
        "controls-dev-v2",
        "controls-test-frozen",
        "paired-test-frozen",
        "review40-frozen",
        "pilot-phones-frozen-ablation",
    ]:
        p = root / (name + ".json")
        if not p.exists():
            e.notes.append(f"Pending {p}")
            continue
        d = e.read(p)
        label = "fusion-calibration/" + name
        e.metadata[label] = {
            k: d.get(k)
            for k in [
                "phase",
                "independence",
                "config",
                "frozen_sha256",
                "provenance",
                "recognized_phone_records",
                "recognized_phones_with_asr_timing",
            ]
        }
        manifest, data_root = manifest_records(e, name.startswith("pilot"))
        e.verified(data_root / "manifest.jsonl", d["manifest_sha256"])
        for source in d["provenance"]["sources"]:
            e.verified(Path(source["snapshot"]), source["sha256"])
        contexts = {}
        for method, field in [
            ("guarded_fusion", "predictions"),
            ("no_phones", "no_phone_predictions"),
        ]:
            for row in d.get(field, []):
                ref = manifest[row["id"]]
                cid = ref["context_id"]
                if cid not in contexts:
                    cp = data_root / "contexts" / (cid + ".json")
                    ctx = e.verified(cp, d["context_sha256"][cid])
                    contexts[cid] = (
                        tuple(t["text"] for t in ctx["terms"]),
                        e.sources[str(cp)]["sha256"],
                    )
                terms, ctx_hash = contexts[cid]
                if row.get("phone_cache_sha256"):
                    e.verified(
                        root / (name + ".phones") / (row["id"] + ".json"), row["phone_cache_sha256"]
                    )
                r = Record(
                    row["id"],
                    row["split"],
                    ref["text"],
                    tuple(ref["target_terms"]),
                    terms,
                    row["asr"],
                    row["text"],
                    row.get("audio_sha256"),
                    ctx_hash,
                )
                # A changed/frozen manifest or context must not silently rescore old outputs.
                measured = score_text(r.reference, r.output, r.targets, r.context).to_dict()
                for key in [
                    "target_hits",
                    "target_count",
                    "term_fa",
                    "word_errors",
                    "reference_words",
                ]:
                    if measured[key] != row["metrics"][key]:
                        raise ValueError(f"fusion metric/input mismatch {name}/{key}")
                e.add(label, method, r)
                if method == "guarded_fusion":
                    e.add(label, "baseline", Record(**{**r.__dict__, "output": r.base}))
        for split in {r["split"] for r in d["predictions"]}:
            if d.get("no_phone_predictions"):
                e.contrast(
                    label,
                    "recognized phones vs no phones",
                    e.groups[(label, split, "guarded_fusion")],
                    e.groups[(label, split, "no_phones")],
                )


def resolver(e: Evidence):
    root = RUNS / "resolver-controls" / "v3"
    for split in ["dev", "test"]:
        p = root / (split + "-report.json")
        if not p.exists():
            e.notes.append(f"Pending {p}")
            continue
        d = e.read(p)
        label = "resolver-controls/v3/" + split
        e.metadata[label] = {k: v for k, v in d.items() if k not in {"summary", "selected_ids"}}
        manifest_path = next(Path(k) for k in d["source_hashes"] if k.endswith("manifest.jsonl"))
        manifest = {
            r["id"]: r for r in e.verified(manifest_path, d["source_hashes"][str(manifest_path)])
        }
        cp = manifest_path.parent / "contexts" / "project.json"
        ctx = e.verified(cp, d["source_hashes"][str(cp)])
        terms = tuple(t["text"] for t in ctx["terms"])
        rows = e.verified(Path(d["rows_path"]), d["rows_sha256"])
        for row in rows:
            ref = manifest[row["id"]]
            r = Record(
                row["id"],
                split,
                ref["text"],
                tuple(ref["target_terms"]),
                terms,
                row["base"],
                row["hypothesis"],
                row["audio_sha256"],
                e.sources[str(cp)]["sha256"],
            )
            m = score_text(r.reference, r.output, r.targets, r.context).to_dict()
            if m != row["metrics"]:
                raise ValueError("resolver scoring source mismatch")
            e.add(label, row["method"], r)


def supplemental(e: Evidence):
    p = RUNS / "context-ablation" / "production-snapshot" / "snapshot.json"
    if p.exists():
        d = e.read(p)
        e.metadata["production_context_coverage"] = {
            k: d[k]
            for k in [
                "coverage",
                "holdout_policy",
                "source_manifest_sha256",
                "collector_options",
                "implementation_hashes",
                "interpretation",
            ]
        }
    p = RUNS / "baselines-real/holdout-wave2/synth-coding/holdout-policy.json"
    policy = e.read(p)
    if policy["selected_count"] != 171 or policy["excluded_overlap_count"] != 9:
        raise ValueError("frozen holdout policy changed")
    e.metadata["holdout_policy"] = {k: v for k, v in policy.items() if not isinstance(v, list)}
    # Performance is audited separately: settings here cannot be joined to CT2/trie runs.
    root = Path("D:/runs/performance-release")
    for p in sorted(root.glob("*.json")):
        d = e.read(p)
        meta = {k: v for k, v in d.items() if k not in {"records", "rows"}}
        if p.name == "dev-selection.json":
            meta = {k: v for k, v in meta.items() if k not in {"clips", "selected"}}
        grouped = defaultdict(list)
        for r in d.get("records", []):
            grouped[(r.get("context_mode"), r.get("phase"))].append(r)
        meta["record_groups"] = [
            {
                "context_mode": mode,
                "phase": phase,
                "rows": len(rows),
                "hits": sum(r.get("quality", {}).get("target_hits", 0) for r in rows),
                "targets": sum(r.get("quality", {}).get("target_count", 0) for r in rows),
                "false_terms": sum(r.get("quality", {}).get("term_fa", 0) for r in rows),
            }
            for (mode, phase), rows in grouped.items()
        ]
        e.metadata["performance-release/" + p.name] = meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(OUT.resolve()):
        raise ValueError(
            "all generated artifacts must stay under D:/contextvoice-data/runs/error-analysis"
        )
    output.mkdir(parents=True, exist_ok=True)
    e = Evidence(output)
    baseline(e)
    decoder(e)
    fusion(e)
    resolver(e)
    supplemental(e)
    groups = [
        {"artifact": a, "split": s, "method": m, **summarize(rows)}
        for (a, s, m), rows in sorted(e.groups.items())
        if rows
    ]
    result = {
        "created_at": datetime.now(UTC).isoformat(),
        "spend_usd": 0,
        "policy": "Pilot ALL exploratory; TEST descriptive only; no inference or selection",
        "sources": e.sources,
        "metadata": e.metadata,
        "groups": groups,
        "contrasts": e.contrasts,
        "notes": sorted(set(e.notes)),
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = [
        "artifact\tsplit\tmethod\tN\thits/targets\tfalse(new,retained)\tcase/orthographic/lexical misses"
    ]
    for g in groups:
        k = g["target_error_kinds"]
        lines.append(
            f"{g['artifact']}\t{g['split']}\t{g['method']}\t{g['rows']}\t"
            f"{g.get('hits', 0)}/{g.get('targets', 0)}\t{g.get('false_terms', 0)}"
            f"({g.get('new_false_terms', 0)},{g.get('preexisting_retained', 0)})\t"
            f"{k.get('case_only', 0)}/{k.get('orthography', 0)}/{k.get('lexical_or_missing', 0)}"
        )
    (output / "denominators.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # DEV-only record details support examples without exporting TEST examples to workers.
    dev = [
        {"artifact": a, "method": m, **r.__dict__}
        for (a, s, m), rows in sorted(e.groups.items())
        if s == "dev"
        for r in rows
    ]
    (output / "dev-records.json").write_text(json.dumps(dev, indent=2), encoding="utf-8")
    print(json.dumps({"groups": len(groups), "sources": len(e.sources), "output": str(output)}))


if __name__ == "__main__":
    main()
