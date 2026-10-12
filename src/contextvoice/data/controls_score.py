"""Score complete paired predictions against a fixed term inventory in every ablation."""

from collections import Counter, defaultdict
from pathlib import Path

from contextvoice.eval.manifest import load_manifest, strict_json
from contextvoice.eval.metrics import score_text

from .controls_corpus import ABLATIONS, TERM_DEFS


def score_predictions(
    root: Path, predictions: Path, *, split: str | None = None, condition: str | None = None
) -> dict:
    """Consume JSONL {id, ablation, hypothesis}; reject incomplete or duplicate pairs.

    Both empty-context and contextual output use the *same* project-term inventory:
    shared eval TermFA alone otherwise gives empty contexts zero false alarms by construction.
    No model is invoked. The caller must supply actual decoding outputs.
    """
    root = Path(root)
    dataset = load_manifest(root / "manifest.jsonl")
    metadata = [
        strict_json(line)
        for line in (root / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if len({r["id"] for r in metadata}) != len(metadata):
        raise ValueError("duplicate metadata IDs")
    by_id = {r["id"]: r for r in metadata}
    if set(by_id) != {u.id for u in dataset}:
        raise ValueError("metadata/manifest ID mismatch")
    allowed_ids = {u.id for u in dataset}
    hypotheses = {}
    for line in Path(predictions).read_text(encoding="utf-8").splitlines():
        row = strict_json(line)
        if not isinstance(row, dict) or row.keys() != {"id", "ablation", "hypothesis"}:
            raise ValueError("prediction requires exactly id/ablation/hypothesis")
        if not all(isinstance(row[k], str) for k in row):
            raise ValueError("prediction fields must be strings")
        key = (row["id"], row["ablation"])
        if key in hypotheses:
            raise ValueError("duplicate prediction pair")
        if row["id"] not in allowed_ids or row["ablation"] not in ABLATIONS:
            raise ValueError("unknown prediction ID or ablation")
        hypotheses[key] = row["hypothesis"]
    if condition not in (None, "clean", "noise"):
        raise ValueError("condition must be clean, noise, or None")
    selected = [
        u
        for u in dataset
        if (split is None or u.split == split)
        and (condition is None or by_id[u.id]["condition"] == condition)
    ]
    if not selected:
        raise ValueError("no selected utterances")
    missing = [(u.id, a) for u in selected for a in ABLATIONS if (u.id, a) not in hypotheses]
    if missing:
        raise ValueError(f"incomplete paired predictions: {len(missing)} missing")
    rows = []
    # Union also detects unrelated garden terms hallucinated into any output.
    inventory = [t[0] for t in TERM_DEFS] + ["Lavender", "Marigold", "Azalea", "Juniper"]
    for utterance in selected:
        meta = by_id[utterance.id]
        for ablation in ABLATIONS:
            text = hypotheses[(utterance.id, ablation)]
            metric = score_text(utterance.text, text, utterance.target_terms, inventory)
            rows.append(
                {
                    "id": utterance.id,
                    "ablation": ablation,
                    "group_id": meta["group_id"],
                    "family": meta["family"],
                    "split": utterance.split,
                    "category": meta["category"],
                    "condition": meta["condition"],
                    "hypothesis": text,
                    "metrics": metric.to_dict(),
                }
            )

    def aggregate(entries):
        negatives = [r for r in entries if r["category"] != "positive"]
        metrics = [r["metrics"] for r in entries]
        targets = sum(m["target_count"] for m in metrics)
        words = sum(m["reference_words"] for m in metrics)
        return {
            "clips": len(entries),
            "negative_clips": len(negatives),
            "negative_fa_count": sum(r["metrics"]["term_fa"] for r in negatives),
            "negative_fa_per_clip": (
                sum(r["metrics"]["term_fa"] for r in negatives) / len(negatives)
            )
            if negatives
            else None,
            "negative_any_insertion_rate": (
                sum(r["metrics"]["term_fa"] > 0 for r in negatives) / len(negatives)
            )
            if negatives
            else None,
            "target_count": targets,
            "term_acc": sum(m["target_hits"] for m in metrics) / targets if targets else None,
            "wer": sum(m["word_errors"] for m in metrics) / max(1, words),
            "false_terms": dict(Counter(t for m in metrics for t in m["false_terms"])),
        }

    aggregates = {a: aggregate([r for r in rows if r["ablation"] == a]) for a in ABLATIONS}
    strata = defaultdict(list)
    for row in rows:
        strata[(row["ablation"], row["split"], row["category"], row["condition"])].append(row)
    metrics_by_pair = {(r["id"], r["ablation"]): r["metrics"] for r in rows}
    deltas = {}
    for ablation in ABLATIONS[1:]:
        negative_deltas, groups = [], defaultdict(list)
        for u in selected:
            if by_id[u.id]["category"] == "positive":
                continue
            delta = (
                metrics_by_pair[(u.id, ablation)]["term_fa"]
                - metrics_by_pair[(u.id, "none")]["term_fa"]
            )
            negative_deltas.append(delta)
            groups[by_id[u.id]["group_id"]].append(delta)
        deltas[ablation] = {
            "negative_clip_pairs": len(negative_deltas),
            "distinct_utterance_groups": len(groups),
            "mean_fa_delta_vs_none": (sum(negative_deltas) / len(negative_deltas))
            if negative_deltas
            else None,
            "groups": {k: sum(v) / len(v) for k, v in groups.items()},
        }
    return {
        "kind": "paired-control-predictions",
        "manifest_sha256": dataset.sha256,
        "prediction_sha256": __import__("hashlib")
        .sha256(Path(predictions).read_bytes())
        .hexdigest(),
        "split": split,
        "condition": condition,
        "measurement": "supplied predictions, fixed inventory across ablations",
        "term_inventory": inventory,
        "summary": aggregates,
        "paired_deltas": deltas,
        "strata": [
            {"ablation": k[0], "split": k[1], "category": k[2], "condition": k[3], **aggregate(v)}
            for k, v in sorted(strata.items())
        ],
        "utterances": rows,
    }
