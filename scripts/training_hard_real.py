"""Inspect, fit/freeze, then separately score cached hard-human Whisper rows."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

from contextvoice.training import DecisionModel
from contextvoice.fusion import fuse_no_phones
from contextvoice.training.data import make_examples
from contextvoice.training.hard_real import (
    fit_hard, load_hard_rows, replay, require_heldout, snapshot_inputs, support,
)


def write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def proposal_builder(mode: str, generator_freeze: dict | None = None):
    if mode == "fusion":
        return fuse_no_phones
    if not generator_freeze or not generator_freeze.get("frozen_before_test"):
        raise ValueError("repair proposals require the worker's frozen generator/defaults")
    if mode == "code":
        from contextvoice.fusion.code_suggestions import CodeSuggestionConfig, suggest
        code_root = Path(__file__).resolve().parents[1]
        for name, expected in generator_freeze["source_sha256"].items():
            actual = hashlib.sha256((code_root / name).read_text(encoding="utf-8").encode()).hexdigest()
            if actual != expected:
                raise ValueError(f"code generator/dependency differs from frozen source: {name}")
        return partial(suggest, config=CodeSuggestionConfig(**generator_freeze["config"]))
    import contextvoice.fusion.suggestions as module
    from contextvoice.fusion.suggestions import SuggestionConfig, suggest
    source_hash = hashlib.sha256(Path(module.__file__).read_text(encoding="utf-8").encode()).hexdigest()
    if source_hash != generator_freeze["generator_sha256"]:
        raise ValueError("repair generator differs from frozen worker source")
    if generator_freeze.get("source_commit"):
        blob_path = generator_freeze["source_git_path"]
        blob = subprocess.run(["git", "show", f"{generator_freeze['source_commit']}:{blob_path}"],
            cwd=Path(__file__).resolve().parents[1], check=True, capture_output=True).stdout
        if hashlib.sha256(blob.replace(b"\r\n", b"\n")).hexdigest() != source_hash:
            raise ValueError("imported generator differs from frozen committed Git blob")
    return partial(suggest, config=SuggestionConfig(**generator_freeze["config"]))


def publication(marker: Path, output: Path) -> tuple[list[Path], dict]:
    data = marker.read_bytes()
    value = json.loads(data)
    balanced = value.get("schema") == "contextvoice.hard_human.source_split.v1"
    if value.get("status") != "ready" or not (value.get("real_human_audio") or balanced):
        raise ValueError("READY must describe published real human speech")
    manifest = Path(value["manifest"])
    manifest_data = manifest.read_bytes()
    manifest_hash = hashlib.sha256(manifest_data).hexdigest()
    if value.get("manifest_sha256", manifest_hash) != manifest_hash:
        raise ValueError("READY manifest hash changed")
    output.mkdir(parents=True, exist_ok=False)
    (output / "READY.json").write_bytes(data)
    (output / "manifest.jsonl").write_bytes(manifest_data)
    fa_data = Path(value["fa_inventory"]).read_bytes()
    (output / "fa-inventory.jsonl").write_bytes(fa_data)
    domains = {}
    for domain, field in (("technical", "technical_lexical_manifest"),
                          ("public_names", "public_names_lexical_manifest")):
        if value.get(field):
            domain_data = Path(value[field]).read_bytes()
            (output / f"{domain}-lexical-manifest.jsonl").write_bytes(domain_data)
            domains[domain] = {"ids": sorted(json.loads(s)["id"] for s in
                               domain_data.decode("utf-8-sig").splitlines() if s.strip()),
                               "sha256": hashlib.sha256(domain_data).hexdigest()}
    return [Path(value["hypotheses"])], {
        "marker_sha256": hashlib.sha256(data).hexdigest(),
        "manifest_sha256": manifest_hash,
        "fa_inventory_sha256": hashlib.sha256(fa_data).hexdigest(),
        "manifest_snapshot": str(output / "manifest.jsonl"),
        "fa_inventory_snapshot": str(output / "fa-inventory.jsonl"),
        "published": value,
        "lexical_domains": domains,
    }


def check_publication(rows, value):
    if not value:
        return
    manifest = {r["id"]: r for r in (json.loads(s) for s in
                Path(value["manifest_snapshot"]).read_text(encoding="utf-8-sig").splitlines())}
    inventory = {r["id"]: r["context_terms"] for r in (json.loads(s) for s in
                 Path(value["fa_inventory_snapshot"]).read_text(encoding="utf-8-sig").splitlines())}
    for u in rows:
        if u.row.get("supplemental_raw_control"):
            continue  # No publication quota for additional cached DEV controls.
        # Published hypotheses retain full pool rows and the publication ID.
        published_id = u.row.get("publication_id", u.row["id"])
        item = manifest[published_id]
        if (item["text"], item["target_terms"], item["source"], item["speaker"], item["split"]) != (
            u.row["text"], u.row["target_terms"], u.row["source"], u.speaker, u.row["split"]):
            raise ValueError("hypothesis metadata differs from published manifest")
        if inventory[published_id] != [t.text for t in u.context.terms]:
            raise ValueError("FA inventory differs from full frozen context")
        for domain, record in value.get("lexical_domains", {}).items():
            if published_id in record["ids"]:
                u.row["evaluation_domain"] = domain


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "fit", "score"))
    parser.add_argument("--predictions", type=Path, nargs="+")
    parser.add_argument("--ready", type=Path, help="Screened immutable publication marker")
    parser.add_argument("--proposals", choices=("fusion", "repair", "code"), default="fusion")
    parser.add_argument("--generator-freeze", type=Path, help="Repair worker frozen generator/defaults")
    parser.add_argument("--prior-test-manifest", type=Path,
                        help="Previously observed TEST controls; IDs only, no fitting/scoring")
    parser.add_argument("--training-controls", type=Path, nargs="+",
                        help="Augment screened DEV with frozen raw negative controls only")
    parser.add_argument("--output", type=Path, required=True, help="New immutable output directory")
    parser.add_argument("--run", type=Path, help="Previously frozen hard-real run (score only)")
    args = parser.parse_args()
    start = time.perf_counter()
    if args.action == "score":
        if (not args.run or args.predictions or args.ready or args.generator_freeze
                or args.prior_test_manifest or args.training_controls):
            parser.error("score requires --run and reuses its frozen inputs")
        freeze_path = args.run / "FREEZE.json"
        freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
        code_root = Path(__file__).resolve().parents[1]
        for name, expected in freeze["code_sha256"].items():
            if hashlib.sha256((code_root / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"frozen inference/experiment code changed: {name}")
        model_path = args.run / "model.json"
        if hashlib.sha256(model_path.read_bytes()).hexdigest() != freeze["model_sha256"]:
            raise ValueError("frozen artifact changed before TEST scoring")
        model = DecisionModel.load(model_path)
        builder = proposal_builder(freeze["proposals"], freeze.get("generator_freeze"))
        rows, loaded = load_hard_rows(freeze["inputs"], split="test")
        check_publication(rows, freeze.get("publication"))
        published_record = (freeze.get("publication") or {}).get("published", {})
        allowed = published_record.get("speaker_overlap_ids", [])
        require_heldout(rows, model.metadata["dev_identities"], allowed_speaker_overlap=allowed)
        if not rows:
            raise ValueError("no eligible TEST rows; no score published")
        args.output.mkdir(parents=True, exist_ok=False)
        report = {"scope": "frozen TEST matched replay; no fit/tuning", "inputs": freeze["inputs"],
                  "freeze_sha256": hashlib.sha256(freeze_path.read_bytes()).hexdigest(),
                  "model_sha256": freeze["model_sha256"], "loaded": loaded,
                  "publication": freeze.get("publication"), "proposals": freeze["proposals"],
                  **replay(rows, model, proposal_builder=builder)}
        prior = set(freeze.get("prior_test_ids", []))
        seen = [u for u in rows if u.row["publication_id"] in prior]
        later = [u for u in rows if u.row["publication_id"] not in prior]
        report["prior_safety_regression"] = replay(seen, model, proposal_builder=builder) if seen else None
        report["later_unseen_rows"] = replay(later, model, proposal_builder=builder) if later else None
        report["test_scope"] = "prior controls are NONBLIND safety regression; later lexical rows scored separately"
        if published_record.get("schema") == "contextvoice.hard_human.source_split.v1":
            report["test_scope"] = "source-disjoint balanced REPLAY, all known sources; not unseen blind"
        report["allowed_speaker_overlap_ids"] = allowed
    else:
        if bool(args.predictions) == bool(args.ready) or args.run:
            parser.error("inspect/fit require exactly one of --predictions or --ready, without --run")
        args.output.mkdir(parents=True, exist_ok=False)
        generator_freeze = None
        if args.proposals in {"repair", "code"}:
            if not args.generator_freeze:
                parser.error("--proposals repair requires --generator-freeze")
            generator_data = args.generator_freeze.read_bytes()
            generator_freeze = json.loads(generator_data)
            (args.output / "repair-generator-freeze.json").write_bytes(generator_data)
        elif args.generator_freeze:
            parser.error("--generator-freeze is for repair proposals only")
        prior_ids = []
        if args.prior_test_manifest:
            prior_data = args.prior_test_manifest.read_bytes()
            (args.output / "prior-test-manifest.jsonl").write_bytes(prior_data)
            prior_ids = sorted(json.loads(s)["id"] for s in prior_data.decode("utf-8-sig").splitlines()
                               if s.strip() and json.loads(s).get("split") == "test")
        published = None
        if args.ready:
            args.predictions, published = publication(args.ready, args.output / "publication")
        builder = proposal_builder(args.proposals, generator_freeze)
        inputs = snapshot_inputs(args.predictions, args.output / "inputs")
        if args.training_controls:
            if not args.ready:
                parser.error("--training-controls requires a screened --ready publication")
            controls = snapshot_inputs(args.training_controls, args.output / "control-inputs")
            source_roles = {}
            for line in Path(published["manifest_snapshot"]).read_text(encoding="utf-8-sig").splitlines():
                row = json.loads(line)
                if row["split"] == "dev":
                    source_roles.setdefault(row.get("source_group") or row["source"], set()).add(row["speaker"])
            source_roles = {source: sorted(speakers) for source, speakers in source_roles.items()}
            inputs.extend({**item, "controls_only": True, "dev_source_roles": source_roles,
                           "balanced_source_ids": published["published"].get("assignment"),
                           "require_zero_wer": bool(published["published"].get("negative_control_policy"))}
                          for item in controls)
        rows, loaded = load_hard_rows(inputs, split="dev")
        check_publication(rows, published)
        examples = make_examples(rows, proposal_builder=builder)
        report = {"inputs": inputs, "loaded": loaded, "support": support(rows, examples),
                  "publication": published, "proposals": args.proposals,
                  "generator_freeze": generator_freeze}
        write(args.output / "OPPORTUNITIES.json", report)  # concrete support before fitting
        if args.action == "fit":
            model, fitted = fit_hard(rows, proposal_builder=builder)
            model.metadata["inputs"] = inputs
            model.metadata["proposals"] = args.proposals
            model.metadata["generator_freeze"] = generator_freeze
            model.save(args.output / "model.json")
            model_sha = hashlib.sha256((args.output / "model.json").read_bytes()).hexdigest()
            code_root = Path(__file__).resolve().parents[1]
            files = [*sorted((code_root / "src/contextvoice/training").glob("*.py")),
                     *sorted((code_root / "src/contextvoice/fusion").glob("*.py")),
                     *sorted((code_root / "src/contextvoice/phonetics").glob("*.py")),
                     code_root / "src/contextvoice/eval/metrics.py", code_root / "src/contextvoice/types.py",
                     Path(__file__).resolve()]
            freeze = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "inputs": inputs,
                      "model_sha256": model_sha, "threshold": model.threshold,
                      "fit_performed": fitted["fit_performed"],
                      "publication": published, "proposals": args.proposals,
                      "generator_freeze": generator_freeze,
                      "prior_test_ids": prior_ids,
                      "dev_identities": model.metadata["dev_identities"],
                      "code_sha256": {str(p.relative_to(code_root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in files},
                      "policy": "artifact fixed before TEST scoring; no TEST tuning"}
            write(args.output / "FREEZE.json", freeze)
            report.update(fit=fitted, model_sha256=model_sha,
                          dev_replay=replay(rows, model, proposal_builder=builder))
            screened = [u for u in rows if not u.row.get("supplemental_raw_control")]
            report["screened_publication_dev"] = replay(screened, model, proposal_builder=builder)
    report.update(wall_seconds=time.perf_counter()-start,
                  resources={"llm_spend_usd": 0, "gpu_used": False, "new_dependencies": []})
    write(args.output / "report.json", report)
    print(json.dumps({"report": str(args.output / "report.json"),
                      "wall_seconds": report["wall_seconds"],
                      "support": {k: v for k, v in report.get("support", {}).items()
                                  if k not in ("clips", "audio_sha256", "sources", "speakers")},
                      "fit_performed": report.get("fit", {}).get("fit_performed")}))


if __name__ == "__main__":
    main()
