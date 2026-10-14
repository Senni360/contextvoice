"""Build a frozen, private evaluation snapshot and leakage-safe lexicon export."""

from __future__ import annotations

import json
import re
import subprocess
from collections import Counter
from pathlib import Path

from .io import digest, file_sha, read_json, read_jsonl, utc_now, write_json, write_jsonl
from .scoring import language_group

DATA = Path("D:/contextvoice-data")
MAIN = DATA / "datasets/user-dictation-s3"
PUBLIC = DATA / "datasets/s2-hard-human-fresh-performance-v1"
PUBLIC_SOURCE = DATA / "datasets/s2-lecture-test-expansion-v1"
SILVER = DATA / "runs/s3-u-eval"
REVIEW = DATA / "user-review"

RESULT_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "Group A saved output, one frozen run per JSONL file",
    "type": "object",
    "required": ["id", "arm", "status", "text", "engine_family", "reference_exclude_families"],
    "properties": {
        "id": {"type": "string", "minLength": 1},
        "arm": {"type": "string", "minLength": 1},
        "status": {"enum": ["ok", "partial", "failed", "skipped", "fallback"]},
        "text": {"type": ["string", "null"]},
        "engine_family": {
            "type": "string",
            "description": "whisper, parakeet, etc.; list upstream label-generating families separately",
        },
        "reference_exclude_families": {"type": "array", "items": {"type": "string"}},
        "protocol_sha256": {"type": "string"},
        "freeze_sha256": {"type": "string"},
        "audio_sha256": {"type": "string"},
        "language_mode": {"type": "string"},
        "english_forced": {"type": "boolean"},
        "latency": {
            "type": "object",
            "required": ["warm", "scope", "device", "warm_ms"],
            "properties": {
                "warm": {"type": "boolean"},
                "warm_ms": {"type": ["number", "null"], "minimum": 0},
                "scope": {
                    "enum": [
                        "local_asr",
                        "decode",
                        "asr_and_decode",
                        "stop_to_text",
                        "stop_to_editable",
                    ]
                },
                "device": {
                    "type": "string",
                    "description": "Use RTX3060 only for actual device measurements",
                },
                "load_ms": {"type": ["number", "null"]},
                "lock_wait_ms": {"type": ["number", "null"]},
            },
        },
    },
    "allOf": [
        {
            "if": {"properties": {"status": {"enum": ["ok", "partial", "fallback"]}}},
            "then": {"properties": {"text": {"type": "string"}}},
        }
    ],
}

RUN_SCHEMA = {
    "required": [
        "protocol_sha256",
        "settings",
        "adaptation_ids",
        "tuning_ids",
        "lexicon_source_ids",
        "adaptation_audio_sha256",
        "lexicon_artifact_sha256",
        "lexicon_sources",
        "engine_family",
    ],
    "freeze_command": "group_a_eval.py freeze --run RUN.json --output FREEZE.json",
    "rule": "Freeze settings and source/adaptation/tuning IDs before test generation. Never update a consumed freeze.",
    "optional": [
        "upstream_families",
        "dev_output_paths",
        "test_started_at_utc",
        "test_outputs",
        "commit_sha",
    ],
}


def git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, check=True, timeout=15
    )
    return result.stdout.decode("utf-8")


def _artifact(path: Path) -> dict:
    return {
        "path": str(path),
        "exists": path.is_file(),
        "sha256": file_sha(path) if path.is_file() else None,
    }


def _index(rows: list[dict]) -> dict[str, dict]:
    out = {str(r["id"]): r for r in rows}
    if len(out) != len(rows):
        raise ValueError("duplicate_inventory_id")
    return out


def review_exclusions(output: Path, review_root: Path = REVIEW) -> tuple[set[str], list[dict]]:
    """Monotonic union: rebuilding a pack never readmits its previous IDs."""
    ledger = output / "review-exclusion-history.json"
    previous = read_json(ledger) if ledger.exists() else {"ids": [], "packs": []}
    ids = set(previous["ids"])
    packs = {r["sha256"]: r for r in previous["packs"]}
    for path in sorted(review_root.rglob("pack*.json")) if review_root.exists() else []:
        value = read_json(path)
        clips = value.get("clips") if isinstance(value, dict) else None
        if not isinstance(clips, list):
            continue
        current = {str(r["id"]) for r in clips}
        ids.update(current)
        sha = file_sha(path)
        packs.setdefault(
            sha, {"path": str(path), "sha256": sha, "ids": sorted(current), "n": len(current)}
        )
    write_json(
        ledger, {"ids": sorted(ids), "packs": list(packs.values()), "updated_at_utc": utc_now()}
    )
    return ids, list(packs.values())


def _forms(text: str) -> list[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    spaced = re.sub(r"([A-Z])([A-Z][a-z])", r"\1 \2", spaced)
    forms = [text, spaced.lower()]
    if re.fullmatch(r"[A-Z]{2,8}", text):
        forms.append(" ".join(text).lower())
    if any(c in text for c in "._/-"):
        named = text
        for char, word in [
            (".", " dot "),
            ("_", " underscore "),
            ("/", " slash "),
            ("-", " dash "),
        ]:
            named = named.replace(char, word)
        forms.append(" ".join(named.lower().split()))
    return list(dict.fromkeys(forms))


def export_lexicon(repo: Path, output: Path) -> tuple[list[dict], list[dict]]:
    # Freeze the committed public vocabulary through git show, never inspect or
    # switch another checkout. Its authorship is public manual developer lists.
    ref = "w/s3-d-vocab"
    commit = git(repo, "rev-parse", ref).strip()
    content = git(repo, "show", f"{commit}:data/lexicon/dev_terms.jsonl")
    public = [json.loads(line) for line in content.splitlines() if line.strip()]
    app_path = DATA / "sprint3-c/appdicts/user_app_lexicon.json"
    app = read_json(app_path) if app_path.exists() else []
    terms = {}
    for source, rows in [
        ("public_manual_developer_vocabulary", public),
        ("copied_explicit_app_dictionary", app),
    ]:
        for row in rows:
            text = row["term"]
            if not isinstance(text, str) or not text.strip() or text != text.strip():
                raise ValueError("invalid_lexicon_term")
            current = terms.setdefault(
                text,
                {"text": text, "spoken_forms": [], "sources": [], "weight": 1.0, "kind": "jargon"},
            )
            authored = (
                row.get("spoken", []) if source == "public_manual_developer_vocabulary" else []
            )
            current["spoken_forms"] = list(
                dict.fromkeys([*current["spoken_forms"], *authored, *_forms(text)])
            )
            current["sources"] = sorted({*current["sources"], source})
    entries = [terms[key] for key in sorted(terms)]
    write_json(
        output / "lexicon.json", {"schema_version": 1, "terms": entries, "reference_derived": False}
    )
    write_json(
        output / "lexicon.context.json",
        {
            "summary": "",
            "snippets": [],
            "terms": [
                {key: value for key, value in row.items() if key != "sources"}
                | {"source": "+".join(row["sources"])}
                for row in entries
            ],
        },
    )
    write_json(output / "lexicon.boost.json", [r["text"] for r in entries])
    sources = [
        {
            "source": ref + ":data/lexicon/dev_terms.jsonl",
            "commit_sha": commit,
            "content_sha256": digest(public),
            "terms": len(public),
            "permitted": True,
            "provenance": "committed public manually authored developer vocabulary; no benchmark reference extraction",
        },
        _artifact(app_path)
        | {
            "terms": len(app),
            "permitted": True,
            "provenance": "explicit copied app dictionary; no transcript labels",
        },
        _artifact(DATA / "sprint3-c/miner/user_vocab.context.json")
        | {
            "permitted": False,
            "reason": "aggregate_all_dictations_no_clip_ids_cannot_exclude_test_or_review",
        },
        _artifact(DATA / "sprint3-c/miner/user_vocab.meta.json")
        | {"permitted": False, "reason": "date_aggregates_do_not_establish_review_id_exclusions"},
        _artifact(DATA / "sprint3-c/miner/misrecognitions.json")
        | {"permitted": False, "reason": "raw_to_app_output_pairs_are_unreviewed_and_unfiltered"},
        _artifact(DATA / "runs/s3-t-lexicon/project-context.json")
        | {"permitted": False, "reason": "current_repo_not_historical_pre_clip_snapshot"},
        {
            "source": "w/s3-t-lexicon",
            "commit_sha": git(repo, "rev-parse", "w/s3-t-lexicon").strip(),
            "permitted": "code_only",
            "reason": "reuse project_lexicon code on strictly prior inputs only",
        },
        {
            "source": "w/s3-c-spoken",
            "commit_sha": git(repo, "rev-parse", "w/s3-c-spoken").strip(),
            "permitted": "deterministic_spelling_code_only",
            "reason": "no reference-derived or global transcript confusion memory",
        },
    ]
    return entries, sources


def build_protocol(repo: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = MAIN / "manifest.jsonl"
    main = read_jsonl(manifest_path)
    main_index = _index(main)
    split_path = MAIN / "split-freeze.json"
    freeze = read_json(split_path)
    for row in main:
        if freeze["date_to_split"].get(row["date"]) != row["split"]:
            raise ValueError("main_date_split_mismatch")
    if set(freeze["ids"]) != set(main_index):
        raise ValueError("main_frozen_id_mismatch")
    review_ids, packs = review_exclusions(output)
    test_ids = {r["id"] for r in main if r["split"] == "test"}
    excluded_audio = {r["audio_sha256"] for r in main if r["id"] in test_ids | review_ids}
    eligible = [
        r
        for r in main
        if r["split"] == "dev"
        and r["id"] not in review_ids
        and r["audio_sha256"] not in excluded_audio
    ]
    lexicon, lexicon_sources = export_lexicon(repo, output)
    static_inventory = [r["text"] for r in lexicon]
    silver_path = SILVER / "silver.jsonl"
    silver = read_jsonl(silver_path) if silver_path.exists() else []
    silver_index = _index(silver)
    # Read copied pre-clip bundles for evaluation inventory; not transcript text.
    cases = []
    for row in main:
        context_path = MAIN / "contexts" / f"{row['context_id']}.json"
        context = read_json(context_path) if context_path.exists() else {"terms": []}
        inventory = list(
            dict.fromkeys([*static_inventory, *(t["text"] for t in context.get("terms", []))])
        )
        label = silver_index.get(row["id"], {})
        cases.append(
            {
                "id": row["id"],
                "corpus": "main",
                "split": row["split"],
                "cohort": "main",
                "language": language_group(row),
                "audio": str(MAIN / row["audio"]),
                "audio_sha256": row["audio_sha256"],
                "duration_s": row["duration_s"],
                "label_tier": label.get("label_tier", "pending_silver"),
                "reference": label.get("text", ""),
                "target_terms": label.get("target_terms", []),
                "provenance": label.get("provenance", {}),
                "inventory": inventory,
                "inventory_complete": True,
                "inventory_policy": "frozen_static_public_and_explicit_app_dictionary_plus_pre_clip_context",
                "review_excluded_from_tuning": row["id"] in review_ids,
                "baseline_raw": row.get("transcription_text", row.get("original_text", "")),
                "baseline_app_output": row.get("app_output_text", ""),
                "baseline_is_gold": False,
            }
        )
    write_jsonl(output / "main_cases.jsonl", cases)
    # Adaptation IDs only: workers may load audio/raw baselines from the original
    # manifest, but pseudo-label agreement remains circular, never gold accuracy.
    write_json(
        output / "adaptation_allowlist.json",
        {
            "ids": [r["id"] for r in eligible],
            "audio_sha256": sorted({r["audio_sha256"] for r in eligible}),
            "excluded_ids": sorted(test_ids | review_ids),
            "excluded_audio_sha256": sorted(excluded_audio),
            "raw_and_app_outputs_are": "unreviewed_pseudo_labels_not_gold",
        },
    )
    public_manifest = PUBLIC / "manifest.jsonl"
    public = _index(read_jsonl(public_manifest))
    fa_path = PUBLIC / "fa-inventory.jsonl"
    inventory_rows = read_jsonl(fa_path)
    inventory_index = _index(inventory_rows)
    lexical_ids = set(_index(read_jsonl(PUBLIC / "technical-lexical-manifest.jsonl")))
    assignment = read_json(PUBLIC / "source-assignment.json")
    if set(public) != set(inventory_index) or not assignment.get("assigned_before_asr"):
        raise ValueError("public_inventory_or_source_freeze_mismatch")
    public_raw = {}
    with (PUBLIC / "hypotheses.jsonl").open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                raw = json.loads(line)
                public_raw[raw["id"]] = {
                    "audio_sha256": raw["audio_sha256"],
                    "baseline_raw": raw["transcript"]["text"],
                    "duration_s": raw.get("duration_s"),
                }
    public_cases = []
    for item_id, row in public.items():
        inv = inventory_index[item_id]
        if (inv["cohort"] == "lexical") != (item_id in lexical_ids):
            raise ValueError("public_lexical_id_mismatch")
        if row["split"] != "test" or assignment["assignment"].get(row["source"]) != "test":
            raise ValueError("public_source_split_mismatch")
        if inv["cohort"] not in {"lexical", "negative_control"}:
            continue
        public_cases.append(
            {
                "id": item_id,
                "corpus": "fresh219",
                "split": "test",
                "cohort": inv["cohort"],
                "language": "en",
                "label_tier": "public_caption",
                "reference": row["text"],
                "target_terms": row["target_terms"],
                "inventory": inv["context_terms"],
                "inventory_complete": True,
                "audio": str(PUBLIC / row["audio"]),
                "provenance": {
                    "independent_listening": False,
                    "source_frozen_before_asr": True,
                    "role": "public_error_conditioned_replay",
                },
                **public_raw[item_id],
            }
        )
    write_jsonl(output / "fresh219_cases.jsonl", public_cases)
    write_json(output / "result.schema.json", RESULT_SCHEMA)
    write_json(output / "run.schema.json", RUN_SCHEMA)
    review_answers = (
        read_json(REVIEW / "reviews.json") if (REVIEW / "reviews.json").exists() else {}
    )
    completed_reviews = sum(
        isinstance(r, dict) and bool(str(r.get("actual_said", "")).strip())
        for r in review_answers.get("reviews", {}).values()
    )
    snapshot = {
        "schema_version": 1,
        "created_at_utc": utc_now(),
        "worker": "group_a_eval",
        "cpu_only": True,
        "branch": git(repo, "branch", "--show-current").strip(),
        "commit_sha": git(repo, "rev-parse", "HEAD").strip(),
        "result_schema": _artifact(output / "result.schema.json"),
        "run_schema": _artifact(output / "run.schema.json"),
        "main": {
            "manifest": _artifact(manifest_path),
            "split_freeze": _artifact(split_path),
            "clips": len(main),
            "splits": dict(Counter(r["split"] for r in main)),
            "language_strata": dict(Counter(r["split"] + ":" + language_group(r) for r in main)),
            "adaptation_eligible_clips": len(eligible),
            "excluded_test_ids": len(test_ids),
            "excluded_review_ids": len(review_ids),
            "test_review_overlap": len(test_ids & review_ids),
            "excluded_duplicate_audio_dev_clips": sum(
                r["split"] == "dev"
                and r["id"] not in review_ids
                and r["audio_sha256"] in excluded_audio
                for r in main
            ),
            "review_pack_snapshots": [{k: v for k, v in p.items() if k != "ids"} for p in packs],
            "adaptation_allowlist": _artifact(output / "adaptation_allowlist.json"),
            "cases": _artifact(output / "main_cases.jsonl"),
            "baseline_gold": False,
            "completed_user_reviews": completed_reviews,
            "silver_overlay": _artifact(silver_path),
            "silver_source_records": _artifact(SILVER / "silver-source-records.jsonl"),
            "silver_tiers": dict(Counter(r.get("label_tier", "pending_silver") for r in cases)),
            "silver_target_entries": sum(
                len(r["target_terms"]) for r in cases if r["label_tier"] == "silver"
            ),
            "silver_strata": dict(
                Counter(
                    r["split"] + ":" + r["language"] for r in cases if r["label_tier"] == "silver"
                )
            ),
        },
        "public_fresh": {
            "source_manifest": _artifact(PUBLIC_SOURCE / "manifest.jsonl"),
            "manifest": _artifact(public_manifest),
            "source_assignment": _artifact(PUBLIC / "source-assignment.json"),
            "fa_inventory": _artifact(fa_path),
            "lexical_manifest": _artifact(PUBLIC / "technical-lexical-manifest.jsonl"),
            "cases": _artifact(output / "fresh219_cases.jsonl"),
            "cohorts": dict(Counter(r["cohort"] for r in public_cases)),
            "targets_by_cohort": {
                cohort: sum(len(r["target_terms"]) for r in public_cases if r["cohort"] == cohort)
                for cohort in ["lexical", "negative_control"]
            },
            "role": "four-source_three-speaker_frozen_public_caption_error_conditioned_replay",
            "tuning_allowed": False,
            "lexicon_from_references_allowed": False,
        },
        "lexicon": {
            "terms": len(lexicon),
            "sources": lexicon_sources,
            "artifacts": [
                _artifact(output / name)
                for name in ["lexicon.json", "lexicon.context.json", "lexicon.boost.json"]
            ],
        },
        "metrics": {
            "source": _artifact(repo / "src/contextvoice/eval/metrics.py"),
            "term_acc": "case-sensitive literal Unicode-word-boundary presence; distinct target per clip",
            "term_fa": "distinct inventory term absent from reference; repetitions once per clip; unknown on missing/partial final output",
            "wer": "NFKC lowercase remove Unicode punctuation; micro errors/reference words; failures preserve denominator",
            "latency": "linear p50/p95 per warm measured clip; group scope/device; report measured attempts and complete outputs",
            "silver": "exclude all label-source engine families and upstream families; app/T3 pseudo labels circular",
            "genuine_wrong_changes": "requires explicit user review; strict inventory FA is not a genuine-wrong count",
        },
        "requirements": [
            "freeze_on_dev_before_test",
            "never_tune_or_extract_lexicons_from_public_references",
            "exclude_all_main_test_and_all_historical_or_rebuilt_review_pack_ids_from_adaptation_and_tuning",
            "validate_exclusions_again_at_freeze_and_final_audit",
            "preserve_all_scheduled_failures_and_partials",
            "no_cloud_calls_or_gpu_in_this_evaluator",
        ],
    }
    write_json(output / "protocol.json", snapshot)
    return snapshot
