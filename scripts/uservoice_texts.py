"""Build/validate a private, local-only intended-text pool (no TTS or model calls).

Only git show/log read the source branches. Input app settings/history are never
read: the app-dictionary input is the separately extracted user_app_lexicon.json.
Default output and every build artifact stay under the Group B data directory.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import unicodedata
from uuid import uuid4

from contextvoice.data.uservoice import (
    UservoiceError, intended_provenance, load_manifest, load_text_pool, text_sha256,
)
from contextvoice.eval.metrics import contains_term, normalize_words

BASE = Path("D:/contextvoice-data/sprint3-groups/B")
CONTROLS = ("w/s3-d-controls", "data/controls/dictation_controls.jsonl")
VOCAB = ("w/s3-d-vocab", "data/lexicon/dev_terms.jsonl")
MINER = Path("D:/contextvoice-data/sprint3-c/miner/user_vocab.context.json")
APPDICT = Path("D:/contextvoice-data/sprint3-c/appdicts/user_app_lexicon.json")
PRIVATE61 = Path("D:/contextvoice-data/runs/s2-t3/real-messages-synthetic-voices-v7/manifest.jsonl")

# A template family belongs to exactly one split, before vocabulary/filler expansion.
# Natural fillers are part of BOTH written and spoken strings, never silently removed.
TEMPLATES = (
    ("en", "train", "Can you check why {term} fails after I reopen the project?"),
    ("en", "train", "Please add a small regression test for the {term} integration."),
    ("en", "train", "I think {term} is involved, but first reproduce the error locally."),
    ("en", "train", "Could you explain how {term} fits into the current request flow?"),
    ("en", "train", "Uh, keep {term} unchanged while you simplify the surrounding code."),
    ("en", "train", "The logs mention {term}; can you trace where that value comes from?"),
    ("nl", "train", "Kun je controleren waarom {term} na het opnieuw openen vastloopt?"),
    ("mixed", "train", "Even kijken, kun je de retry rond {term} toevoegen en daarna testen?"),
    ("en", "train", "For now, document the expected behavior of {term} before changing anything."),
    ("nl", "train", "Laat {term} voorlopig staan en maak de foutmelding wat duidelijker."),
    ("en", "dev", "After the last update, {term} seems slower; please compare the timings."),
    ("en", "dev", "Actually, put the {term} change behind an option until we have reviewed it."),
    ("mixed", "dev", "De build is klaar, maar de output van {term} klopt nog niet."),
    ("nl", "dev", "Volgens mij ontbreekt de controle voor {term} als het invoerveld leeg is."),
    ("en", "dev", "Can you show which callers still depend on {term} and why?"),
    ("en", "test", "Before we ship this, verify that {term} works with the default settings."),
    ("mixed", "test", "Die timeout bij {term} gebeurt alleen na een reconnect, kun je dat reproduceren?"),
    ("nl", "test", "Wacht even, verplaats {term} pas nadat de bestaande tests weer slagen."),
    ("en", "test", "Let's isolate {term} in the smallest example that still reproduces the failure."),
    ("en", "test", "Please describe the fallback when {term} is unavailable during startup."),
    ("en", "train", "Um, the warning starts in {term}; add enough logging to explain it."),
    ("mixed", "train", "Maak de error handling voor {term} consistenter met de rest van de app."),
    ("nl", "train", "Kun je de documentatie bij {term} bijwerken zonder het gedrag te veranderen?"),
    ("en", "train", "We should cover the empty input case for {term} before refactoring."),
    ("en", "train", "Move the configuration for {term} into the existing settings panel."),
    ("nl", "train", "Ehm, ik zie dezelfde melding bij {term} nadat ik de pagina ververs."),
    ("mixed", "dev", "Kun je de cache voor {term} resetten wanneer de workspace verandert?"),
    ("en", "dev", "That exception from {term} needs an actionable message in the interface."),
    ("mixed", "test", "De happy path werkt, voeg nu een test toe voor de fout bij {term}."),
    ("en", "test", "Reproduce the issue with {term} twice and compare the resulting logs."),
)


def storage(path: Path) -> Path:
    path = path.resolve()
    if not path.is_relative_to(BASE.resolve()):
        raise ValueError("build outputs must stay under the Group B data directory")
    return path


def write_json(path: Path, data, *, jsonl=False) -> None:
    path = storage(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = ("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in data)
               if jsonl else json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(path)


def decode_rows(raw: bytes) -> list[dict]:
    from contextvoice.eval.manifest import strict_json
    return [strict_json(line) for line in raw.decode("utf-8-sig").split("\n") if line.strip()]


def git_snapshot(repo: Path, ref: str, path: str) -> tuple[list[dict], dict]:
    commit = subprocess.check_output(["git", "-C", str(repo), "log", "-1", "--format=%H", ref],
                                     stderr=subprocess.PIPE).decode().strip()
    raw = subprocess.check_output(["git", "-C", str(repo), "show", f"{commit}:{path}"],
                                 stderr=subprocess.PIPE)
    rows = decode_rows(raw)
    return rows, {"ref": ref, "commit": commit, "path": path, "rows": len(rows),
                  "sha256": hashlib.sha256(raw).hexdigest()}


def local_input(path: Path, *, jsonl=False):
    raw = path.read_bytes()
    data = decode_rows(raw) if jsonl else json.loads(raw.decode("utf-8-sig"))
    return data, {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(),
                  "rows": len(data.get("terms", [])) if isinstance(data, dict) else len(data)}


def fallback_spoken(term: str) -> str:
    # Code-native verbalization only: no model, external lexicon or user settings.
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", term)
    text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", text)
    parts = re.findall(r"[A-Za-zÀ-ÿ]+|[0-9]+|[^\w\s]", text.replace("_", " "))
    symbols = {".": "dot", "/": "slash", "\\": "slash", "-": "dash", "+": "plus",
               "#": "sharp", "@": "at", ":": "colon"}
    return " ".join(symbols.get(p, " ".join(p.lower()) if p.isupper() and len(p) > 1
                                else p.lower()) for p in parts)


def vocabulary_entries(public: list[dict], miner: dict, appdict: list[dict]) -> list[dict]:
    seen, result = set(), []
    # Local terms receive coverage before the much larger public vocabulary.
    for source, entries in (("miner", miner.get("terms", [])), ("appdict", appdict), ("dev-vocab", public)):
        for row in entries:
            term = row.get("term", row.get("text"))
            if (not isinstance(term, str) or not term.strip() or term != term.strip()
                    or len(term) > 80 or len(term.split()) > 4 or "\n" in term
                    or re.search(r"(?:sk-|bearer\s|api[_-]?key|secret|password)", term, re.I)):
                continue
            if term in seen:
                continue
            spoken = row.get("spoken", row.get("spoken_forms", []))
            if isinstance(spoken, str):
                spoken = [spoken]
            form = next((s for s in spoken if isinstance(s, str) and s.strip()), fallback_spoken(term))
            if not form or len(form.split()) > 18:
                continue
            seen.add(term)
            result.append({"term": term, "spoken": form, "source": source})
    return result


def verbalize(text: str, targets: list[str], forms: dict[str, str]) -> str:
    if not targets:
        return text
    pattern = r"(?<!\w)(?:" + "|".join(re.escape(t) for t in sorted(targets, key=len, reverse=True)) + r")(?!\w)"
    return re.sub(pattern, lambda m: forms.get(m[0], fallback_spoken(m[0])), text)


def _label_key(text: str) -> str:
    return " ".join(normalize_words(unicodedata.normalize("NFKC", text)))


def build_pool(controls: list[dict], vocabulary: list[dict], private: list[dict], *,
               count: int = 1638, origins: dict | None = None) -> tuple[list[dict], dict]:
    """Pure CPU builder; callers supply source snapshots, fixtures work offline."""
    if not 1000 <= count <= 2000:
        raise ValueError("pool count must be between 1000 and 2000")
    origins = origins or {}
    forms = {v["term"]: v["spoken"] for v in vocabulary}
    rows, seen, skipped = [], {}, Counter()

    def add(text, spoken, targets, traps, *, source, source_id, family_id, split, language,
            origin, kind="intended_source", metadata=None):
        # Preserve every original private61 utterance, including long messages.
        # Synthesis may chunk/reassemble audio, but never truncate its exact label.
        if source != "private61-frozen" and (len(text.split()) > 35 or len(spoken.split()) > 35):
            skipped[source + ":over35"] += 1
            return False
        keys = {_label_key(text), _label_key(spoken)}
        if not all(keys) or any(key in seen for key in keys):
            skipped[source + ":duplicate_label"] += 1
            return False
        targets, traps = list(dict.fromkeys(targets)), list(dict.fromkeys(traps))
        if (any(not contains_term(text, t) for t in targets)
                or any(contains_term(text, t) for t in traps) or set(targets) & set(traps)):
            skipped[source + ":invalid_term_annotation"] += 1
            return False
        if split not in {"train", "dev", "test"}:
            raise ValueError("invalid inherited source split")
        row = {"id": "uvt-" + text_sha256(source_id + "\0" + text)[:20],
               "text": text, "spoken": spoken, "target_terms": targets, "trap_terms": traps,
               "terms": list(dict.fromkeys(targets + traps)), "split": split, "language": language,
               "source": source, "source_id": source_id, "family_id": family_id,
               "label_provenance": intended_provenance(text, spoken, origin=origin, kind=kind),
               **(metadata or {})}
        rows.append(row)
        for key in keys:
            seen[key] = split
        return True

    # Frozen labels take priority over all newly authored templates and controls.
    for item in private:
        if item.get("split") != "test":
            raise ValueError("private61 frozen test split changed")
        if item.get("message_id") in item.get("prior_message_ids", []):
            raise ValueError("private61 current message appeared in prior context")
        targets = item["target_terms"]
        traps = [t for t in item.get("fa_inventory", []) if not contains_term(item["text"], t)]
        # Existing private labels only; never read live T3 history or new sent messages.
        add(item["text"], item["spoken"], targets, traps, source="private61-frozen",
            source_id="private61:" + item["id"], family_id="private61:frozen-test",
            split="test", language=item.get("language", "und"),
            origin=origins.get("private61", "private61:existing-synthetic-intended-labels"),
            metadata={"frozen_test": True})

    for item in controls:
        targets = item.get("target_terms", item.get("terms", []))
        trap_defs = item.get("traps", [])
        traps = item.get("trap_terms", [t["tempting"] for t in trap_defs])
        # The source currently has no split metadata: conservative whole-source test.
        split = item.get("split", "test")
        family = item.get("family_id", "controls:frozen-unassigned" if "split" not in item
                          else "controls:" + item["id"])
        language = item.get("language", "mixed" if item.get("kind") == "dutch-mixed" else "en")
        add(item["text"], item.get("spoken", verbalize(item["text"], targets, forms)), targets, traps,
            source="dictation-controls", source_id="controls:" + item["id"], family_id=family,
            split=split, language=language, origin=origins.get("controls", "controls:authored-source"),
            metadata={"control_kind": item.get("kind", "unknown"), "traps": trap_defs,
                      "split_policy": "inherited" if "split" in item else "whole-source-frozen-test"})
    if len(rows) > count:
        raise ValueError("requested count would discard preserved source labels")
    if not vocabulary:
        raise ValueError("no usable vocabulary")

    # Seeded order provides reproducible public-vocabulary coverage after local terms.
    local = [v for v in vocabulary if v["source"] != "dev-vocab"]
    public = [v for v in vocabulary if v["source"] == "dev-vocab"]
    random.Random(20261014).shuffle(public)
    terms = local + public
    for i in range(max(count * 5, len(terms) * 2)):
        v = terms[i % len(terms)]
        tid = (i + i // len(terms)) % len(TEMPLATES)
        language, split, template = TEMPLATES[tid]
        term = v["term"]
        text, spoken = template.format(term=term), template.format(term=v["spoken"])
        # Distractors are explicit candidate terms, separate from correct targets.
        candidates = [terms[(i * 17 + 11) % len(terms)]["term"],
                      terms[(i * 31 + 7) % len(terms)]["term"]]
        traps = [t for t in candidates if t != term and not contains_term(text, t)]
        add(text, spoken, [term], traps, source="uservoice-template:" + v["source"],
            source_id=f"template-v1:{tid:02}:" + text_sha256(term)[:16],
            family_id=f"template-v1:{tid:02}", split=split, language=language,
            origin=origins.get(v["source"], v["source"] + ":vocabulary-only") + f"#template-v1:{tid:02}",
            kind="intended_template", metadata={"template_id": f"t{tid:02}"})
        if len(rows) >= count:
            break
    if len(rows) != count:
        raise ValueError("not enough distinct, bounded intended texts")
    summary = {"rows": len(rows), "splits": dict(Counter(r["split"] for r in rows)),
               "languages": dict(Counter(r["language"] for r in rows)),
               "sources": dict(Counter(r["source"] for r in rows)),
               "families": len({r["family_id"] for r in rows}),
               "distinct_written": len({r["text"] for r in rows}),
               "target_bearing": sum(bool(r["target_terms"]) for r in rows),
               "trap_bearing": sum(bool(r["trap_terms"]) for r in rows),
               "negative_controls": sum(not r["target_terms"] for r in rows),
               "max_written_words": max(len(r["text"].split()) for r in rows),
               "max_spoken_words": max(len(r["spoken"].split()) for r in rows),
               "private61_length_policy": "all original labels unchanged; exempt from template/control 35-word cap",
               "max_nonprivate_written_words": max((len(r["text"].split()) for r in rows
                                                      if r["source"] != "private61-frozen"), default=0),
               "max_nonprivate_spoken_words": max((len(r["spoken"].split()) for r in rows
                                                     if r["source"] != "private61-frozen"), default=0),
               "skipped": dict(skipped), "audio_verified": 0,
               "label_scope": "exact intended text; requested TTS is not audio-verified or user gold",
               "split_policy": "inherit source splits; unassigned controls frozen test; private61 frozen test; template-family holdout",
               "heldout_references": "B/references/heldout.jsonl is separate; never consumed by this builder",
               "network_calls": 0, "gpu_used": False, "spend_usd": 0}
    return rows, summary


def build(args) -> dict:
    output = storage(args.output)
    controls, cmeta = git_snapshot(args.repo, *CONTROLS)
    public, vmeta = git_snapshot(args.repo, *VOCAB)
    miner, mmeta = local_input(args.miner)
    appdict, ameta = local_input(args.appdict)
    private, pmeta = local_input(args.private61, jsonl=True)
    snapshots = {"controls": cmeta, "dev-vocab": vmeta, "miner": mmeta,
                 "appdict": ameta, "private61": pmeta}
    entries = vocabulary_entries(public, miner, appdict)
    origins = {k: "sha256:" + v["sha256"] for k, v in snapshots.items()}
    rows, summary = build_pool(controls, entries, private, count=args.count, origins=origins)
    # Validate a staging file before publishing the pool that cloning workers consume.
    temporary = output.with_name(output.stem + ".validating.jsonl")
    write_json(temporary, rows, jsonl=True)
    load_text_pool(temporary)
    if output.exists() and output.read_bytes() != temporary.read_bytes() and not args.replace:
        temporary.unlink()
        raise ValueError("existing pool differs; use --replace only before consumers freeze it")
    temporary.replace(output)
    summary.update(updated=datetime.now(UTC).isoformat(), pool_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                   input_snapshots=snapshots, vocabulary_entries=len(entries), path=str(output))
    write_json(output.parent / "summary.json", summary)
    write_json(BASE / "coordination/texts.json", {
        "worker": "texts", "phase": "pool_ready_testing", "branch": "w/s3-gb-texts",
        "pool": str(output), "schema": str(output.parent / "schema.md"),
        "eval_adapter": "contextvoice.data.uservoice.to_eval_dataset(dataset, context_dir=<B output dir>)",
        "provenance": "required kind/origin/audio_verified/text_sha256/spoken_sha256; preserve unchanged in TTS",
        **summary})
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("build")
    make.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    make.add_argument("--output", type=Path, default=BASE / "texts/texts.jsonl")
    make.add_argument("--count", type=int, default=1638)
    make.add_argument("--miner", type=Path, default=MINER)
    make.add_argument("--appdict", type=Path, default=APPDICT)
    make.add_argument("--private61", type=Path, default=PRIVATE61)
    make.add_argument("--replace", action="store_true")
    validate = sub.add_parser("validate")
    validate.add_argument("path", type=Path)
    validate.add_argument("--manifest", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "build":
            summary = build(args)
        else:
            dataset = (load_manifest if args.manifest else load_text_pool)(args.path)
            summary = {"rows": len(dataset), "sha256": dataset.sha256,
                       "splits": dict(Counter(r.split for r in dataset)),
                       "audio_verified": sum(r.audio_verified for r in dataset)}
    except (ValueError, OSError, subprocess.SubprocessError):
        # Never print a malformed source row, subprocess stdout, term or transcript.
        raise SystemExit("uservoice operation failed; inputs/output unchanged unless an atomic build completed") from None
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
