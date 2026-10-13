import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from contextvoice.fusion import code_suggestions as code
from contextvoice.fusion import suggestions as v2
from contextvoice.types import ContextBundle, Term, Transcript, WordHyp


def alternatives(rich):
    return [(s.heard, c.text) for s in rich.spans for c in s.candidates[1:]]


@pytest.mark.parametrize("written", ["CloudBurst", "cloud.burst", "cloud_burst", "Cloud/Burst"])
@pytest.mark.parametrize("heard", ["cloudburst", "cloud burst"])
def test_real_proxy_folds_only_structural_code(written, heard):
    transcript = Transcript("  " + heard + ",\tplease!\n")
    ctx = ContextBundle(terms=[Term(written, ipa="fabricated")])
    rich = code.suggest(transcript, ctx)
    assert (heard, written) in alternatives(rich)
    assert rich.plain() == transcript.text == "".join(s.heard for s in rich.spans)
    assert rich.base is transcript and rich.phones is None
    for span in rich.spans:
        if span.ambiguous:
            assert span.candidates[0].text == span.heard == span.best
            assert span.candidates[0].source == "asr"
            assert all(c.source == "context" and c.text == c.term.text for c in span.candidates[1:])


@pytest.mark.parametrize(
    "heard",
    [
        "not web",
        "our web",
        "or web",
        "no web",
        "get value",
        "the cloud",
        "cloud, burst",
        "cloud\nburst",
        "cloud/burst",
        "cloud.burst",
        "cloud_burst",
        "cloud-burst",
        "/cloudburst",
        "cloudburst/",
        "folder/cloudburst.py",
        "folder\\cloudburst",
        "cloudburst.ext",
        "_cloudburst",
        "cloudburst_",
    ],
)
def test_syntax_punctuation_and_paths_are_protected(heard, monkeypatch):
    monkeypatch.setattr(code, "g2p", lambda _: "a b c")
    ctx = ContextBundle(terms=[Term("CloudBurst"), Term("OrWeb"), Term("NoWeb"), Term("GetValue")])
    assert not alternatives(code.suggest(Transcript(heard), ctx))


@pytest.mark.parametrize(
    "term",
    [
        "cloud burst",
        "cloud-burst",
        "cloud\nburst",
        "cloud\\burst",
        "/cloud/burst",
        "C:/cloud/burst",
        "cloud/burst/extra",
        "cloud..burst",
        "cloud_b",
        "NoWeb",
        "getValue",
    ],
)
def test_structure_does_not_authorize_ordinary_phrases_or_syntax(term):
    assert not code._parts(term, 4)


@pytest.mark.parametrize(
    "heard,term",
    [
        ("cloud", "CloudBurst"),
        ("burst", "CloudBurst"),
        ("cache services", "cacheService"),
        ("CacheServices", "cacheService"),
        ("window cache", "windowsCache"),
        ("reader nodes", "readerNode"),
    ],
)
def test_full_identifier_and_stem_guards(heard, term, monkeypatch):
    monkeypatch.setattr(code, "g2p", lambda _: "a b c")
    monkeypatch.setattr(v2, "g2p", lambda _: "a b c")
    assert not alternatives(code.suggest(Transcript(heard), ContextBundle(terms=[Term(term)])))


def test_known_correct_identifier_cannot_be_reoffered_or_fragmented(monkeypatch):
    monkeypatch.setattr(code, "g2p", lambda _: "a b c")
    ctx = ContextBundle(terms=[Term("CloudBurst"), Term("CloudBurn"), Term("cloud.burst")])
    for heard in ["CloudBurst", "cloud.burst"]:
        assert not alternatives(code.suggest(Transcript(heard), ctx))


def test_code_forms_come_from_text_not_aliases_or_ipa(monkeypatch):
    calls = []

    def phones(text):
        calls.append(text)
        return "a b c"

    monkeypatch.setattr(code, "g2p", phones)
    ctx = ContextBundle(terms=[Term("CloudBurst", ["unrelated secret"], ipa="fake")])
    code.suggest(Transcript("clowdburst"), ctx)
    assert "cloud burst" in calls and "cloudburst" in calls
    assert "unrelated secret" not in calls and "fake" not in calls


@pytest.mark.parametrize(
    "heard,terms",
    [
        ("gradients ascent", ["gradient ascent"]),
        ("remote controllers", ["remote control"]),
        ("gradientascent", ["gradient ascent"]),
        ("Night and NXD", ["NITE", "NXT"]),
    ],
)
def test_ordinary_language_exactly_reuses_frozen_v2(heard, terms):
    transcript, ctx = Transcript(heard), ContextBundle(terms=[Term(t) for t in terms])
    assert code.suggest(transcript, ctx) == v2.suggest(transcript, ctx)


def test_code_timing_copies_only_complete_real_alignment():
    ctx = ContextBundle(terms=[Term("CloudBurst")])
    t = Transcript("cloud burst", [WordHyp("cloud", 1, 2, 0.99), WordHyp("burst", 2, 3, 0.01)])
    span = next(s for s in code.suggest(t, ctx).spans if s.ambiguous)
    assert (span.start, span.end) == (1, 3)
    t.words[0].text = "wrong"
    span = next(s for s in code.suggest(t, ctx).spans if s.ambiguous)
    assert (span.start, span.end) == (0, 0)


def test_bounds_determinism_failure_and_original_defaults(monkeypatch):
    for key, value in asdict(v2.SuggestionConfig()).items():
        assert getattr(code.CodeSuggestionConfig(), key) == value
    calls = []
    monkeypatch.setattr(code, "g2p", lambda t: calls.append(t) or "a b c")
    t, ctx = Transcript("clowdburst clowdburst"), ContextBundle(terms=[Term("CloudBurst")])
    cfg = code.CodeSuggestionConfig(max_proxy_comparisons=1, max_spans=1)
    assert code.suggest(t, ctx, config=cfg) == code.suggest(t, ctx, config=cfg)
    assert len(calls) <= 4
    assert len(alternatives(code.suggest(t, ctx, config=cfg))) <= 1
    assert not alternatives(code.suggest(t, ctx, config=code.CodeSuggestionConfig(max_tokens=1)))

    def fail(_):
        raise RuntimeError("missing G2P")

    monkeypatch.setattr(code, "g2p", fail)
    rich = code.suggest(t, ctx)
    assert not alternatives(rich) and rich.plain() == t.text


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_code_parts": 5},
        {"max_code_span_words": 3},
        {"max_proxy_comparisons": 0},
        {"max_proxy_comparisons": 1.5},
        {"max_proxy_distance": float("nan")},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        code.CodeSuggestionConfig(**kwargs)


def test_cpu_replay_freezes_after_dev_and_enforces_test_source(tmp_path):
    root = Path(__file__).resolve().parents[2]
    manifest = [
        {"id": "dev", "split": "dev", "text": "CloudBurst", "target_terms": ["CloudBurst"]},
        {"id": "test", "split": "test", "text": "clowdburst", "target_terms": []},
    ]
    hypotheses = [
        {
            "id": "dev",
            "heard_text": "clowdburst",
            "cohort": "lexical",
            "lexical_misses": ["CloudBurst"],
            "context": {"terms": [{"text": "CloudBurst"}]},
        },
        {
            "id": "test",
            "heard_text": "clowdburst",
            "cohort": "negative_control",
            "context": {"terms": [{"text": "CloudBurst"}]},
        },
    ]
    inventories = [{"id": r["id"], "context_terms": ["CloudBurst"]} for r in manifest]
    for name, rows in (
        ("manifest", manifest),
        ("hypotheses", hypotheses),
        ("fa-inventory", inventories),
    ):
        (tmp_path / f"{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )
    command = [
        sys.executable,
        str(root / "scripts/repair_code_s2.py"),
        "--manifest",
        str(tmp_path / "manifest.jsonl"),
        "--hypotheses",
        str(tmp_path / "hypotheses.jsonl"),
        "--fa-inventory",
        str(tmp_path / "fa-inventory.jsonl"),
        "--evaluation-scope",
        "synthetic contract test only",
    ]
    frozen = tmp_path / "frozen.json"
    result = subprocess.run(
        command + ["--output", str(tmp_path / "dev"), "--freeze-config", str(frozen)],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    freeze = json.loads(frozen.read_text())
    assert freeze["frozen_before_test"] and Path(freeze["dev_summary"]).is_file()
    dev = json.loads((tmp_path / "dev/summary.json").read_text())
    assert dev["groups"]["v3"]["all"]["lexical_missing_terms_offered"] == 1
    result = subprocess.run(
        command + ["--output", str(tmp_path / "test"), "--split", "test", "--config", str(frozen)],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    test = json.loads((tmp_path / "test/summary.json").read_text())
    assert test["groups"]["v3"]["all"]["counterfactual_added_fa"] == 1
    assert test["groups"]["v3"]["all"]["unchanged_fa"] == 0
    freeze["source_sha256"]["src/contextvoice/fusion/code_suggestions.py"] = "changed"
    frozen.write_text(json.dumps(freeze), encoding="utf-8")
    result = subprocess.run(
        command
        + ["--output", str(tmp_path / "tampered"), "--split", "test", "--config", str(frozen)],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2 and "exact source/defaults" in result.stderr


def test_replay_inventory_checks_all_decoys(tmp_path):
    root = Path(__file__).resolve().parents[2]
    inputs = {
        "manifest": [
            {"id": "dev", "split": "dev", "text": "CloudBurst", "target_terms": ["CloudBurst"]}
        ],
        "hypotheses": [
            {
                "id": "dev",
                "heard_text": "clowdburst",
                "context": {"terms": [{"text": "CloudBurst"}]},
            }
        ],
        "fa-inventory": [{"id": "dev", "context_terms": ["CloudBurst", "decoy"]}],
    }
    for name, rows in inputs.items():
        (tmp_path / f"{name}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )
    result = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/repair_code_s2.py"),
            "--manifest",
            str(tmp_path / "manifest.jsonl"),
            "--hypotheses",
            str(tmp_path / "hypotheses.jsonl"),
            "--fa-inventory",
            str(tmp_path / "fa-inventory.jsonl"),
            "--output",
            str(tmp_path / "bad"),
            "--evaluation-scope",
            "synthetic contract test only",
            "--freeze-config",
            str(tmp_path / "freeze.json"),
        ],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0 and "ALL fixed FA inventory" in result.stderr
    assert not (tmp_path / "freeze.json").exists()
