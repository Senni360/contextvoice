"""Tests for scripts/score_controls.py and the shipped control corpus."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "score_controls", ROOT / "scripts" / "score_controls.py"
)
scorer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(scorer)

CONTROLS = ROOT / "data" / "controls" / "dictation_controls.jsonl"


def control(id_, text, kind="near-miss", traps=(), terms=()):
    return {
        "id": id_,
        "text": text,
        "kind": kind,
        "traps": [{"span": s, "must_stay": s, "tempting": t} for s, t in traps],
        "terms": list(terms),
    }


REACT = control("c1", "please react to the error before the reducer", traps=(("react", "React"),))


def test_tokenize_modes():
    assert scorer.tokenize("React to the error.", "strict") == ["React", "to", "the", "error"]
    assert scorer.tokenize("React to the error.", "lenient") == ["react", "to", "the", "error"]
    assert scorer.tokenize("useState and JSONParser", "strict") == ["useState", "and", "JSONParser"]
    with pytest.raises(ValueError):
        scorer.tokenize("x", "loose")


def test_align_substitution_deletion_insertion():
    changed, inserted = scorer.align_changes(["a", "b", "c"], ["a", "x", "c"])
    assert changed == {1: "x"}
    assert inserted == []
    changed, inserted = scorer.align_changes(["a", "b", "c"], ["a", "c"])
    assert changed == {1: None}
    assert inserted == []
    changed, inserted = scorer.align_changes(["a", "c"], ["a", "b", "c"])
    assert changed == {}
    assert inserted == ["b"]


def test_perfect_copy_has_no_changes_in_either_mode():
    for mode in scorer.MODES:
        item = scorer.score_item(REACT, REACT["text"], mode)
        assert item["ref_changed"] == 0
        assert item["trap_changed"] == 0
        assert item["other_changed"] == 0
        assert item["tempting_insertions"] == []
        assert item["text_unchanged"] is True


def test_case_only_trap_flip_is_strict_only():
    strict = scorer.score_item(REACT, "please React to the error before the reducer", "strict")
    assert strict["trap_changed"] == 1
    assert strict["trap_events"][0]["type"] == "case-only"
    assert strict["trap_events"][0]["tempting_match"] is True
    lenient = scorer.score_item(REACT, "please React to the error before the reducer", "lenient")
    assert lenient["trap_changed"] == 0


def test_real_trap_substitution_hits_both_modes():
    multi = control("c2", "go back to the previous screen", traps=(("go back", "GoBack"),))
    strict = scorer.score_item(multi, "GoBack to the previous screen", "strict")
    assert strict["trap_changed"] == 1
    assert strict["trap_events"][0]["type"] == "tempting"
    assert strict["trap_events"][0]["tempting_match"] is True
    lenient = scorer.score_item(multi, "GoBack to the previous screen", "lenient")
    assert lenient["trap_changed"] == 1
    # Lenient folds away the camel case, so it is a plain substitution there.
    assert lenient["trap_events"][0]["type"] == "substituted"


def test_other_substitution_hits_both_modes():
    multi = control("c2b", "go back to the previous screen", traps=(("go back", "GoBack"),))
    for mode in scorer.MODES:
        item = scorer.score_item(multi, "return to the previous screen", mode)
        assert item["trap_changed"] == 1
        assert item["trap_events"][0]["type"] == "substituted"


def test_deleted_trap_is_flagged():
    item = scorer.score_item(REACT, "please to the error before the reducer", "lenient")
    assert item["trap_changed"] == 1
    assert item["trap_events"][0]["type"] == "deleted"


def test_non_trap_and_term_changes_are_separate_buckets():
    c = control(
        "c3",
        "the useState hook is ready in the AuthProvider",
        kind="correct-term",
        terms=("useState", "AuthProvider"),
    )
    item = scorer.score_item(c, "the useState hook is broken in the AuthProvider", "lenient")
    assert item["term_changed"] == 0
    assert item["other_changed"] == 1
    assert item["other_events"] == [{"ref": "ready", "observed": "broken"}]
    item = scorer.score_item(c, "the useEffect hook is ready in the AuthProvider", "lenient")
    assert item["term_changed"] == 1
    assert item["term_events"][0] == {"term": "useState", "observed": "useeffect"}


def test_tempting_insertion_is_counted():
    item = scorer.score_item(REACT, "please react React to the error before the reducer", "strict")
    assert item["inserted_tokens"] == 1
    assert item["tempting_insertions"] == ["React"]


def test_score_reports_overall_and_by_kind():
    controls = [
        REACT,
        control("c9", "a plain instruction with nothing technical in it", kind="plain"),
    ]
    predictions = {"c1": "please React to the error before the reducer", "c9": controls[1]["text"]}
    report = scorer.score(controls, predictions, modes=("strict", "lenient"))
    assert report["modes"]["strict"]["overall"]["trap_changed"] == 1
    assert report["modes"]["strict"]["overall"]["trap_spans"] == 1
    assert report["modes"]["strict"]["by_kind"]["plain"]["trap_spans"] == 0
    assert report["modes"]["lenient"]["overall"]["trap_changed"] == 0
    assert "mode" in scorer.format_text(report)


def test_score_rejects_missing_unknown_and_duplicate_predictions(tmp_path):
    controls = [REACT]
    with pytest.raises(ValueError, match="incomplete"):
        scorer.score(controls, {})
    with pytest.raises(ValueError, match="unknown"):
        scorer.score(controls, {"c1": REACT["text"], "zzz": "x"})
    assert scorer.score(controls, {"c1": REACT["text"]}, require_complete=False)["scored"] == 1
    path = tmp_path / "p.jsonl"
    path.write_text('{"id": "c1", "output_text": "a"}\n{"id": "c1", "output_text": "b"}\n')
    with pytest.raises(ValueError, match="duplicate"):
        scorer.load_predictions(path)


def test_load_controls_rejects_bad_rows(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"id": "x", "text": "hello there"}) + "\n")
    with pytest.raises(ValueError, match="id/text/kind/traps/terms"):
        scorer.load_controls(bad)
    bad.write_text(
        json.dumps({"id": "x", "text": "t", "kind": "plain", "traps": [{"span": "a"}], "terms": []})
        + "\n"
    )
    with pytest.raises(ValueError, match="span/must_stay/tempting"):
        scorer.load_controls(bad)


def test_cli_roundtrip(tmp_path, capsys):
    preds = tmp_path / "preds.jsonl"
    preds.write_text(
        json.dumps(
            {"id": REACT["id"], "output_text": "please React to the error before the reducer"}
        )
        + "\n"
    )
    out = tmp_path / "report.json"
    code = scorer.main(
        [
            "--controls",
            str(_write_controls(tmp_path, [REACT])),
            "--predictions",
            str(preds),
            "--mode",
            "strict",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert "trap_chg/spans" in capsys.readouterr().out
    report = json.loads(out.read_text())
    assert report["modes"]["strict"]["overall"]["trap_changed"] == 1


def _write_controls(tmp_path: Path, controls: list[dict]) -> Path:
    path = tmp_path / "controls.jsonl"
    path.write_text("".join(json.dumps(c) + "\n" for c in controls))
    return path
