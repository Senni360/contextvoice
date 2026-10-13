import importlib.util
from pathlib import Path


def module(monkeypatch):
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("validity", scripts / "wildcard_validity.py")
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_common_ngram_is_contiguous_not_subsequence(monkeypatch):
    m = module(monkeypatch)
    assert m.longest_ngram(["a", "x", "b", "c"], ["a", "b", "c"])["length"] == 2
    assert m.longest_ngram([], ["x"])["length"] == 0
    assert m.longest_ngram(["x", "a", "b", "c"], ["a", "b", "c", "d"])["length"] == 3


def test_context_does_not_join_unrelated_fields_into_ngram(monkeypatch):
    m = module(monkeypatch)
    ctx = {"summary": "a b c", "snippets": ["d e f"], "terms": [{"text": "g h"}]}
    assert m.context_match(ctx, "a b c d e f g h")["length"] == 3


def test_overlap_matches_bound_sent_context_and_unicode_normalization(monkeypatch):
    m = module(monkeypatch)
    ctx = {
        "snippets": ["first six words have appeared before " + "unique filler " * 500],
        "terms": [],
    }
    assert m.context_match(ctx, "First six words have appeared before.")["length"] == 6
    assert (
        m.context_match(ctx, "First six words have appeared before.", bounded=True)["length"] == 0
    )
