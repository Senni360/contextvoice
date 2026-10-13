import importlib.util
from pathlib import Path

import pytest

from contextvoice.fusion import code_suggestions, spoken_forms
from contextvoice.types import ContextBundle, Term, Transcript


def alternatives(rich):
    return [(s.heard, c.text) for s in rich.spans for c in s.candidates[1:]]


def test_complete_dotted_token_adds_known_spelling_and_preserves_baseline():
    raw = Transcript("  pakage.org, NXC!\n")
    ctx = ContextBundle([Term("package.org", ipa="untrusted"), Term("NXT")])
    before = code_suggestions.suggest(raw, ctx)
    after = spoken_forms.suggest(raw, ctx)
    assert ("pakage.org", "package.org") in alternatives(after)
    assert set(alternatives(before)).issubset(alternatives(after))
    assert after.plain() == raw.text == "".join(s.heard for s in after.spans)
    assert after.base is raw and after.phones is None
    for span in after.spans:
        if span.ambiguous:
            assert span.best == span.heard == span.candidates[0].text
            for c in span.candidates[1:]:
                assert c.text == c.term.text and c.term in ctx.terms


@pytest.mark.parametrize("heard", [
    "pakage", "pakage.com", "package.org", "pakages.org", "the.org",
    "https://pakage.org", "name@pakage.org", "/pakage.org", "folder/pakage.org",
    "pakage.org/route", "_pakage.org", "pakage.org_extra", "pakage.org?key=1",
    "pakage.org.more", "pakage.org-more", "pakage. org", "pakage\norg",
])
def test_whole_structure_suffix_and_fragment_guards(heard):
    ctx = ContextBundle([Term("package.org"), Term("The.org")])
    before = alternatives(code_suggestions.suggest(Transcript(heard), ctx))
    after = alternatives(spoken_forms.suggest(Transcript(heard), ctx))
    assert after == before


def test_backend_failure_retains_existing_proposals(monkeypatch):
    raw = Transcript("pakage.org, NXC")
    ctx = ContextBundle([Term("package.org"), Term("NXT")])
    before = code_suggestions.suggest(raw, ctx)

    def unavailable(_):
        raise RuntimeError("backend unavailable")

    monkeypatch.setattr(spoken_forms, "g2p", unavailable)
    assert spoken_forms.suggest(raw, ctx) == before


def test_analysis_counts_exact_spelling_and_does_not_treat_prefix_as_rendering():
    path = Path(__file__).resolve().parents[2] / "scripts/miss_analysis_s2.py"
    spec = importlib.util.spec_from_file_location("miss_analysis", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.spelling_equivalent("named Cache.Store", "cache.store")
    assert module.spelling_equivalent("named cache store", "CacheStore")
    assert not module.spelling_equivalent("named cache storehouse", "CacheStore")
    row = {"active_context_terms": ["CacheStore"], "text": "cache store", "status": "ok"}
    assert module.miss_category("CacheStore", row, []) == "spelling_rendering_mismatch"
    assert module.miss_category("Absent", row, []) == "absent_priorcontext"
    row["text"] = "heard something"
    assert module.miss_category("CacheStore", row, []) == "absent_offeredcandidate"
    offered = [{"candidate": "CacheStore"}]
    assert module.miss_category("CacheStore", row, offered) == "candidate_present_decision_kept_or_rejected"
    row["status"] = "error"
    assert module.miss_category("CacheStore", row, offered) == "candidate_present_decision_failed"
