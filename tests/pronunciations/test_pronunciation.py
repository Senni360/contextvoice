from copy import deepcopy

import pytest

from contextvoice.context import collect
from contextvoice.context.pronunciation import EnrichmentOptions, enrich_context
from contextvoice.context.serialization import from_dict, to_dict
from contextvoice.fusion import FusionConfig, fuse_no_phones
from contextvoice.types import ContextBundle, Term, Transcript


@pytest.mark.parametrize(
    "text, expected",
    [
        ("pytest_configure", "pie test configure"),
        ("pyTorch", "pie torch"),
        ("PyTorchModule", "pie torch module"),
        ("pydantic", "pie dantic"),
        ("PydanticModel", "pie dantic model"),
        ("parseJSON", "parse j s o n"),
        ("json_key", "j s o n key"),
        ("SQLModel", "sequel model"),
        ("SQLAlchemy", "s q l alchemy"),
        ("AuthProvider.tsx", "auth provider dot t s x"),
        ("renderJSX", "render j s x"),
        ("npm", "n p m"),
        ("pnpm", "p n p m"),
        ("CLI", "c l i"),
        ("APIRouter", "a p i router"),
        ("FastAPI", "fast a p i"),
        ("httpx", "h t t p x"),
        ("NumPy", "num pie"),
        ("SciPy", "sigh pie"),
        ("TypeScript", "type script"),
        ("JavaScript", "java script"),
        ("TensorFlow", "tensor flow"),
        ("sklearn", "s k learn"),
        ("vite", "veet"),
    ],
)
def test_literal_readings(text, expected):
    original = ContextBundle([Term(text, ["original"], 2, "identifier", "repo:file", "old")])
    result = enrich_context(original)
    assert result.terms[0].text == text
    assert expected in result.terms[0].spoken_forms
    assert result.terms[0].spoken_forms[0] == "original"
    assert result.terms[0].ipa == "old"


def test_independent_append_only_bundle_and_roundtrip():
    original = ContextBundle(
        [Term("pytest_configure", ["pytest configure"], 3.5)], ["snippet"], "sum"
    )
    before = deepcopy(original)
    enriched = enrich_context(original)
    assert original == before
    assert enrich_context(enriched) == enriched
    assert from_dict(to_dict(enriched)) == enriched
    enriched.terms[0].spoken_forms.append("mutated")
    enriched.snippets.append("mutated")
    enriched.terms[0].weight = 100
    assert original == before


def test_cached_ipa_without_forms_retains_primary_written_reading():
    result = enrich_context(ContextBundle([Term("pytest", ipa="cached")]))
    assert result.terms[0].spoken_forms == ["pytest", "py test", "pie test"]


@pytest.mark.parametrize("text", ["hypytest", "pytestish", "myjsonparser", "notpydantic", "SQLish"])
def test_no_substring_expansion(text):
    ctx = ContextBundle([Term(text)])
    assert enrich_context(ctx) == ctx


def test_no_semantic_aliases_or_absent_packages():
    ctx = ContextBundle([Term(t) for t in ("Claude", "useState", "ClickHouse", "requests", "rich")])
    enriched = enrich_context(ctx)
    assert enriched == ctx
    assert [t.text for t in enriched.terms] == [t.text for t in ctx.terms]
    assert fuse_no_phones(
        Transcript("cloud; state hook; database; HTTP client"), enriched
    ).plain() == ("cloud; state hook; database; HTTP client")


def test_real_collector_pytest_miss_and_written_protection():
    ctx = collect(markdown="Update `pytest_configure` and `pyTorch`.")
    enriched = enrich_context(ctx)
    heard = Transcript("update pie test configure")
    assert fuse_no_phones(heard, enriched).plain() == heard.text
    assert (
        fuse_no_phones(heard, enriched, config=FusionConfig(mode="identifier_dictation")).plain()
        == "update pytest_configure"
    )
    assert (
        fuse_no_phones(Transcript("update pytest_configure"), enriched).plain()
        == "update pytest_configure"
    )


def test_shared_forms_remain_ambiguous_despite_weights():
    ctx = enrich_context(ContextBundle([Term("pytest", weight=1000), Term("PyTest", weight=1)]))
    rich = fuse_no_phones(Transcript("pie test"), ctx)
    assert rich.plain() == "pie test"
    assert any(span.ambiguous for span in rich.spans)


def test_existing_use_state_click_house_policy_is_unchanged():
    ctx = ContextBundle([Term("useState", ["use state"]), Term("ClickHouse", ["click house"])])
    for heard in ("use state", "click house"):
        assert fuse_no_phones(Transcript(heard), enrich_context(ctx)) == fuse_no_phones(
            Transcript(heard), ctx
        )


def test_caps_and_unsafe_inputs():
    ctx = ContextBundle([Term("pytest_JSON_SQL_JSON_SQL_JSON_SQL")])
    enriched = enrich_context(ctx, options=EnrichmentOptions(max_added_forms=3))
    assert len(enriched.terms[0].spoken_forms) <= 3
    assert enrich_context(enriched, options=EnrichmentOptions(max_added_forms=3)) == enriched
    assert enrich_context(ctx, options=EnrichmentOptions(max_added_forms=0)) == ctx
    assert enrich_context(ctx, options=EnrichmentOptions(max_term_chars=2)) == ctx
    for text in ("pytest + SQL", "pytest\nconfigure", "pytest@SQL", "pytest😀"):
        unsafe = ContextBundle([Term(text)])
        assert enrich_context(unsafe) == unsafe


@pytest.mark.parametrize("value", [-1, True, 1.5])
def test_options_validate(value):
    with pytest.raises(ValueError):
        EnrichmentOptions(max_added_forms=value)
