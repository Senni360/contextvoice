import pytest

from contextvoice.context import CollectOptions, collect, enrich_context


def test_enrichment_is_explicit_and_preserves_collected_identifiers():
    plain = collect(markdown="Use pytest and SQLAlchemy")
    enabled = collect(
        markdown="Use pytest and SQLAlchemy", options=CollectOptions(enrich_pronunciations=True)
    )
    assert enabled == enrich_context(plain)
    assert [term.text for term in enabled.terms] == [term.text for term in plain.terms]
    assert any(a.spoken_forms != b.spoken_forms for a, b in zip(plain.terms, enabled.terms))


@pytest.mark.parametrize("value", [None, 0, 1, "true"])
def test_enrichment_option_requires_boolean(value):
    with pytest.raises(TypeError, match="enrich_pronunciations must be a boolean"):
        CollectOptions(enrich_pronunciations=value)
