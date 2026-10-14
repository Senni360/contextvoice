import json
import os
import subprocess
from dataclasses import replace
from datetime import datetime

import pytest

from contextvoice.context import CollectOptions, collect, to_dict
from contextvoice.context.project_lexicon import (
    ProjectLexiconOptions,
    build_project_lexicon,
    enrich_project_forms,
    ranked_boost_terms,
)
from contextvoice.fusion.lexicon_candidates import LexiconConfig, LexiconIndex, suggest
from contextvoice.types import ContextBundle, Term, Transcript, WordHyp


def write(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def names(ctx):
    return {term.text for term in ctx.terms}


def alternatives(result):
    return {candidate.text for span in result.spans for candidate in span.candidates[1:]}


def test_repo_symbols_files_and_dependencies(tmp_path):
    write(tmp_path, "src/AuthProvider.tsx", "export function useAuthState() { return JSONParser; }")
    write(
        tmp_path,
        "package.json",
        json.dumps(
            {
                "dependencies": {"@scope/fast-client": "1.0", "react": "*"},
                "scripts": {"bad": "ScriptOnlyThing"},
            }
        ),
    )
    write(
        tmp_path,
        "pyproject.toml",
        '[project]\ndependencies=["httpx>=1", "numpy[extra]"]\n[dependency-groups]\ndev=["pytest"]\n',
    )
    write(tmp_path, "Cargo.toml", '[dependencies]\nserde = "1"\n')
    write(
        tmp_path,
        "requirements.txt",
        "phonemizer>=3\n--index-url https://RegistryOnlyThing.example\n",
    )
    ctx = build_project_lexicon(tmp_path, options=ProjectLexiconOptions(max_git_commits=0))
    assert {
        "AuthProvider.tsx",
        "useAuthState",
        "JSONParser",
        "@scope/fast-client",
        "react",
        "httpx",
        "numpy",
        "pytest",
        "serde",
        "phonemizer",
    } <= names(ctx)
    assert "ScriptOnlyThing" not in names(ctx)
    assert "RegistryOnlyThing" not in names(ctx)
    assert "dependency:" in next(term.source for term in ctx.terms if term.text == "react")


def test_existing_collector_dependency_extension_is_opt_in(tmp_path):
    write(tmp_path, "package.json", '{"dependencies":{"lowerpackage":"1"}}')
    assert "lowerpackage" not in names(collect(repo=tmp_path))
    assert "lowerpackage" in names(
        collect(repo=tmp_path, options=CollectOptions(include_dependencies=True))
    )


def test_repo_never_reads_ignored_vendor_or_secret_files(tmp_path):
    write(tmp_path, "node_modules/leak/package.json", '{"dependencies":{"VendorOnlyThing":"1"}}')
    write(tmp_path, ".env", "API_KEY=SecretOnlyThing")
    write(tmp_path, ".gitignore", "private/\n")
    write(tmp_path, "private/package.json", '{"dependencies":{"IgnoredOnlyThing":"1"}}')
    write(tmp_path, "visible.py", 'class SafeThing: pass\napi_key="SecretValueThing"\n')
    encoded = json.dumps(
        to_dict(build_project_lexicon(tmp_path, options=ProjectLexiconOptions(max_git_commits=0)))
    )
    assert "SafeThing" in encoded
    for forbidden in ("VendorOnlyThing", "SecretOnlyThing", "IgnoredOnlyThing", "SecretValueThing"):
        assert forbidden not in encoded


def test_messages_require_cutoff_and_exclude_equal_future_unknown():
    before = "2026-10-14T12:00:00Z"
    messages = [
        {"role": "user", "text": "`PriorThing`", "created_at": "2026-10-14T11:59:00Z"},
        {"role": "user", "text": "`CurrentThing`", "created_at": before},
        {"role": "user", "text": "`FutureThing`", "created_at": "2026-10-14T12:01:00Z"},
        {"role": "user", "text": "`UndatedThing`"},
        {"role": "tool", "text": "`ToolThing`", "created_at": "2026-10-14T11:00:00Z"},
    ]
    with pytest.raises(ValueError, match="cutoff"):
        build_project_lexicon(prior_messages=messages)
    result = build_project_lexicon(prior_messages=list(reversed(messages)), before=before)
    assert names(result) == {"PriorThing"}
    assert "CurrentThing" not in json.dumps(to_dict(result))


@pytest.mark.parametrize("before", [datetime(2026, 10, 14), "2026-10-14T12:00:00", "bad"])
def test_naive_or_invalid_cutoff_fails_closed(before):
    with pytest.raises(ValueError):
        build_project_lexicon(
            prior_messages=[{"role": "user", "text": "PriorThing"}], before=before
        )


def test_epoch_milliseconds_and_chronological_message_limit():
    messages = [
        {"role": "user", "text": f"`Thing{index}`", "timestamp": 1791970000000 + index * 1000}
        for index in range(4)
    ]
    opts = ProjectLexiconOptions(collect=CollectOptions(max_chat_messages=2))
    ctx = build_project_lexicon(prior_messages=messages[::-1], before=1791970004000, options=opts)
    assert names(ctx) == {"Thing2", "Thing3"}


def test_gitlog_uses_strict_commit_cutoff_and_sanitizes(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, capture_output=True)
    for key, value in (("user.name", "Fixture"), ("user.email", "fixture@example.invalid")):
        subprocess.run(["git", "-C", str(tmp_path), "config", key, value], check=True)
    for date, message in (
        ("2026-10-10T10:00:00Z", "Improve `EarlierParser`"),
        ("2026-10-14T10:00:00Z", "Add `FutureParser`"),
    ):
        env = {**os.environ, "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date}
        subprocess.run(
            ["git", "-C", str(tmp_path), "commit", "--allow-empty", "-q", "-m", message],
            env=env,
            check=True,
        )
    ctx = build_project_lexicon(tmp_path, before="2026-10-12T00:00:00Z")
    assert "EarlierParser" in names(ctx)
    assert "FutureParser" not in names(ctx)


def test_forms_are_bounded_nonmutating_and_literal():
    ctx = ContextBundle(terms=[Term("useState"), Term("JSONParser"), Term("AuthProvider.tsx")])
    enhanced = enrich_project_forms(ctx)
    forms = {term.text: term.spoken_forms for term in enhanced.terms}
    assert "use state" in forms["useState"]
    assert "j s o n parser" in forms["JSONParser"]
    assert "jason parser" in forms["JSONParser"]
    assert "auth provider dot t s x" in forms["AuthProvider.tsx"]
    assert all(not term.spoken_forms for term in ctx.terms)
    assert to_dict(enrich_project_forms(enhanced)) == to_dict(enhanced)
    assert len(enrich_project_forms(ctx, max_forms=1).terms[1].spoken_forms) == 1


def test_prior_context_is_copied_sanitized_not_learned():
    ctx = ContextBundle(
        terms=[Term("KnownThing", ["known thing"]), Term("sk-testsecretvalue")],
        snippets=["api_key=HiddenValue\nUse KnownThing"],
    )
    result = build_project_lexicon(prior_context=ctx)
    assert names(result) == {"KnownThing"}
    assert "HiddenValue" not in json.dumps(to_dict(result))
    result.terms[0].spoken_forms.append("changed")
    assert ctx.terms[0].spoken_forms == ["known thing"]


def test_boost_names_rank_query_and_bound_size():
    ctx = ContextBundle(
        terms=[
            Term("OtherThing", weight=9),
            Term("useState", ["use state"], weight=1),
            Term("bad\nname"),
            Term("sk-testsecretvalue"),
        ]
    )
    assert ranked_boost_terms(ctx, query="state") == ["useState", "OtherThing"]
    assert ranked_boost_terms(ctx, top_n=0) == []
    assert ranked_boost_terms(ctx, max_chars=1) == []
    with pytest.raises(ValueError):
        ranked_boost_terms(ctx, top_n=513)


def test_phonetic_index_finds_spelling_distant_homophone():
    phones = {"queue": "k j u", "cue": "k j u", "unrelated": "z z z z"}
    ctx = ContextBundle(terms=[Term("queue", ["queue"]), Term("unrelated", ["unrelated"])])
    index = LexiconIndex(ctx, phonemize=lambda text: phones[text])
    matches = index.search("cue")
    assert [match.text for match in matches] == ["queue"]
    assert matches[0].distance == 0
    assert index.search("cue", top_k=0) == []


def test_nearest_ties_use_weight_then_exact_name():
    ctx = ContextBundle(
        terms=[Term("Second", ["same"], weight=2), Term("First", ["same"], weight=3)]
    )
    index = LexiconIndex(ctx, phonemize=lambda _: "s e m")
    assert [match.text for match in index.search("same")] == ["First", "Second"]


def test_missing_g2p_fails_closed():
    def fail(_):
        raise RuntimeError("unavailable")

    ctx = ContextBundle(terms=[Term("KnownThing")])
    index = LexiconIndex(ctx, phonemize=fail)
    assert not index.available and index.search("known thing") == []
    assert suggest(Transcript("known thing"), ctx, index=index).plain() == "known thing"


def test_stale_index_cannot_offer_previous_context():
    ctx = ContextBundle(terms=[Term("EarlierThing")])
    index = LexiconIndex(ctx, phonemize=lambda _: "a b c")
    with pytest.raises(ValueError, match="does not match"):
        suggest(
            Transcript("earlier thing"), ContextBundle(terms=[Term("CurrentThing")]), index=index
        )


def test_dutch_phonetic_backend_is_selected():
    ctx = ContextBundle(terms=[Term("useState")])
    index = LexiconIndex(ctx, config=LexiconConfig(language="nl"))
    assert index.available
    assert index.search("use state")[0].text == "useState"


@pytest.mark.parametrize(
    "heard, target",
    [
        ("use state", "useState"),
        ("jason parser", "JSONParser"),
        ("auth provider dot t s x", "AuthProvider.tsx"),
        ("h t t p client", "HTTPClient"),
    ],
)
def test_real_g2p_spoken_code_offered_without_rewrite(heard, target):
    ctx = ContextBundle(terms=[Term(target, weight=3)])
    text = f"Please rename {heard}, then stop."
    result = suggest(Transcript(text), ctx)
    assert target in alternatives(result)
    assert result.plain() == text
    assert "".join(span.heard for span in result.spans) == text
    assert result.phones is None
    assert all(span.best == span.heard for span in result.spans)


def test_correct_identifier_and_path_fragments_are_protected():
    ctx = ContextBundle(terms=[Term("useState"), Term("UseStates"), Term("AuthProvider")])
    text = "Keep useState in folder/AuthProvider and do not expand provider."
    result = suggest(Transcript(text), ctx)
    assert result.plain() == text
    assert not any(
        span.ambiguous
        and ("useState" in span.heard or "AuthProvider" in span.heard or span.heard == "provider")
        for span in result.spans
    )


def test_aligned_word_times_remain_actual_asr_times():
    ctx = ContextBundle(terms=[Term("useState")])
    transcript = Transcript(
        "use state", [WordHyp("use", 0.1, 0.3, 0.9), WordHyp("state", 0.3, 0.6, 0.9)]
    )
    result = suggest(transcript, ctx)
    span = next(span for span in result.spans if span.ambiguous)
    assert (span.start, span.end) == (0.1, 0.6)


def test_over_limit_text_preserved_and_bounded_index():
    ctx = ContextBundle(terms=[Term("useState"), Term("AuthProvider")])
    cfg = LexiconConfig(max_text_chars=10, max_terms=1)
    text = "use state " * 10
    assert suggest(Transcript(text), ctx, config=cfg).plain() == text
    index = LexiconIndex(ctx, config=cfg)
    assert {entry[0].text for entry in index._forms} == {"AuthProvider"}


@pytest.mark.parametrize(
    "change", [{"max_terms": 0}, {"max_distance": float("nan")}, {"max_span_words": 9}]
)
def test_invalid_configuration(change):
    with pytest.raises(ValueError):
        LexiconConfig(**change)


def test_zero_repository_read_budget():
    options = ProjectLexiconOptions(
        collect=replace(CollectOptions(), max_total_bytes=0), max_git_commits=0
    )
    assert build_project_lexicon(prior_context=ContextBundle(), options=options).terms == []


def test_message_input_bound_and_zero_snippet_budget():
    opts = ProjectLexiconOptions(collect=CollectOptions(max_paths=1, max_snippets=0))
    with pytest.raises(ValueError, match="collection limit"):
        build_project_lexicon(prior_messages=[{}, {}], before="2026-10-14T12:00:00Z", options=opts)
    ctx = ContextBundle(terms=[Term("KnownThing")], snippets=["Prior context"])
    assert build_project_lexicon(prior_context=ctx, options=opts).snippets == []
