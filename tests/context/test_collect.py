from pathlib import Path

import pytest

from contextvoice.context import (
    CollectOptions,
    collect,
    from_dict,
    load_context,
    save_context,
    spoken_forms,
    to_dict,
)


def write(root, name, text):
    target = root / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return target


def terms(bundle):
    return {term.text: term for term in bundle.terms}


def test_repo_markdown_chat_preserve_exact_identifiers(tmp_path):
    write(tmp_path, "src/AuthProvider.tsx", "export function useAuthState() { return HTTPClient; }")
    plan = write(tmp_path, "PLAN.md", "Replace `snake_case` with `useState` in AuthProvider.tsx.")
    bundle = collect(repo=tmp_path, markdown=[plan], chat="Claude needs useAuthState")
    found = terms(bundle)
    assert {
        "AuthProvider.tsx",
        "useAuthState",
        "HTTPClient",
        "snake_case",
        "useState",
        "Claude",
    } <= found.keys()
    assert found["AuthProvider.tsx"].kind == "file"
    assert "repo:src/AuthProvider.tsx" in found["useAuthState"].source
    assert "use auth state" in found["useAuthState"].spoken_forms
    assert bundle.snippets and "useAuthState" in bundle.summary


@pytest.mark.parametrize(
    "text, expected",
    [
        ("useState", "use state"),
        ("snake_case", "snake case"),
        ("getHTTPResponse", "get h t t p response"),
        ("HTTPServer", "h t t p server"),
        ("AuthProvider.tsx", "auth provider dot t s x"),
        ("config.py", "config dot p y"),
        ("HTTP", "h t t p"),
        ("parseURL2Value", "parse u r l 2 value"),
    ],
)
def test_spoken_forms(text, expected):
    assert expected in spoken_forms(text)


def test_ignore_binaries_secrets_and_gitignore(tmp_path):
    for folder in (".git", "node_modules", ".venv", "build", "secret-store"):
        write(tmp_path, f"{folder}/ForbiddenTerm.py", "ForbiddenTerm")
    write(tmp_path, ".env", "PASSWORD=ForbiddenTerm")
    write(tmp_path, "credentials.json", '{"ForbiddenTerm": 1}')
    write(tmp_path, "asset.png", "ForbiddenTerm")
    write(tmp_path, "binary.py", "ForbiddenTerm\x00")
    write(tmp_path, ".gitignore", "ignored/\n*.generated.ts\n")
    write(tmp_path, "ignored/no.py", "ForbiddenTerm")
    write(tmp_path, "api.generated.ts", "ForbiddenTerm")
    write(tmp_path, "src/.gitignore", "private.py\n")
    write(tmp_path, "src/private.py", "ForbiddenTerm")
    write(tmp_path, "src/visible.py", 'SafeThing = 1\nAPI_KEY="ForbiddenTerm"\n')
    bundle = collect(repo=tmp_path)
    assert "SafeThing" in terms(bundle)
    assert "ForbiddenTerm" not in str(to_dict(bundle))


def test_gitignore_negation_and_custom_ignore(tmp_path):
    write(tmp_path, ".gitignore", "*.ts\n!KeepThing.ts\n")
    write(tmp_path, "SkipThing.ts", "SkipThing")
    write(tmp_path, "KeepThing.ts", "KeepThing")
    write(tmp_path, "GeneratedThing.py", "GeneratedThing")
    result = terms(collect(repo=tmp_path, options=CollectOptions(ignore=("Generated*",))))
    assert "KeepThing" in result
    assert "SkipThing" not in result and "GeneratedThing" not in result


def test_symlink_does_not_escape_repo(tmp_path):
    outside = tmp_path.parent / (tmp_path.name + "-outside.py")
    outside.write_text("OutsideSecretThing", encoding="utf-8")
    try:
        (tmp_path / "linked.py").symlink_to(outside)
    except OSError:
        pytest.skip("Windows symlink privilege unavailable")
    assert "OutsideSecretThing" not in terms(collect(repo=tmp_path))


@pytest.mark.parametrize(
    "chat",
    [
        {
            "messages": [
                {"role": "user", "content": "EarlierThing"},
                {"role": "assistant", "content": [{"type": "text", "text": "LatestThing"}]},
            ]
        },
        {
            "chat_messages": [
                {"sender": "human", "text": "EarlierThing"},
                {"sender": "assistant", "text": "LatestThing"},
            ]
        },
        [
            {"type": "user", "message": {"role": "user", "content": "EarlierThing"}},
            {"type": "assistant", "message": {"role": "assistant", "content": "LatestThing"}},
        ],
        "EarlierThing\nLatestThing",
        '{"role":"user","content":"EarlierThing"}\n{"role":"assistant","content":"LatestThing"}',
    ],
)
def test_chat_formats_and_recency(chat):
    result = terms(collect(chat=chat))
    assert result["LatestThing"].weight > result["EarlierThing"].weight


def test_chat_excludes_metadata_tools_and_credentials():
    chat = {
        "title": "MetadataThing",
        "messages": [
            {"role": "system", "content": "ForbiddenThing"},
            {"role": "tool", "content": "ForbiddenThing"},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "input": {"text": "ForbiddenThing"}},
                    {"type": "thinking", "thinking": "ForbiddenThing"},
                    {"type": "text", "text": 'VisibleThing\napiKey="ForbiddenThing"'},
                ],
            },
        ],
    }
    bundle = collect(chat=chat)
    assert "VisibleThing" in terms(bundle)
    assert "ForbiddenThing" not in str(to_dict(bundle))
    assert "MetadataThing" not in terms(bundle)


def test_chat_caps_count_messages_not_content_blocks():
    chat = {
        "messages": [
            {"content": "ObsoleteThing"},
            {
                "content": [
                    {"type": "text", "text": "LatestThing"},
                    {"type": "text", "text": "AdditionalThing"},
                ]
            },
        ]
    }
    found = terms(collect(chat=chat, options=CollectOptions(max_chat_messages=1)))
    assert {"LatestThing", "AdditionalThing"} <= found.keys()
    assert "ObsoleteThing" not in found


def test_claude_empty_content_falls_back_to_text():
    found = terms(collect(chat={"chat_messages": [{"content": [], "text": "VisibleThing"}]}))
    assert "VisibleThing" in found


def test_frequency_and_rarity():
    found = terms(
        collect(markdown=["AlphaThing AlphaThing AlphaThing BetaThing useState QuantumFlux"])
    )
    assert found["AlphaThing"].weight > found["BetaThing"].weight
    assert found["QuantumFlux"].weight > found["useState"].weight


def test_qualified_code_identifiers_and_common_acronyms(tmp_path):
    write(tmp_path, "api.ts", "HTTPClient.useState(API); AlphaThing-BetaThing;")
    found = terms(collect(repo=tmp_path))
    assert {"HTTPClient", "useState", "API", "AlphaThing", "BetaThing"} <= found.keys()
    assert "a p i" in found["API"].spoken_forms


def test_plain_secret_redaction_and_strict_secret_paths(tmp_path):
    path = write(tmp_path, ".env.local", "ForbiddenThing")
    bundle = collect(
        markdown=[path, "VisibleThing\ntoken='ForbiddenThing'\nsecret='ForbiddenThing'"],
        chat="Bearer ForbiddenThing\nVisibleThing",
    )
    assert "VisibleThing" in terms(bundle)
    assert "ForbiddenThing" not in str(to_dict(bundle))


def test_deterministic_caps(tmp_path):
    for name in ("z.py", "b.py", "a.py"):
        write(tmp_path, name, "ZebraThing AlphaThing BetaThing")
    options = CollectOptions(
        max_files=1, max_terms=2, max_chat_messages=1, max_snippets=1, snippet_chars=12
    )
    first = collect(repo=tmp_path, chat=["ObsoleteThing", "LatestThing"], options=options)
    second = collect(repo=tmp_path, chat=["ObsoleteThing", "LatestThing"], options=options)
    assert to_dict(first) == to_dict(second)
    assert len(first.terms) == 2
    assert first.snippets == ["LatestThing"]
    assert "ObsoleteThing" not in str(to_dict(first))
    assert all("repo:z.py" not in term.source for term in first.terms)


def test_resource_byte_limits_and_zero_caps(tmp_path):
    write(tmp_path, "test.py", "EarlyThing " + " " * 100 + "LateThing")
    bundle = collect(repo=tmp_path, options=CollectOptions(max_file_bytes=11))
    assert "EarlyThing" in terms(bundle) and "LateThing" not in terms(bundle)
    assert collect(repo=tmp_path, options=CollectOptions(max_files=0)).terms == []
    assert collect(markdown="Thing", options=CollectOptions(max_terms=0)).terms == []
    assert collect(chat="Thing", options=CollectOptions(max_chat_messages=0)).terms == []
    assert collect(markdown="Thing", options=CollectOptions(max_total_bytes=0)).terms == []
    assert collect(markdown="Thing", options=CollectOptions(max_snippets=0)).snippets == []


def test_explicit_context_has_priority_over_repo_read_budget(tmp_path):
    write(tmp_path, "large.py", "RepoThing " * 1000)
    found = terms(
        collect(repo=tmp_path, chat="RecentThing", options=CollectOptions(max_total_bytes=11))
    )
    assert "RecentThing" in found
    assert "RepoThing" not in found


def test_truncated_chat_json_is_not_treated_as_message_text():
    chat = '{"messages": [{"content": "VisibleThing"}], "metadata": "ForbiddenThing"}'
    with pytest.raises(ValueError, match="truncated chat JSON"):
        collect(chat=chat, options=CollectOptions(max_file_bytes=20))


def test_context_roundtrip_and_minimal_manifest_schema(tmp_path):
    bundle = collect(markdown="Use AuthProvider.tsx and useState", chat="Claude")
    bundle.terms[0].ipa = "test ipa"
    path = save_context(bundle, tmp_path / "nested/context.json")
    assert to_dict(load_context(path)) == to_dict(bundle)
    minimal = from_dict({"terms": [{"text": "useState", "spoken_forms": ["use state"]}]})
    assert minimal.terms[0].weight == 1.0 and minimal.summary == ""


@pytest.mark.parametrize(
    "value",
    [
        [],
        {"terms": "wrong"},
        {"summary": 5},
        {"snippets": [2]},
        {"terms": [{"text": "term", "weight": float("nan")}]},
        {"terms": [{"text": "term", "weight": -1}]},
        {"terms": [{"text": "term", "spoken_forms": "wrong"}]},
        {"terms": [{"text": "term", "kind": "wrong"}]},
        {"terms": [{"text": "term", "kind": []}]},
    ],
)
def test_invalid_context_schema(value):
    with pytest.raises(ValueError):
        from_dict(value)


def test_paths_and_empty_inputs(tmp_path):
    assert collect().terms == []
    path = write(tmp_path, "chat.json", '{"messages":[{"content":"VisibleThing"}]}')
    assert "VisibleThing" in terms(collect(chat=str(path)))
    with pytest.raises(FileNotFoundError):
        collect(markdown=[Path(tmp_path / "missing.md")])
    with pytest.raises(ValueError):
        collect(repo=tmp_path / "missing")
    with pytest.raises(ValueError):
        CollectOptions(max_terms=-1)
