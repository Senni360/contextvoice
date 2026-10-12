"""Security and selection regressions using synthetic sentinels only."""

import json
import os
import subprocess

import pytest

from contextvoice.context import CollectOptions, collect, to_dict


@pytest.mark.parametrize(
    "payload",
    [
        '{"api_key":\n "SecretSentinel",\n "visible": "SafeNeighbor"}',
        '{"client_secret": {"nested": ["SecretSentinel", {"value": "OtherSecret"}]}, "visible": "SafeNeighbor"}',
        '```json\n{"password":\n ["SecretSentinel"], "visible": "SafeNeighbor"}\n```',
        "password: |\n  SecretSentinel\n\n  OtherSecret\nvisible: SafeNeighbor",
        "settings:\n  password: >-\n    SecretSentinel\n    OtherSecret\n  visible: SafeNeighbor",
        "password:\n  nested:\n    - SecretSentinel\nvisible: SafeNeighbor",
        "password: SecretSentinel\n  OtherSecret\nvisible: SafeNeighbor",
        "password:\n  'nested': SecretSentinel\nvisible: SafeNeighbor",
        "password = '''\nSecretSentinel\nOtherSecret\n'''\nvisible = SafeNeighbor",
        '{"password": "SecretSentinel\\"OtherSecret", "visible": "SafeNeighbor"}',
    ],
)
def test_multiline_secrets_keep_safe_neighbor(payload):
    for bundle in (
        collect(markdown=payload),
        collect(
            chat=payload if not payload.startswith("{") else {"messages": [{"content": payload}]}
        ),
    ):
        encoded = json.dumps(to_dict(bundle))
        assert "SecretSentinel" not in encoded
        assert "OtherSecret" not in encoded
        assert "SafeNeighbor" in {term.text for term in bundle.terms}


def test_truncated_secret_fails_closed():
    bundle = collect(markdown='SafeNeighbor\npassword = """SecretSentinel\nOtherSecret')
    assert "SafeNeighbor" in {term.text for term in bundle.terms}
    assert "Secret" not in json.dumps(to_dict(bundle))


@pytest.mark.skipif(os.name != "nt", reason="Windows reparse-point regression")
def test_junctions_rejected_for_repo_root_children_and_explicit_inputs(tmp_path):
    root = tmp_path / "repo"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (root / "safe.py").write_text("SafeNeighbor = 1", encoding="utf-8")
    external = outside / "external.py"
    external.write_text("OutsideSentinel = 1", encoding="utf-8")
    link = root / "linked"
    result = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(outside)],
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, "Synthetic junction creation failed"
    try:
        bundle = collect(repo=root, markdown=[link / "external.py", str(link / "external.py")])
        encoded = json.dumps(to_dict(bundle))
        assert "OutsideSentinel" not in encoded
        assert "SafeNeighbor" in encoded
        with pytest.raises(ValueError, match="reparse"):
            collect(repo=link)
    finally:
        os.rmdir(link)  # Remove only this junction, never its target.


def test_single_term_budget_prefers_identifier_to_repeated_prose():
    bundle = collect(
        markdown="documentation " * 500 + "useState", options=CollectOptions(max_terms=1)
    )
    assert [term.text for term in bundle.terms] == ["useState"]


def test_source_comments_strings_and_docstrings_are_not_identifiers(tmp_path):
    (tmp_path / "core.py").write_text(
        "# ProseNoise " * 50 + '\n"""DocumentationNoise FakeClass."""\n'
        'class HTTPClient:\n    endpoint = "https://AvatarNoise.example/URLNoise"\n'
        "    def send_request(self):\n        return self.endpoint\n"
        '"""__all__ = ["FakeExport"]"""\n',
        encoding="utf-8",
    )
    terms = {term.text for term in collect(repo=tmp_path).terms}
    assert {"HTTPClient", "send_request"} <= terms
    assert not terms & {
        "ProseNoise",
        "DocumentationNoise",
        "FakeClass",
        "AvatarNoise",
        "URLNoise",
        "FakeExport",
    }


def test_public_exports_preserve_common_names_and_exact_case(tmp_path):
    package = tmp_path / "src"
    package.mkdir()
    (package / "__init__.py").write_text(
        '__all__ = ["Context", "Text", "fixture"]\nfrom .core import Request as Request\n',
        encoding="utf-8",
    )
    (package / "api.ts").write_text(
        'export { createServer, defineConfig } from "./server";\n'
        "export const ZodString = makeSchema();\nexports.application = app;\n",
        encoding="utf-8",
    )
    terms = {term.text for term in collect(repo=tmp_path).terms}
    assert {
        "Context",
        "Text",
        "fixture",
        "Request",
        "createServer",
        "defineConfig",
        "ZodString",
        "application",
    } <= terms


def test_generated_files_and_headers_have_explicit_opt_in(tmp_path):
    for name, content in {
        "bundle.min.js": "MinifiedNoise = 1",
        "api.generated.ts": "GeneratedNoise = 1",
        "api.py": "# Automatically generated; do not edit\nGeneratedHeaderNoise = 1",
        "core.py": "SafeNeighbor = 1",
    }.items():
        (tmp_path / name).write_text(content, encoding="utf-8")
    normal = json.dumps(to_dict(collect(repo=tmp_path)))
    assert "SafeNeighbor" in normal and "Noise" not in normal
    opted_in = {
        term.text
        for term in collect(repo=tmp_path, options=CollectOptions(include_generated=True)).terms
    }
    assert {"MinifiedNoise", "GeneratedNoise", "GeneratedHeaderNoise"} <= opted_in


def test_file_and_path_caps_prioritize_source_over_docs_and_playground(tmp_path):
    for directory, text in (("docs", "ProseNoise"), ("playground", "DummyNoise")):
        (tmp_path / directory).mkdir()
        for i in range(20):
            (tmp_path / directory / f"a{i:02}.py").write_text(text + " = 1", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src/core.py").write_text("class APIRouter: pass", encoding="utf-8")
    bundle = collect(repo=tmp_path, options=CollectOptions(max_files=2, max_paths=8))
    assert "APIRouter" in {term.text for term in bundle.terms}


def test_source_budget_preserves_bounded_docs_and_recent_chat(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "docs").mkdir()
    for i in range(20):
        (tmp_path / "src" / f"a{i}.py").write_text(f"class SourceType{i}: pass", encoding="utf-8")
        (tmp_path / "docs" / f"a{i}.md").write_text(f"DocType{i}", encoding="utf-8")
    bundle = collect(
        repo=tmp_path,
        chat=["OldThing", "RecentThing"],
        options=CollectOptions(max_files=10, max_chat_messages=1),
    )
    sources = {source for term in bundle.terms for source in term.source.split(";")}
    assert sum(source.startswith("repo:docs/") for source in sources) == 1
    assert sum(source.startswith("repo:src/") for source in sources) == 9
    assert "RecentThing" in {term.text for term in bundle.terms}
    assert "OldThing" not in json.dumps(to_dict(bundle))


def test_low_relevance_declaration_cannot_promote_source_local(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src/core.py").write_text(
        "class WantedClass: pass\ndummyNoise = helper()\n", encoding="utf-8"
    )
    (tmp_path / "tests/test_api.ts").write_text("export class dummyNoise {}", encoding="utf-8")
    bundle = collect(repo=tmp_path, options=CollectOptions(max_terms=1))
    assert bundle.terms[0].text == "WantedClass"


def test_dense_source_keeps_current_context_docs_and_filename(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "src/AuthProvider.py").write_text(
        "\n".join(f"class PublicType{i}: pass" for i in range(100)), encoding="utf-8"
    )
    (tmp_path / "docs/guide.md").write_text("RepoDocCue", encoding="utf-8")
    options = CollectOptions(max_terms=20)
    first = collect(
        repo=tmp_path, markdown="CurrentPlanCue", chat="CurrentChatCue", options=options
    )
    second = collect(
        repo=tmp_path, markdown="CurrentPlanCue", chat="CurrentChatCue", options=options
    )
    assert to_dict(first) == to_dict(second)
    assert len(first.terms) == 20
    assert {"AuthProvider.py", "RepoDocCue", "CurrentPlanCue", "CurrentChatCue"} <= {
        term.text for term in first.terms
    }


def test_type_annotations_do_not_declare_following_language_keywords(tmp_path):
    (tmp_path / "core.py").write_text(
        "class Context:\n    factory: type\n\n    def events(self):\n        yield Context\n",
        encoding="utf-8",
    )
    terms = {term.text for term in collect(repo=tmp_path).terms}
    assert {"Context", "events"} <= terms
    assert not terms & {"def", "yield", "class"}
