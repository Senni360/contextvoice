"""Security and selection regressions using synthetic sentinels only."""

import json
import os
import subprocess

import pytest

from contextvoice.context import collect, to_dict


@pytest.mark.parametrize(
    "payload",
    [
        '{"api_key":\n "SecretSentinel",\n "visible": "SafeNeighbor"}',
        '{"client_secret": {"nested": ["SecretSentinel", {"value": "OtherSecret"}]}, "visible": "SafeNeighbor"}',
        '```json\n{"password":\n ["SecretSentinel"], "visible": "SafeNeighbor"}\n```',
        "password: |\n  SecretSentinel\n\n  OtherSecret\nvisible: SafeNeighbor",
        "settings:\n  password: >-\n    SecretSentinel\n    OtherSecret\n  visible: SafeNeighbor",
        "password:\n  nested:\n    - SecretSentinel\nvisible: SafeNeighbor",
        "password = '''\nSecretSentinel\nOtherSecret\n'''\nvisible = SafeNeighbor",
        '{"password": "SecretSentinel\\\"OtherSecret", "visible": "SafeNeighbor"}',
    ],
)
def test_multiline_secrets_keep_safe_neighbor(payload):
    for bundle in (collect(markdown=payload), collect(chat=payload if not payload.startswith("{") else {"messages": [{"content": payload}]})):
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
