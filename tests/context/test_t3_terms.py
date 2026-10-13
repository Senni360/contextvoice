from contextvoice.context.t3 import T3Message, collect_t3_messages


def inventory(messages, **options):
    return {t.text: t for t in collect_t3_messages(messages, **options).terms}


def test_plain_words_fail_closed_but_observed_entities_and_code_survive():
    terms = inventory(
        [
            {
                "role": "user",
                "text": "Background Users mode ro GB env docs UTC whisper Whisper T3 EmbeddingGemma `mode` readOnly query_only AuthProvider.tsx",
            }
        ]
    )
    assert {
        "Whisper",
        "T3",
        "EmbeddingGemma",
        "mode",
        "readOnly",
        "query_only",
        "AuthProvider.tsx",
    } <= terms.keys()
    assert not {"Background", "Users", "ro", "GB", "env", "docs", "UTC"} & terms.keys()
    assert "mode" not in inventory([{"role": "user", "text": "mode mode mode"}])
    assert "whisper" not in inventory([{"role": "user", "text": "please whisper quietly"}])
    observed = inventory(
        [{"role": "user", "text": "use whisper for audio with embedding gemma 2 and t3"}]
    )
    assert {"whisper", "embedding gemma 2", "t3"} <= observed.keys()
    assert not {"Whisper", "EmbeddingGemma", "T3"} & observed.keys()


def test_dynamic_account_and_path_code_removed_basenames_preserved(monkeypatch):
    monkeypatch.setenv("USERNAME", "DifferentAccount")
    terms = inventory(
        [
            {
                "role": "user",
                "text": r"`C:\Users\DifferentAccount\src\AuthProvider.tsx` docs/HTTPClient.ts `DifferentAccount` /home/OtherAccount/cache/readOnly.py",
            }
        ],
        project_path="/home/OtherAccount/project",
    )
    assert {"AuthProvider.tsx", "HTTPClient.ts", "readOnly.py"} <= terms.keys()
    assert not {"DifferentAccount", "OtherAccount", "Users", "src", "docs", "cache"} & terms.keys()


def test_multiple_bare_paths_and_code_paths_with_spaces():
    terms = inventory(
        [
            {
                "role": "user",
                "text": r"C:\Users\DifferentAccount\myProject\one.py D:\otherProject\two.py:12:3 `D:\thirdProject\folder with spaces\three.py` docs/four.ts src/five.py",
            }
        ]
    )
    assert {"one.py", "two.py", "three.py", "four.ts", "five.py"} <= terms.keys()
    assert (
        not {"myProject", "otherProject", "thirdProject", "DifferentAccount", "docs", "src"}
        & terms.keys()
    )


def test_recurrence_counts_distinct_messages_and_prioritizes_user():
    duplicate = {"role": "assistant", "message_id": "a", "text": "HTTPClient " * 100}
    once = inventory([duplicate])["HTTPClient"].weight
    assert inventory([duplicate, duplicate])["HTTPClient"].weight == once
    assert inventory([{"role": "user", "text": "HTTPClient"}])["HTTPClient"].weight > once
    recurrent = inventory(
        [{"role": "user", "message_id": str(i), "text": "HTTPClient"} for i in range(3)]
    )
    assert (
        recurrent["HTTPClient"].weight
        > inventory([{"role": "user", "text": "HTTPClient"}])["HTTPClient"].weight
    )


def test_bounded_sanitized_shared_object_and_mapping_inputs():
    bundle = collect_t3_messages(
        [
            T3Message("tool", "ForbiddenTerm"),
            T3Message("user", "API_KEY=topsecret\nUse `mode` and Whisper"),
        ]
    )
    assert "topsecret" not in " ".join(bundle.snippets)
    assert "ForbiddenTerm" not in {t.text for t in bundle.terms}
    assert not collect_t3_messages([{"role": "user", "text": "Whisper"}], max_messages=0).terms
    terms = inventory(
        [{"role": "user", "text": "OldIdentifier"}, {"role": "user", "text": "NewIdentifier"}],
        max_messages=1,
    )
    assert "NewIdentifier" in terms and "OldIdentifier" not in terms
