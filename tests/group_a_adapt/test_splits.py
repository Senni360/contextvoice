from contextvoice.group_a.adapt.data import review_exclusions, split_rows, write_json


def item(identifier, date, split="dev", sha=None):
    return {"id": identifier, "date": date, "split": split, "audio_sha256": sha or identifier,
            "source": "handy", "duration_s": 10, "transcription_text": "synthetic fixture"}


def test_date_test_review_and_duplicate_audio_exclusions():
    source = [item(str(i), f"2026-09-{i + 1:02d}") for i in range(10)]
    source += [item("test", "2026-09-30", "test", "0"),
               item("review-copy", "2026-09-02", sha="review-hash"),
               item("validation-copy", "2026-09-02", sha="9")]
    out = split_rows(source, {"1"}, {"review-hash"})
    assert {r["id"] for r in out["train"]} == {str(i) for i in range(2, 8)}
    assert {r["id"] for r in out["validation"]} == {"8", "9"}
    assert [r["id"] for r in out["test"]] == ["test"]
    assert not ({r["audio_sha256"] for r in out["train"]} & {r["audio_sha256"] for r in out["validation"] + out["test"]})


def test_review_id_and_hash(tmp_path):
    path = tmp_path / "pack.json"
    write_json(path, {"clips": [{"id": "a", "metadata": {"audio_sha256": "hash"}}]})
    assert review_exclusions([path]) == ({"a"}, {"hash"})
