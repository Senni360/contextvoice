"""Monotonic review-pack exclusion and storage contract using public fixtures."""

import pytest

from contextvoice.group_a.eval.io import read_json, require_output, write_json
from contextvoice.group_a.eval.protocol import review_exclusions


def test_rebuilt_pack_preserves_all_old_exclusions(tmp_path):
    output, reviews = tmp_path / "output", tmp_path / "reviews"
    pack = reviews / "pack.json"
    write_json(pack, {"clips": [{"id": "a"}, {"id": "b"}]})
    ids, history = review_exclusions(output, reviews)
    assert ids == {"a", "b"} and len(history) == 1
    write_json(pack, {"clips": [{"id": "b"}, {"id": "c"}]})
    ids, history = review_exclusions(output, reviews)
    assert ids == {"a", "b", "c"} and len(history) == 2
    assert set(read_json(output / "review-exclusion-history.json")["ids"]) == ids


def test_archive_pack_ids_are_excluded(tmp_path):
    reviews = tmp_path / "reviews"
    write_json(reviews / "archive/pack-old.json", {"clips": [{"id": "prior"}]})
    write_json(reviews / "pack.json", {"clips": [{"id": "current"}]})
    ids, _ = review_exclusions(tmp_path / "output", reviews)
    assert ids == {"prior", "current"}


def test_output_path_escape_rejected(tmp_path):
    root = tmp_path / "allowed"
    assert require_output(root / "sub/result.json", root).is_relative_to(root)
    with pytest.raises(ValueError, match="output_outside_assigned_private_directory"):
        require_output(root / "../outside.json", root)
