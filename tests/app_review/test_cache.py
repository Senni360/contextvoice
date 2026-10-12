"""Boundary behavior beyond the app owner's cache tests."""

import os

import pytest

from contextvoice.app.context_cache import ContextCache
from contextvoice.types import ContextBundle, Term


def test_collection_time_consumes_ttl_and_all_nested_fields_are_isolated():
    clock = [10.0]
    source = ContextBundle([Term("original", ["spoken"], source="repo")], ["snippet"], "summary")
    calls = []

    def collect():
        calls.append(True)
        clock[0] += 6
        return source

    cache = ContextCache(10, clock=lambda: clock[0])
    first, status = cache.get(collect, collect)
    assert status == "miss"
    first.terms[0].spoken_forms.append("poison")
    first.snippets.append("poison")
    first.summary = "poison"
    second, status = cache.get(collect, collect)
    assert status == "hit"
    assert second.terms[0].spoken_forms == ["spoken"]
    assert second.snippets == ["snippet"]
    assert second.summary == "summary"
    clock[0] = 20
    assert cache.get(collect, collect)[1] == "miss"
    assert len(calls) == 2


def test_stat_preserving_explicit_edit_expires_at_exact_ttl(tmp_path):
    file = tmp_path / "context.md"
    file.write_text("first", encoding="utf-8")
    original = file.stat()
    clock = [0.0]
    collect = lambda: ContextBundle(summary=file.read_text(encoding="utf-8"))
    cache = ContextCache(2, clock=lambda: clock[0])
    assert cache.get(collect, collect, markdown=[file])[0].summary == "first"
    file.write_text("other", encoding="utf-8")
    os.utime(file, ns=(original.st_atime_ns, original.st_mtime_ns))
    assert cache.get(collect, collect, markdown=[file])[0].summary == "first"
    clock[0] = 2
    assert cache.get(collect, collect, markdown=[file])[0].summary == "other"


def test_linked_worktree_common_ref_change_invalidates(tmp_path):
    root = tmp_path / "worktree"
    root.mkdir()
    common = tmp_path / "common"
    private = common / "worktrees" / "review"
    private.mkdir(parents=True)
    (root / ".git").write_text(f"gitdir: {private}\n", encoding="utf-8")
    (private / "commondir").write_text("../..\n", encoding="utf-8")
    (private / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    ref = common / "refs" / "heads" / "main"
    ref.parent.mkdir(parents=True)
    ref.write_text("old", encoding="utf-8")
    collect = lambda: ContextBundle(summary=ref.read_text(encoding="utf-8"))
    cache = ContextCache(100)
    assert cache.get(collect, collect, repo=root)[1] == "miss"
    assert cache.get(collect, collect, repo=root)[1] == "hit"
    ref.write_text("new-longer", encoding="utf-8")
    bundle, status = cache.get(collect, collect, repo=root)
    assert (bundle.summary, status) == ("new-longer", "miss")


def test_refresh_failure_then_valid_collection_cannot_revive_old_entry():
    cache = ContextCache(100)
    collector = lambda: None
    assert cache.get(collector, lambda: ContextBundle(summary="old"))[1] == "miss"
    with pytest.raises(TypeError):
        cache.get(collector, lambda: "invalid", refresh=True)
    assert not cache.entries
    result, status = cache.get(collector, lambda: ContextBundle(summary="new"))
    assert (result.summary, status) == ("new", "miss")


def test_lru_hits_promote_entry_instead_of_fifo():
    cache = ContextCache(100, max_entries=2)
    collect = lambda: ContextBundle()
    for name in ("a", "b", "a", "c"):
        cache.get(collect, collect, repo=name)
    assert cache.get(collect, collect, repo="a")[1] == "hit"
    assert cache.get(collect, collect, repo="b")[1] == "miss"
