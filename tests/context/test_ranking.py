from dataclasses import asdict

import numpy as np
import pytest

from contextvoice.context.ranking import ContextRanker, merge_contexts, rank_context
from contextvoice.types import ContextBundle, Term


class Encoder:
    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(list(texts))
        return np.array([[1, int("AuthProvider" in t), 0.5] for t in texts], dtype=np.float32)


def test_recent_identifier_beats_large_repo_prior_without_mutation():
    ctx = ContextBundle(
        [
            Term("argument", weight=100, source="repo:README.md"),
            Term("AuthProvider", ["auth provider"], 0.1, source="repo:src/auth.ts"),
            Term("AuthProviderFactory", weight=20),
        ],
        ["a snippet"],
        "project",
    )
    before = asdict(ctx)
    ranked = rank_context(ctx, "Fix AuthProvider", 1, service=ContextRanker(backend="lexical"))
    assert ranked.terms[0].text == "AuthProvider"
    ranked.terms[0].spoken_forms.append("changed")
    assert asdict(ctx) == before
    assert ranked.summary == ctx.summary and ranked.snippets == ctx.snippets


def test_cached_results_are_isolated_from_caller_mutation():
    ctx = ContextBundle([Term("AuthProvider", ["auth provider"])], ["prior text"], "summary")
    ranker = ContextRanker(backend="lexical")
    first = ranker.rank_context(ctx, "AuthProvider")
    first.terms[0].spoken_forms.append("mutated")
    first.snippets.append("mutated")
    repeated = ranker.rank_context(ctx, "AuthProvider")
    assert repeated.terms[0].spoken_forms == ["auth provider"]
    assert repeated.snippets == ["prior text"]
    assert ranker.last_stats.cached_result


def test_files_alias_diff_and_union():
    repo = ContextBundle([Term("noise", weight=100), Term("authCache", source="repo:src/auth.ts")])
    live = ContextBundle([Term("SessionToken", ["session token"], source="chat:4")])
    ranker = ContextRanker(backend="lexical")
    assert (
        ranker.rank_context(repo, top_k=1, recent_files=["src/auth.ts"]).terms[0].text
        == "authCache"
    )
    ranked = ranker.rank_context(repo, "fix session token", 1, live_context=live)
    assert ranked.terms[0].text == "SessionToken"
    assert (
        ranker.rank_context(repo, top_k=1, diff="+ authCache.clear()").terms[0].text == "authCache"
    )
    assert {t.text for t in ranked.terms} <= {t.text for t in repo.terms + live.terms}


def test_merge_keeps_case_and_sources():
    a = ContextBundle([Term("Type", ["type"], 2, source="repo:a"), Term("type")])
    b = ContextBundle([Term("Type", ["tee y p e"], 1, source="chat:1")])
    combined = merge_contexts(a, b)
    assert [t.text for t in combined.terms] == ["Type", "type"]
    assert combined.terms[0].source == "repo:a;chat:1"
    assert combined.terms[0].spoken_forms == ["type", "tee y p e"]


def test_cache_query_and_incremental_candidate_changes():
    encoder = Encoder()
    ranker = ContextRanker(encoder=encoder)
    ctx = ContextBundle([Term("AuthProvider"), Term("other")])
    ranker.rank_context(ctx, "authentication", 1)
    assert ranker.last_stats.encoded == 3
    ranker.rank_context(ctx, "authentication", 2)
    assert ranker.last_stats.encoded == 0 and ranker.last_stats.cache_hits == 3
    ranker.rank_context(ctx, "new query", 1)
    assert ranker.last_stats.encoded == 1
    ctx.terms[1].source = "repo:updated.ts"
    ranker.rank_context(ctx, "new query", 1)
    assert ranker.last_stats.encoded == 1
    assert len(encoder.calls) == 3


def test_persistent_cache_survives_restart(tmp_path):
    path = tmp_path / "cache.sqlite3"
    encoder = Encoder()
    ctx = ContextBundle([Term("AuthProvider")])
    first = ContextRanker(encoder=encoder, cache_path=path)
    first.rank_context(ctx, "auth")
    first.close()
    second = ContextRanker(encoder=encoder, cache_path=path)
    second.rank_context(ctx, "auth")
    assert second.last_stats.encoded == 0
    assert len(encoder.calls) == 1
    second.close()


def test_partial_encoding_checkpoint_survives_gpu_contention(tmp_path):
    from filelock import Timeout

    class InterruptedEncoder(Encoder):
        def encode(self, texts):
            if len(self.calls) == 1:
                self.calls.append([])
                raise Timeout("gpu.lock")
            return super().encode(texts)

    # 513 unique inputs cross the production checkpoint boundary of 512.
    encoder = InterruptedEncoder()
    ctx = ContextBundle([Term(f"candidate{i}") for i in range(512)])
    path = tmp_path / "checkpoint.sqlite3"
    first = ContextRanker(encoder=encoder, cache_path=path)
    first.rank_context(ctx, "query")
    assert first.last_stats.fallback_reason == "Timeout"
    first.close()
    resumed = ContextRanker(encoder=encoder, cache_path=path)
    resumed.rank_context(ctx, "query")
    assert resumed.last_stats.backend == "embeddinggemma-2"
    assert resumed.last_stats.cache_hits == 512
    assert resumed.last_stats.encoded == 1
    resumed.close()


@pytest.mark.parametrize("mode", ["raise", "nan", "zero", "shape"])
def test_model_failure_is_lexical_and_does_not_leak_exception(mode):
    class BadEncoder:
        def encode(self, texts):
            if mode == "raise":
                raise RuntimeError("secret-token")
            if mode == "shape":
                return np.ones((1, 2))
            return np.full((len(texts), 2), np.nan if mode == "nan" else 0)

    ctx = ContextBundle([Term("noise", weight=100), Term("AuthProvider")])
    ranker = ContextRanker(encoder=BadEncoder())
    ranked = ranker.rank_context(ctx, "fix AuthProvider", 1)
    assert ranked.terms[0].text == "AuthProvider"
    assert ranker.last_stats.backend == "lexical"
    assert ranker.last_stats.fallback_reason in {"RuntimeError", "ValueError"}


def test_determinism_order_budget_and_empty_context():
    ranker = ContextRanker(backend="lexical", cache_size=1)
    ctx = ContextBundle([Term("b", weight=4), Term("a", weight=4), Term("b", weight=2)])
    result = ranker.rank_context(ctx, "", 64)
    assert [t.text for t in result.top_terms(64)] == ["b", "a"]
    assert ranker.rank_context(ctx, "", 0).terms == []
    assert ranker.rank_context(ContextBundle(), "query").terms == []
    for bad in [-1, True, 2.5]:
        with pytest.raises(ValueError):
            ranker.rank_context(ctx, top_k=bad)


def test_bounded_cache_and_no_substring_exact_boost():
    ranker = ContextRanker(encoder=Encoder(), cache_size=2)
    ctx = ContextBundle([Term("Auth"), Term("AuthProvider")])
    assert ranker.rank_context(ctx, "AuthProvider", 1).terms[0].text == "AuthProvider"
    assert len(ranker._cache) <= 2


def test_local_missing_checkpoint_falls_back_without_network(tmp_path):
    ranker = ContextRanker(model_path=tmp_path)
    ranked = ranker.rank_context(ContextBundle([Term("AuthProvider")]), "AuthProvider")
    assert len(ranked.terms) == 1
    assert ranker.last_stats.fallback_reason == "FileNotFoundError"


def test_cache_only_never_encodes_and_retries_newly_prepared_vectors(tmp_path):
    path = tmp_path / "cache-only.sqlite3"
    ctx = ContextBundle([Term("AuthProvider"), Term("other")])
    encoder = Encoder()
    prepared = ContextRanker(encoder=encoder, cache_path=path)
    prepared.rank_context(ctx, "auth")
    prepared.close()
    calls = len(encoder.calls)
    reader = ContextRanker(encoder=encoder, cache_path=path, cache_only=True)
    reader.rank_context(ctx, "auth")
    assert reader.last_stats.backend == "embeddinggemma-2"
    assert reader.last_stats.cache_hits == 3
    assert reader.last_stats.encoded == 0
    reader.rank_context(ctx, "new query")
    assert reader.last_stats.fallback_reason == "MissingEmbeddings"
    assert reader.last_stats.cache_hits == 2
    assert reader.last_stats.cache_misses == 1
    assert len(encoder.calls) == calls
    reader.rank_context(ctx, "new query")
    assert reader.last_stats.cached_result
    assert reader.last_stats.fallback_reason == "MissingEmbeddings"
    assert len(encoder.calls) == calls
    writer = ContextRanker(encoder=encoder, cache_path=path)
    writer.rank_context(ctx, "new query")
    writer.close()
    reader.rank_context(ctx, "new query")
    assert reader.last_stats.backend == "embeddinggemma-2"
    assert reader.last_stats.encoded == 0
    assert not reader.last_stats.cached_result
    reader.close()


def test_cache_only_empty_index_does_not_touch_model(tmp_path):
    ranker = ContextRanker(model_path=tmp_path, cache_only=True, cache_size=1)
    ranker.rank_context(ContextBundle([Term("AuthProvider")]), "auth")
    assert ranker.last_stats.fallback_reason == "MissingEmbeddings"
    assert ranker.last_stats.cache_misses == 2
    assert ranker.encoder._model is None
    assert ranker._unavailable is None
