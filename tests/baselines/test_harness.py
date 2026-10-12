import copy
import json
from dataclasses import asdict
from pathlib import Path

import baselines_freeze as freezing
import baselines_harness as h
import baselines_holdout as holdout
import baselines_report as reporting
import baselines_run as cli
import numpy as np
import pytest
from baselines_acoustic_ready import publish
from baselines_devcohort import select_dev

from contextvoice.types import Phone, PhoneSeq, Transcript, WordHyp


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "dataset"
    (root / "contexts").mkdir(parents=True)
    context = {
        "summary": "project vocabulary",
        "snippets": ["rename functions"],
        "terms": [
            {"text": "useState", "spoken_forms": ["use state"], "kind": "identifier"},
            {"text": "ExtraTerm", "spoken_forms": ["extra term"], "kind": "identifier"},
        ],
    }
    (root / "contexts" / "repo-react.json").write_text(json.dumps(context), encoding="utf-8")
    (root / "contexts" / "repo-other.json").write_text(json.dumps(context), encoding="utf-8")
    rows = []
    for i in range(6):
        (root / f"{i}.wav").write_bytes(f"fake-audio-{i}".encode())
        rows.append(
            {
                "id": f"u{i}",
                "audio": f"{i}.wav",
                "text": "TRUTH_ONLY useState",
                "spoken": "TRUTH_ONLY use state",
                "target_terms": ["useState"],
                "context_id": "repo-react" if i < 3 else "repo-other",
                "split": "test" if i % 2 == 0 else "dev",
                "source": "fake",
                "speaker": "fake",
            }
        )
    manifest = root / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return manifest


class Metric:
    def __init__(self, reference, hypothesis, targets=(), context_terms=()):
        self.reference, self.hypothesis = reference, hypothesis
        self.targets, self.context_terms = targets, context_terms

    def to_dict(self):
        return {
            "target_hits": sum(t in self.hypothesis for t in self.targets),
            "target_count": len(self.targets),
            "reference_words": len(self.reference.split()),
            "word_errors": int(self.reference != self.hypothesis),
            "term_fa": 0,
        }


def aggregate(rows):
    return {
        "attempted": len(rows),
        "succeeded": sum(r["status"] == "ok" for r in rows),
        "failed": sum(r["status"] == "error" for r in rows),
    }


class FakeStages:
    def __init__(self, config=None):
        self.calls = []
        self.revision = "fake-v1"

    def identity(self, stage):
        return {"fake_stage": stage, "revision": self.revision}

    def check_context(self, ctx):
        if ctx is not None:
            payload = json.dumps(asdict(ctx))
            assert "TRUTH_ONLY" not in payload
            assert "target_terms" not in payload
            assert "reference" not in payload

    def asr(self, audio, ctx):
        assert isinstance(audio, np.ndarray)
        self.check_context(ctx)
        self.calls.append(("asr", ctx is not None))
        return Transcript(
            "use state",
            [WordHyp("use", 0, 0.5, 0.7)],
            "fake-asr",
            [("use state", -1.0), ("useState", -2.0)],
            123,
        )

    def phones(self, audio):
        self.calls.append(("phones", False))
        return PhoneSeq([Phone("u", 0, 0.5, 0.9)], "fake-phones", 456)

    def aliases(self, transcript, ctx):
        self.check_context(ctx)
        self.calls.append(("aliases", True))
        return "useState"

    def fusion(self, transcript, phones, ctx):
        self.check_context(ctx)
        self.calls.append(("fusion", True))
        assert phones.phones[0].symbol == "u"
        return "useState"

    def trie(self, audio, ctx, *, biased):
        self.check_context(ctx)
        self.calls.append(("trie", biased))
        assert (ctx is not None) == biased
        return Transcript("useState" if biased else "use state")

    def decoder_nbest(self, transcript, ctx):
        self.check_context(ctx)
        return transcript, {"status": "no_alternatives"}

    def decoder_spans(self, rich, ctx):
        self.check_context(ctx)
        return rich, {"status": "fake_selected"}

    def resolver(self, rich, ctx):
        self.check_context(ctx)
        return rich

    def close(self):
        self.calls.append(("close", False))


def fake_loader(path):
    return np.ones(16000, dtype=np.float32), 1.0


def run(dataset, tmp_path, variant="plain", stages=None, **kwargs):
    records, _ = h.load_records(dataset)
    return h.run_variant(
        records[:2],
        variant,
        kwargs.pop("config", h.RunConfig()),
        stages or FakeStages(),
        h.StageCache(tmp_path / "cache"),
        loader=fake_loader,
        scorer=kwargs.pop("scorer", Metric),
        **kwargs,
    )


def test_selection_reproducible_bounded_and_order_independent(dataset):
    records, _ = h.load_records(dataset)
    options = {"limit": 3, "seed": 13, "splits": ("test",), "per_repo": 1}
    first = h.select_records(records, **options)
    assert first == h.select_records(list(reversed(records)), **options)
    assert len(first) == 2
    assert {r.context_id for r in first} == {"repo-react", "repo-other"}
    assert all(r.split == "test" for r in first)
    assert all(
        r.context_id == "repo-react"
        for r in h.select_records(records, limit=2, repos=("repo-react",))
    )


def test_selection_rejects_empty_and_unbounded(dataset):
    records, _ = h.load_records(dataset)
    with pytest.raises(ValueError):
        h.select_records(records, limit=0)
    with pytest.raises(ValueError, match="no utterances"):
        h.select_records(records, limit=2, repos=("missing",))


@pytest.mark.parametrize(
    "variant", ["plain", "hints", "aliases", "fusion", "decoder_trie_plain", "decoder_trie"]
)
def test_pipeline_has_no_labels_and_plain_has_no_hints(dataset, tmp_path, variant):
    stages = FakeStages()
    scoring_calls = []

    def score(reference, hypothesis, targets=(), context_terms=()):
        scoring_calls.append((reference, tuple(targets), tuple(context_terms)))
        return Metric(reference, hypothesis, targets, context_terms)

    rows = run(dataset, tmp_path, variant, stages, scorer=score)
    assert all(r["status"] == "ok" for r in rows)
    assert all("TRUTH_ONLY" in call[0] for call in scoring_calls)
    assert any(call[1] == ("useState",) for call in scoring_calls)
    if variant in {"plain", "aliases", "fusion"}:
        assert ("asr", True) not in stages.calls
    if variant == "hints":
        assert ("asr", True) in stages.calls


def test_cache_reuse_and_latency_not_falsely_e2e(dataset, tmp_path):
    stages = FakeStages()
    first = run(dataset, tmp_path, "fusion", stages)
    assert all(r["fresh_end_to_end_ms"] is not None for r in first)
    calls = list(stages.calls)
    second = run(dataset, tmp_path, "fusion", stages)
    assert [c for c in stages.calls[len(calls) :] if c[0] != "fusion"] == []
    assert all(r["cache_replay"] and r["fresh_end_to_end_ms"] is None for r in second)
    assert all(r["stages"]["asr"]["historical_stage_wall_ms"] is not None for r in second)
    assert all("asr" not in r["stage_latencies_ms"] for r in second)
    summary = h.summarize(second, aggregate)
    assert summary["fresh_end_to_end_ms"]["count"] == 0
    assert summary["fresh_end_to_end_ms"]["rtf"] is None
    assert summary["cache_stages"]["asr"]["hits"] == 2
    assert summary["spoken_wer"]["count"] == 2


def test_mixed_cache_never_counts_as_fresh_e2e(dataset, tmp_path):
    run(dataset, tmp_path, "plain")
    rows = run(dataset, tmp_path, "fusion")
    assert all(r["stages"]["asr"]["cache_hit"] for r in rows)
    assert all(not r["stages"]["phones"]["cache_hit"] for r in rows)
    assert h.summarize(rows, aggregate)["fresh_end_to_end_ms"]["count"] == 0


def test_cached_result_not_mutated_by_downstream(dataset, tmp_path):
    class MutatingStages(FakeStages):
        def aliases(self, transcript, ctx):
            transcript.text = "mutated"
            ctx.terms.clear()
            return transcript

    run(dataset, tmp_path, "aliases", MutatingStages())
    rows = run(dataset, tmp_path, "plain")
    assert all(r["hypothesis"] == "use state" for r in rows)


def test_cache_invalidation_audio_context_implementation_and_truth(dataset, tmp_path):
    stages = FakeStages()
    run(dataset, tmp_path, "hints", stages)
    stages.calls.clear()
    raw = dataset.read_text()
    dataset.write_text(raw.replace("TRUTH_ONLY", "NEW_TRUTH"), encoding="utf-8")
    rows = run(dataset, tmp_path, "hints", stages)
    assert all(r["cache_replay"] for r in rows)  # Truth never enters inference cache keys.
    assert not stages.calls
    path = dataset.parent / "contexts" / "repo-react.json"
    context = json.loads(path.read_text())
    context["summary"] = "changed context"
    path.write_text(json.dumps(context))
    assert all(not r["cache_replay"] for r in run(dataset, tmp_path, "hints", stages))
    stages.calls.clear()
    stages.revision = "fake-v2"
    assert all(not r["cache_replay"] for r in run(dataset, tmp_path, "hints", stages))
    stages.calls.clear()
    (dataset.parent / "0.wav").write_bytes(b"changed audio")
    rows = run(dataset, tmp_path, "hints", stages)
    assert not rows[0]["cache_replay"] and rows[1]["cache_replay"]


def test_errors_retained_and_later_utterances_continue(dataset, tmp_path):
    class BrokenStages(FakeStages):
        def asr(self, audio, ctx):
            if not self.calls:
                self.calls.append(("failed", False))
                raise RuntimeError("fake model missing")
            return super().asr(audio, ctx)

    rows = run(dataset, tmp_path, stages=BrokenStages())
    assert rows[0]["status"] == "error" and rows[1]["status"] == "ok"
    assert rows[0]["error"] == {
        "stage": "asr",
        "type": "RuntimeError",
        "message": "fake model missing",
    }
    assert rows[0]["target_terms"] == ["useState"]
    assert rows[0]["fresh_end_to_end_ms"] is None
    assert h.summarize(rows, aggregate)["failed"] == 1


def test_interrupt_propagates(dataset, tmp_path):
    class InterruptStages(FakeStages):
        def asr(self, audio, ctx):
            raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        run(dataset, tmp_path, stages=InterruptStages())


@pytest.mark.parametrize("variant", ["decoder_nbest", "decoder_spans", "resolver"])
def test_llm_variants_disabled_without_any_stage_call(dataset, tmp_path, variant):
    stages = FakeStages()
    with pytest.raises(h.UnavailableVariant, match="authorize LLM"):
        run(dataset, tmp_path, variant, stages)
    assert not stages.calls


def test_contextless_engine_never_receives_hints(dataset, tmp_path):
    config = h.RunConfig(engine="parakeet", model="fake-parakeet")
    stages = FakeStages()
    rows = run(dataset, tmp_path, "fusion", stages, config=config)
    assert all(r["status"] == "ok" for r in rows)
    assert ("asr", True) not in stages.calls
    with pytest.raises(h.UnavailableVariant, match="contextless"):
        run(dataset, tmp_path, "hints", stages, config=config)
    with pytest.raises(h.UnavailableVariant, match="contextless"):
        run(
            dataset,
            tmp_path,
            "plain",
            stages,
            config=h.RunConfig(engine="parakeet", downstream_hints=True),
        )


def test_cache_modes_and_corruption(tmp_path):
    path = tmp_path / "cache"
    calls = []

    def produce():
        calls.append(True)
        return Transcript("real observed")

    cache = h.StageCache(path, "readonly")
    with pytest.raises(FileNotFoundError):
        cache.get("asr", {}, "audio", None, produce)
    h.StageCache(path, "off").get("asr", {}, "audio", None, produce)
    assert not path.exists()
    h.StageCache(path).get("asr", {}, "audio", None, produce)
    h.StageCache(path, "readonly").get("asr", {}, "audio", None, produce)
    assert len(calls) == 2
    h.StageCache(path, "refresh").get("asr", {}, "audio", None, produce)
    assert len(calls) == 3
    entry = next(path.rglob("*.json"))
    data = json.loads(entry.read_text())
    data["result"]["text"] = "tampered"
    entry.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="invalid cache"):
        h.StageCache(path).get("asr", {}, "audio", None, produce)


@pytest.mark.parametrize(
    "change", ["duplicate", "unsafe", "missing", "context_labels", "bad_target"]
)
def test_manifest_validates_all_rows_before_selection(dataset, change):
    rows = [json.loads(line) for line in dataset.read_text().splitlines()]
    if change == "duplicate":
        rows[-1]["id"] = rows[0]["id"]
    elif change == "unsafe":
        rows[-1]["audio"] = "../escape.wav"
    elif change == "missing":
        rows[-1]["audio"] = "missing.wav"
    elif change == "context_labels":
        path = dataset.parent / "contexts" / "repo-other.json"
        data = json.loads(path.read_text())
        data["target_terms"] = ["useState"]
        path.write_text(json.dumps(data))
    else:
        rows[-1]["target_terms"] = ["absent"]
    dataset.write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(ValueError):
        h.load_records(dataset)


def test_duplicate_json_keys_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        h.strict_json('{"text":"one","text":"two"}')


def test_cli_fake_complete_run_checkpoint(dataset, tmp_path, monkeypatch):
    output = tmp_path / "report"
    monkeypatch.setattr(cli, "metric_backend", lambda: (Metric, aggregate))
    monkeypatch.setattr(cli, "metadata", lambda c: {"seeds": {}})
    monkeypatch.setattr(cli, "seed_runtime", lambda seed, **kwargs: False)
    monkeypatch.setattr(cli, "RealStages", FakeStages)
    real_run = cli.run_variant
    monkeypatch.setattr(cli, "run_variant", lambda *a, **kw: real_run(*a, loader=fake_loader, **kw))
    assert (
        cli.main(
            [
                "run",
                "--manifest",
                str(dataset),
                "--limit",
                "2",
                "--variant",
                "plain",
                "--output",
                str(output),
                "--cache",
                str(tmp_path / "cache"),
            ]
        )
        == 0
    )
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "complete"
    assert report["results"][0]["summary"]["attempted"] == 2
    rows = [json.loads(line) for line in next(output.glob("*.jsonl")).read_text().splitlines()]
    assert len(rows) == 2
    assert rows[0]["reference"] == "TRUTH_ONLY useState"
    assert all(r["fresh_end_to_end_ms"] is not None for r in rows)
    assert cli.main(["run", "--manifest", str(dataset), "--output", str(output)]) == 2


def test_cli_plan_blocks_llm_and_parakeet_hints(dataset, tmp_path):
    output = tmp_path / "plan"
    assert (
        cli.main(
            [
                "plan",
                "--manifest",
                str(dataset),
                "--engine",
                "parakeet",
                "--variant",
                "hints",
                "--variant",
                "resolver",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    plan = json.loads((output / "plan.json").read_text())
    assert plan["max_attempts"] == 0
    assert not plan["variants"]["hints"]["enabled"]
    assert not plan["variants"]["resolver"]["enabled"]
    assert (
        cli.main(["run", "--manifest", str(dataset), "--variant", "plain", "--variant", "resolver"])
        == 2
    )


def test_output_paths_must_be_d_drive():
    with pytest.raises(ValueError, match="must be on D"):
        h.d_path("C:/repo/report")


def test_stage_options_cannot_inject_models_or_labels():
    with pytest.raises(ValueError):
        h.RunConfig(asr_options={"backend_factory": "untrusted"})
    with pytest.raises(ValueError):
        h.RunConfig(phone_options={"target_terms": ["truth"]})
    with pytest.raises(ValueError):
        h.RunConfig(decoder_options={"model": "paid-model"})


@pytest.mark.parametrize("threads", [0, -1, True, 65, 1.5])
def test_cpu_threads_are_bounded(threads):
    with pytest.raises(ValueError, match="cpu_threads"):
        h.RunConfig(cpu_threads=threads)


def test_cpu_threads_change_cache_identity():
    a = h.RealStages(h.RunConfig(cpu_threads=2)).identity("asr")
    b = h.RealStages(h.RunConfig(cpu_threads=3)).identity("asr")
    assert h.digest(a) != h.digest(b)


def test_phone_backend_has_separate_cache_identity_and_device_contract():
    a = h.RealStages(h.RunConfig()).identity("phones")
    b = h.RealStages(h.RunConfig(phone_backend="onnx", phone_options={"threads": 2})).identity(
        "phones"
    )
    assert h.digest(a) != h.digest(b)
    with pytest.raises(ValueError, match="CPU-only"):
        h.RunConfig(device="cuda", phone_backend="onnx")
    with pytest.raises(ValueError):
        h.RunConfig(phone_options={"threads": 2})


def test_base_hypothesis_survives_aliases(dataset, tmp_path):
    rows = run(dataset, tmp_path, "aliases", FakeStages())
    assert rows[0]["base_transcript"]["text"] == "use state"
    assert rows[0]["hypothesis"] == "useState"


@pytest.mark.parametrize("variant", ["decoder_nbest", "decoder_spans", "resolver"])
def test_future_llm_adapter_composition_with_fakes_only(dataset, tmp_path, monkeypatch, variant):
    # This removes only the policy guard inside this test; production has no enable switch.
    monkeypatch.setattr(h, "validate_variant", lambda *args: None)
    stages = FakeStages()
    rows = run(dataset, tmp_path, variant, stages)
    assert all(row["status"] == "ok" for row in rows)
    assert all(variant in row["stage_latencies_ms"] for row in rows)
    if variant in {"decoder_spans", "resolver"}:
        assert ("phones", False) in stages.calls
        assert ("fusion", True) in stages.calls
    if variant != "resolver":
        assert all("status" in row["decoder_detail"] for row in rows)


def test_merged_eval_integration_metrics_failure_coverage(dataset, tmp_path):
    pytest.importorskip("contextvoice.eval")
    scorer, aggregator = h.metric_backend()

    class OneFailure(FakeStages):
        def asr(self, audio, ctx):
            if not self.calls:
                self.calls.append(("error", False))
                raise RuntimeError("one failure")
            return super().asr(audio, ctx)

    records, _ = h.load_records(dataset)
    rows = h.run_variant(
        records[:2],
        "aliases",
        h.RunConfig(),
        OneFailure(),
        h.StageCache(tmp_path / "canonical-cache"),
        loader=fake_loader,
        scorer=scorer,
    )
    summary = h.summarize(rows, aggregator)
    assert summary["attempted"] == 2 and summary["failed"] == 1
    assert summary["coverage"] == 0.5
    assert summary["target_hits"] == 1 and summary["attempted_target_count"] == 2
    assert summary["attempted_target_recall_lower_bound"] == 0.5
    assert summary["term_acc"] == 1.0
    assert summary["wer"] == 0.5
    assert summary["spoken_wer"]["wer"] == 1.0
    assert summary["fresh_end_to_end_ms"]["count"] == 1
    assert summary["timings_ms"]["total"]["count"] == 0
    replay = h.run_variant(
        records[1:2],
        "aliases",
        h.RunConfig(),
        FakeStages(),
        h.StageCache(tmp_path / "canonical-cache", "readonly"),
        loader=fake_loader,
        scorer=scorer,
    )
    cached = h.summarize(replay, aggregator)
    assert cached["term_acc"] == 1 and cached["fresh_end_to_end_ms"]["count"] == 0


def test_merged_real_asr_adapter_and_alias_api_with_injected_engine(dataset, tmp_path):
    pytest.importorskip("contextvoice.fusion")
    scorer, _ = h.metric_backend()

    class Engine:
        supports_context = True

        def transcribe(self, audio, ctx):
            assert ctx is None
            return Transcript("use state", engine="injected-asr")

    class RealAliases(h.RealStages):
        def _engine(self, key):
            assert key == "asr"
            return Engine()

    records, _ = h.load_records(dataset)
    rows = h.run_variant(
        records[:1],
        "aliases",
        h.RunConfig(),
        RealAliases(h.RunConfig()),
        h.StageCache(tmp_path / "merged-alias-cache"),
        loader=fake_loader,
        scorer=scorer,
    )
    assert rows[0]["status"] == "ok"
    assert rows[0]["hypothesis"] == "use state"
    assert rows[0]["metrics"]["term_acc"] == 0


def test_frozen_manifest_and_context_survive_source_append(dataset, tmp_path):
    destination = tmp_path / "snapshot"
    info = freezing.freeze(dataset.parent, destination)
    frozen = (destination / "manifest.jsonl").read_bytes()
    context = destination / "contexts" / "repo-react.json"
    with dataset.open("a") as handle:
        handle.write("{}\n")
    (dataset.parent / "contexts" / "repo-react.json").write_text("{}")
    assert (destination / "manifest.jsonl").read_bytes() == frozen
    assert json.loads(context.read_text())["summary"] == "project vocabulary"
    assert info["records"] == 6
    assert info["manifest_sha256"] == h.file_digest(destination / "manifest.jsonl")
    with pytest.raises(FileExistsError):
        freezing.freeze(dataset.parent, destination)


def test_full_holdout_excludes_all_pilot_splits_and_spoken_overlap():
    pilot = [{"text": "Use FooBar", "spoken": "use foo bar", "split": "test"}]
    rows = [
        {"id": "written", "text": "USE `FooBar`!", "spoken": "changed", "split": "test"},
        {"id": "spoken", "text": "different", "spoken": "Use foo-bar", "split": "test"},
        {"id": "dev", "text": "newdev", "spoken": "newdev", "split": "dev"},
        {"id": "unseen", "text": "newtest", "spoken": "newtest", "split": "test"},
    ]
    selected, excluded = holdout.select_holdout(rows, pilot)
    assert [r["id"] for r in selected] == ["unseen"]
    assert [r["id"] for r in excluded] == ["written", "spoken"]


def test_external_phone_cache_is_hash_matched_and_never_fresh(dataset, tmp_path):
    records, _ = h.load_records(dataset)
    source = tmp_path / "phones.jsonl"
    item = {
        "id": "acoustic-id",
        "audio_sha256": h.file_digest(records[0].audio_path),
        "audio_sha256_format": "encoded WAV file bytes",
        "device": "cpu",
        "model_id": "pinned-onnx",
        "model_revision": "revision",
        "model_sha256": "weights",
        "model_config_sha256": "config",
        "config": {"backend": "onnx", "threads": 4},
        "stage_latency_ms": {"phonetics": 1234.0},
        "phones": asdict(PhoneSeq([Phone("u", 0, 0.5, 0.9)], "onnx", 1234.0)),
    }
    source.write_text(json.dumps(item), encoding="utf-8")
    cache = h.ExternalPhoneCache(tmp_path / "cache", "readwrite", source, "pinned-onnx")
    rows = h.run_variant(
        records[:1], "fusion", h.RunConfig(), FakeStages(), cache, loader=fake_loader, scorer=Metric
    )
    assert rows[0]["status"] == "ok"
    assert rows[0]["stages"]["phones"]["cache_hit"]
    assert rows[0]["stages"]["phones"]["observed_stage_wall_ms"] is None
    assert rows[0]["fresh_end_to_end_ms"] is None
    with pytest.raises(FileNotFoundError, match="SHA256"):
        cache.get("phones", {}, "other-audio", None, lambda: pytest.fail("must not infer"))
    item["reference"] = "TRUTH_ONLY"
    source.write_text(json.dumps(item), encoding="utf-8")
    with pytest.raises(ValueError, match="acoustic-only"):
        h.ExternalPhoneCache(tmp_path / "cache", "readwrite", source, "pinned-onnx")


def test_diagnostic_context_retains_unavailable_targets_and_denominator(dataset, tmp_path):
    context = dataset.parent / "contexts" / "repo-react.json"
    context.write_text(
        json.dumps({"terms": [], "summary": "independent project"}), encoding="utf-8"
    )
    records, _ = h.load_records(dataset)
    strict = h.run_variant(
        records[:1],
        "plain",
        h.RunConfig(),
        FakeStages(),
        h.StageCache(tmp_path / "strict"),
        loader=fake_loader,
        scorer=Metric,
    )
    assert strict[0]["status"] == "error"
    config = h.RunConfig(
        context_policy="diagnostic", experiment_label="production_context_ablation"
    )
    diagnostic = h.run_variant(
        records[:1],
        "plain",
        config,
        FakeStages(),
        h.StageCache(tmp_path / "diagnostic"),
        loader=fake_loader,
    )
    assert diagnostic[0]["status"] == "ok"
    assert diagnostic[0]["target_terms"] == ["useState"]
    assert diagnostic[0]["targets_absent_from_context"] == ["useState"]
    summary = h.summarize(diagnostic)
    assert summary["attempted_target_count"] == 1
    assert summary["targets_absent_from_context"] == 1
    assert summary["rows_with_absent_context_targets"] == 1
    with pytest.raises(ValueError, match="experiment_label"):
        h.RunConfig(context_policy="diagnostic")


def test_hear_pairs_keep_both_interpretations_and_parent_groups(dataset, tmp_path):
    # One waveform can fit two references: C0 gets one right, explicit C3 gets both.
    records, _ = h.load_records(dataset)
    template = h.run_variant(
        records[:1],
        "plain",
        h.RunConfig(),
        FakeStages(),
        h.StageCache(tmp_path / "cache"),
        loader=fake_loader,
    )[0]
    rows, sidecar = [], {}
    for branch in ("right", "write"):
        for condition in ("C0", "C1", "U", "C3"):
            row = copy.deepcopy(template)
            row["id"] = f"{branch}-{condition}"
            row["hypothesis"] = branch if condition == "C3" else "right"
            rows.append(row)
            sidecar[row["id"]] = {
                "upstream": {
                    "parent_id": "one-paired-parent",
                    "case_id": branch,
                    "tts_gender": "female",
                    "condition": condition,
                    "branch_word": branch,
                }
            }
    result = reporting.hear_summaries(rows, sidecar)
    assert result["conditions"]["C0"]["branch_recall"] == 0.5
    assert result["conditions"]["C3"]["branch_recall"] == 1
    delta = result["paired_conditions"]["C3-C0"]
    assert delta["parent_groups"] == 1 and delta["matched_branch_voice_pairs"] == 2
    assert delta["mean_parent_branch_recall_delta"] == 0.5
    assert delta["improved"] == 1 and delta["regressed"] == 0


def test_acoustic_producer_is_unhinted_and_never_calls_fusion(dataset, tmp_path):
    records, _ = h.load_records(dataset)
    stages = FakeStages()
    rows = h.run_variant(
        records[:1],
        "acoustics",
        h.RunConfig(downstream_hints=True),
        stages,
        h.StageCache(tmp_path / "cache"),
        loader=fake_loader,
    )
    assert rows[0]["status"] == "ok"
    assert rows[0]["hypothesis"] == rows[0]["base_transcript"]["text"]
    assert rows[0]["asr_context_applied"] is False
    assert set(rows[0]["stages"]) == {"asr", "phones"}
    assert stages.calls == [("asr", False), ("phones", False)]


def test_acoustic_handoff_checks_completeness_and_payload_hash(dataset, tmp_path):
    records, _ = h.load_records(dataset)
    cache_root = tmp_path / "cache"
    rows = h.run_variant(
        records,
        "acoustics",
        h.RunConfig(),
        FakeStages(),
        h.StageCache(cache_root),
        loader=fake_loader,
    )
    source = tmp_path / "acoustics.jsonl"
    source.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    report = tmp_path / "report.json"
    report.write_text(
        json.dumps(
            {
                "status": "complete",
                "plan": {"datasets": [{"manifest": str(dataset)}]},
                "results": [{"records": str(source)}],
                "metadata": {"cache_root": str(cache_root)},
            }
        ),
        encoding="utf-8",
    )
    marker = publish(report, tmp_path / "ready.json")
    assert marker["clips"] == 6
    assert len(marker["cache_paths"]["phones"]) == 6
    path = Path(marker["cache_paths"]["phones"][0])
    envelope = json.loads(path.read_text())
    envelope["result"]["engine"] = "tampered"
    path.write_text(json.dumps(envelope))
    with pytest.raises(ValueError, match="invalid acoustic envelope"):
        publish(report, tmp_path / "tampered.json")
    source.write_text("\n".join(json.dumps(row) for row in rows[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete acoustic cohort"):
        publish(report, tmp_path / "incomplete.json")


def test_nonpilot_dev_selection_excludes_cross_field_overlap_and_test():
    pilot = [{"text": "Pilot written", "spoken": "Pilot spoken", "split": "test"}]
    full = [
        {
            "id": "overlap",
            "text": "Pilot spoken!",
            "spoken": "other",
            "split": "dev",
            "context_id": "a",
            "speaker": "voice",
        },
        {"id": "test", "text": "unseen", "split": "test"},
        *[
            {
                "id": f"d{i}",
                "text": f"request {i}",
                "split": "dev",
                "context_id": f"repo{i % 2}",
                "speaker": f"voice{i % 2}",
            }
            for i in range(8)
        ],
    ]
    selected, excluded = select_dev(full, pilot, 4, 42)
    assert excluded == ["overlap"]
    assert {row["context_id"] for row in selected} == {"repo0", "repo1"}
    assert all(row["split"] == "dev" for row in selected)
    assert select_dev(list(reversed(full)), pilot, 4, 42)[0] == selected


def test_frozen_policy_json_preserves_conservative_semantics():
    options = {
        "mode": "conservative",
        "ambiguous_spoken_forms": ["use state", "click house"],
        "min_word_count_similarity": 0.75,
    }
    config = h.RunConfig(fusion_options=options)
    native = h.RealStages(config).fusion_config()
    assert native.mode == "conservative"
    assert native.ambiguous_spoken_forms == ("use state", "click house")
    assert options["ambiguous_spoken_forms"] == ["use state", "click house"]
