from contextlib import contextmanager
import json

from contextvoice.data.hard_human import difficulty, frozen_context, freeze_pool, mine, publish, read_jsonl, seed_cache, balanced_source_assignment
from contextvoice.data.tech_human import Cue
from contextvoice.types import Transcript, WordHyp
import pytest


def test_lexical_not_formatting():
    r = difficulty("Use PyTorch and API.", "Use pie torch and a p i.", ["PyTorch", "API"])
    assert r["lexical_misses"] == ["PyTorch"]
    assert r["formatting_misses"] == ["API"]
    assert difficulty("Python", "python", ["Python"])["cohort"] == "formatting"
    assert difficulty("Use state", "useState", ["Use state"])["cohort"] == "formatting"
    assert difficulty("MIT", "permit", ["MIT"])["cohort"] == "lexical"
    assert difficulty("chip-set", "chipset", ["chip"])["cohort"] == "formatting"
    assert difficulty("Ur/Web code", "UrWebCode", ["Ur/Web"])["cohort"] == "formatting"
    assert difficulty("C++", "C plus plus", ["C++"])["cohort"] == "formatting"
    assert difficulty("IDs", "ID", ["IDs"])["cohort"] == "minor_inflection"
    assert difficulty("XMM0", "X M M zero", ["XMM0"])["cohort"] == "formatting"
    assert difficulty("spawn_bar", "spawn underscore bar", ["spawn_bar"])["cohort"] == "formatting"


def test_all_prior_context_excludes_current_future():
    cues = [Cue(1, 3, "We use MATLAB."), Cue(500, 503, "Use Python."),
            Cue(504, 506, "Now Java.")]
    ctx = frozen_context("Programming", cues, 500, "test")
    assert [t["text"] for t in ctx["terms"]] == ["MATLAB"]
    assert "Python" not in str(ctx) and "Java" not in str(ctx)


def pool(tmp_path):
    import soundfile as sf
    import numpy as np
    src = tmp_path / "source"
    src.mkdir()
    (src / "contexts").mkdir()
    rows = []
    for i, reference in enumerate(["We should use MATLAB for this now.", "Python works."]):
        sf.write(src / f"{i}.wav", np.full(16000, i * .01, dtype="float32"), 16000)
        (src / "contexts" / f"{i}.json").write_text(json.dumps({"summary": "MATLAB Python",
            "snippets": [], "terms": [{"text": "MATLAB"}, {"text": "Python"}]}))
        rows.append({"id": str(i), "audio": f"{i}.wav", "text": reference,
                     "context_id": str(i), "target_terms": ["MATLAB" if i == 0 else "Python"],
                     "source": "source", "speaker": "speaker", "split": "dev"})
    (src / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows)+"\n")
    return src


class FakeEngine:
    sessions = 0
    calls = 0

    @contextmanager
    def session(self):
        self.sessions += 1
        yield self

    def transcribe(self, audio, ctx):
        assert ctx is None
        self.calls += 1
        text = "We should use mat lap for this now." if self.calls == 1 else "Python works."
        return Transcript(text=text, words=[WordHyp(text, 0, 1, .8)], engine="whisper")


def test_frozen_resume_and_publish(tmp_path):
    src = pool(tmp_path)
    run = tmp_path / "run"
    frozen = freeze_pool([src / "manifest.jsonl"], run)
    (src / "contexts" / "0.json").write_text('{}')
    assert freeze_pool([], run) == frozen
    engine = FakeEngine()
    summary = mine(run, batch_size=1, engine=engine)
    assert engine.sessions == 2 and summary["eligible_lexical"] == 1
    mine(run, engine=engine)
    assert engine.calls == 2
    result = publish(tmp_path / "published", run)
    assert result["hard_clips"] == 1 and result["negative_controls"] == 1
    assert result["contextvoice_results"] == "not measured"
    with pytest.raises(FileExistsError):
        publish(tmp_path / "published", run)


def test_predefined_source_split_rejected(tmp_path):
    src = pool(tmp_path)
    rows = [json.loads(r) for r in (src / "manifest.jsonl").read_text().splitlines()]
    rows[1]["split"] = "test"
    (src / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(ValueError, match="overlaps"):
        freeze_pool([src / "manifest.jsonl"], tmp_path / "run")


def test_live_checkpoint_tail_and_identical_audio_reuse(tmp_path):
    partial = tmp_path / "partial.jsonl"
    partial.write_bytes(b'{"id":"ok"}\n{"id":"unfinished')
    assert read_jsonl(partial, live=True) == [{"id": "ok"}]
    src = pool(tmp_path)
    first, expanded = tmp_path / "first", tmp_path / "expanded"
    freeze_pool([src / "manifest.jsonl"], first)
    mine(first, engine=FakeEngine())
    freeze_pool([src / "manifest.jsonl"], expanded)
    assert seed_cache(expanded, [first / "pool-heard.jsonl"]) == 2
    assert seed_cache(expanded, [first / "pool-heard.jsonl"]) == 0


def test_duplicate_audio_not_counted_as_another_hard_clip(tmp_path):
    src = pool(tmp_path)
    rows = read_jsonl(src / "manifest.jsonl")
    rows.append({**rows[0], "id": "duplicate"})
    (src / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    assert len(freeze_pool([src / "manifest.jsonl"], tmp_path / "run")) == 2


def test_grouped_ami_same_source_error_span_counted_once(tmp_path):
    src = pool(tmp_path)
    run = tmp_path / "run"
    rows = freeze_pool([src / "manifest.jsonl"], run)
    for row in rows:
        row.update(dataset="ami-fixture", reference="We should use MATLAB for this now.",
                   target_terms=["MATLAB"], heard_text="We should use mat lap for this now.",
                   status="ok", backend="whisper", transcript=None, reference_flag=None)
        row["record"] = {"upstream": {"meeting_id": "M"}, "components": [{"audio_id": row["id"]}],
                         "caption_reference": {"words": [{"text": "MATLAB", "start": 10,
                             "end": 11, "word_index": 42}]}}
    (run / "pool-heard.jsonl").write_text("\n".join(json.dumps(r) for r in rows)+"\n")
    result = publish(tmp_path / "published", run)
    assert result["hard_clips"] == 1
    assert result["overlapping_ami_error_rows_excluded"] == 1


def test_raw_count_balanced_source_assignment_deterministic():
    counts = {"lecture-a": 4, "lecture-b": 3, "meeting-a": 2, "meeting-b": 1}
    one = balanced_source_assignment(counts)
    assert one == balanced_source_assignment(dict(reversed(list(counts.items()))))
    assert one["lexical_splits"] == {"dev": 5, "test": 5}
    assert sum(counts[s] for s, split in one["assignment"].items() if split == "dev") == 5
