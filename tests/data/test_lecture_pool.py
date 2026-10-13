from dataclasses import replace
import json

import numpy as np
import pytest
import soundfile as sf

from contextvoice.data import lecture_pool as pool
from contextvoice.data.tech_human import Cue
from contextvoice.eval.manifest import load_manifest


def test_full_preceding_history_without_current_or_future_injection():
    source = replace(pool.BASE_SOURCES[0], abstract="A computing lecture.",
                     vocabulary=("Anaconda", "Python", "Google", "ALU"))
    cues = [Cue(0, 5, "Anaconda was introduced."),
            Cue(10, 15, "ALU: this label is not speech."),
            Cue(600, 605, "Now Python."), Cue(606, 612, "Then Google.")]
    context, previous = pool.frozen_context(source, cues, 600)
    assert len(previous) == 2  # Far older than three minutes, still included.
    assert [t["text"] for t in context["terms"]] == ["Anaconda"]
    assert "Python" not in str(context) and "Google" not in str(context)
    assert "ALU" not in context["snippets"][0]


def test_all_groups_no_jargon_quota_and_no_speaker_labels():
    cues = [Cue(0, 5, "Ordinary opening."), Cue(5, 10, "Python follows."),
            Cue(10, 15, "PROFESSOR: Python."), Cue(15, 20, "[LAUGHTER]"),
            Cue(20, 25, "One more sentence."), Cue(25, 50, "A long sentence.")]
    assert [c.text for c in pool.sentence_groups(cues)] == [
        "Ordinary opening.", "Python follows."]
    assert pool.terms_in("python and Python use ALU.", pool.PYTHON) == ["python", "Python", "ALU"]
    assert pool.sentence_groups([Cue(0, 10, "Your support will help MIT OpenCourseWare."),
                                 Cue(40, 45, "Python follows.")]) == [Cue(40, 45, "Python follows.")]


def test_predeclared_family_and_speaker_split():
    pool._check_splits(pool.ALL_SOURCES)
    with pytest.raises(ValueError, match="family"):
        pool._check_splits([pool.BASE_SOURCES[0],
                           replace(pool.BASE_SOURCES[1], family="python")])
    with pytest.raises(ValueError, match="speaker"):
        pool._check_splits([pool.BASE_SOURCES[0],
                           replace(pool.BASE_SOURCES[1], speaker="Ana Bell")])


def test_expansion_is_new_test_only_and_literal():
    sources = pool.TEST_EXPANSION_SOURCES
    assert len(sources) == 4 and {s.split for s in sources} == {"test"}
    for attr in ("id", "speaker", "family", "media"):
        assert not {getattr(s, attr) for s in sources} & {getattr(s, attr) for s in pool.ALL_SOURCES}
    pool._check_splits(pool.ALL_SOURCES + sources)
    assert pool.terms_in("clang emits LLVM IR with getelementptr.", pool.ASSEMBLY) == ["clang", "LLVM IR", "getelementptr"]
    assert not pool.terms_in("Free work runs fast in parallel.", pool.PARALLEL)
    context, _ = pool.frozen_context(sources[2], [Cue(30, 35, "pthread_create starts a thread.")], 30)
    assert "pthread_create" not in str(context)


def test_standalone_manifest_audio_and_atomic_ready(tmp_path, monkeypatch):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    source = replace(pool.BASE_SOURCES[0], abstract="Computing.")
    (inputs / (source.id + ".mp4")).write_bytes(b"media")
    (inputs / (source.id + ".vtt")).write_text(
        "WEBVTT\n\n00:00:00.000 --> 00:00:05.000\nAnaconda begins.\n\n"
        "00:00:05.000 --> 00:00:11.000\nAnaconda and Python continue.\n", encoding="utf-8")
    def decode(command, **kwargs):
        sf.write(command[-1], np.zeros(12 * 16000, dtype=np.int16), 16000, subtype="PCM_16")
    monkeypatch.setattr(pool.subprocess, "run", decode)
    root = tmp_path / "output"
    summary = pool.build_pool(root, [inputs], sources=(source,))
    assert summary["clips"] == 2 and summary["target_entries"] == 3
    assert summary["covered_target_entries"] == 1
    rows = load_manifest(root / "manifest.jsonl")
    assert rows.utterances[1].text == "Anaconda and Python continue."
    marker = tmp_path / "READY.json"
    info = pool.write_ready(root, marker)
    assert json.loads(marker.read_text()) == info
    assert info["context_frozen_before_mining"]
    assert pool.validate_pool(root)["clips"] == 2
    reused = tmp_path / "reused"
    reuse_summary = pool.build_pool(reused, [], sources=(source,), reuse_pool=root)
    assert reuse_summary["manifest_sha256"] == summary["manifest_sha256"]
    assert (reused / "contexts" / (rows.utterances[1].context_id + ".json")).read_bytes() == rows.utterances[1].context_path.read_bytes()
    revised_source = replace(source, vocabulary=("Anaconda", "Python", "begins"))
    revised = tmp_path / "revised"
    pool.build_pool(revised, [], sources=(revised_source,), reuse_pool=root)
    first_ctx = json.loads(next((revised / "contexts").glob("*.json")).read_text())
    assert not first_ctx["terms"]  # Current caption's Anaconda/begins never enter.
    assert "begins" in json.loads((revised / "manifest.jsonl").read_text().splitlines()[0])["target_terms"]
    with pytest.raises(ValueError, match="definition differs"):
        pool.build_pool(tmp_path / "changed", [], sources=(replace(source, abstract="Changed."),), reuse_pool=root)
    with pytest.raises(FileExistsError):
        pool.build_pool(root, [inputs], sources=(source,))
