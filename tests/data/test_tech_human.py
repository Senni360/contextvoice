import json
from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf

from contextvoice.data import tech_human as data
from contextvoice.eval.manifest import load_manifest


def test_vtt_reference_normalizes_only_markup_and_whitespace():
    cues = data.parse_vtt(
        'WEBVTT\n\n1\n00:02:00.000 --> 00:02:06.000 align:start\n'
        '<b>Python</b> uses\nintegers &amp; floats.\n'
    )
    assert cues == [data.Cue(120, 126, "Python uses integers & floats.")]


@pytest.mark.parametrize("captions", [
    "not captions",
    "WEBVTT\n\n00:02:00.000 --> 00:01:59.000\nPython.",
    ("WEBVTT\n\n00:02:00.000 --> 00:02:06.000\nPython.\n\n"
     "00:02:05.000 --> 00:02:07.000\nIntegers."),
    "WEBVTT\n\nnan:00.000 --> 00:02:06.000\nPython.",
])
def test_bad_caption_timing_is_rejected(captions):
    with pytest.raises(ValueError):
        data.parse_vtt(captions)


def test_context_excludes_current_future_and_overlapping_cues():
    lecture = replace(data.SOURCES[0], abstract="Computing course.")
    cues = [data.Cue(100, 110, "We use Python."),
            data.Cue(119, 123, "An overlapping heap."),
            data.Cue(120, 126, "A hash table is useful."),
            data.Cue(126, 132, "A dictionary is useful.")]
    ctx, previous = data.preceding_context(lecture, cues, 120)
    assert previous == cues[:1]
    assert ctx["snippets"] == ["We use Python."]
    assert [t["text"] for t in ctx["terms"]] == ["Python"]
    assert "hash table" in data.terms_in(cues[2].text)
    assert "hash table" not in {t["text"] for t in ctx["terms"]}


def test_targets_preserve_reference_case_and_avoid_overlapping_labels():
    assert data.terms_in("PYTHON, Pythonic, binary search tree and integers.") == [
        "PYTHON", "binary search tree", "integers",
    ]


def test_stage_directions_and_named_speakers_are_not_selected():
    cues = [data.Cue(120, 126, "Python is a language."),
            data.Cue(126, 132, "STUDENT: Python is useful."),
            data.Cue(132, 138, "[LAUGHTER] Python is useful.")]
    assert data.sentence_clips(cues) == cues[:1]


def test_whole_sentences_and_duration_bounds():
    cues = [data.Cue(120, 122, "Python is"),
            data.Cue(122, 126, "a language."),
            data.Cue(126, 150, "This sentence is too long."),
            data.Cue(150, 156, "A heap is a data structure.")]
    assert data.sentence_clips(cues) == [
        data.Cue(120, 126, "Python is a language."), cues[-1],
    ]


def test_builder_and_ready_are_eval_compatible_and_source_disjoint(tmp_path, monkeypatch):
    sources = tmp_path / "sources"
    sources.mkdir()
    lectures = [replace(data.SOURCES[0], id="dev-lecture", abstract="A computing course."),
                replace(data.SOURCES[1], id="test-lecture", abstract="An algorithms course.")]
    monkeypatch.setattr(data, "SOURCES", lectures)
    for lecture in lectures:
        (sources / f"{lecture.id}.mp4").write_bytes(b"mock media")
        (sources / f"{lecture.id}.vtt").write_text(
            "WEBVTT\n\n00:01:50.000 --> 00:01:56.000\nWe discussed Python.\n\n"
            "00:02:00.000 --> 00:02:06.000\nPython uses a hash table.\n",
            encoding="utf-8",
        )

    def decode(command, **kwargs):
        sf.write(command[-1], np.zeros(130 * 16000, dtype=np.int16), 16000,
                 subtype="PCM_16")

    monkeypatch.setattr(data.subprocess, "run", decode)
    root = tmp_path / "dataset"
    summary = data.build_tech_human(root, sources, clips_per_source=1)
    assert summary["splits"] == {"dev": 1, "test": 1}
    assert summary["target_entries"] == 4
    assert summary["covered_target_entries"] == 2
    rows = load_manifest(root / "manifest.jsonl")
    assert len(rows) == 2
    assert rows.utterances[0].text == "Python uses a hash table."
    marker = tmp_path / "READY.json"
    data.write_ready(root, marker)
    assert json.loads(marker.read_text())["manifest"] == str(root / "manifest.jsonl")
    with pytest.raises(FileExistsError):
        data.build_tech_human(root, sources, clips_per_source=1)


def test_splits_are_fixed_by_source_before_sampling():
    assert {s.speaker for s in data.SOURCES if s.split == "dev"}.isdisjoint(
        {s.speaker for s in data.SOURCES if s.split == "test"}
    )
    assert all(s.split in {"dev", "test"} for s in data.SOURCES)
