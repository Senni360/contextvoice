"""Offline checks for reference integrity, previous-only context and source splits."""

import io
import json
import zipfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from contextvoice.data.public import read_jsonl, validate
from contextvoice.data.tech_secondary import (
    TECH_TERMS,
    ManualWords,
    build_tech_secondary,
    lexical_tokens,
    previous_dialogue,
    select_clips,
    written_case,
)
from contextvoice.eval.manifest import load_context, load_manifest


def turn(uid, start, end, text="Earlier turn", meeting="IS1009a", **extra):
    return {
        "audio_id": uid,
        "meeting_id": meeting,
        "speaker_id": "speaker",
        "begin_time": start,
        "end_time": end,
        "written_text": text,
        **extra,
    }


def test_history_excludes_current_future_overlap_and_other_meetings():
    current = turn("current", 70, 74, "Secret target")
    turns = [
        turn("old", 1, 2),
        turn("previous", 65, 69, "Previous discussion"),
        turn("overlap", 69, 71),
        turn("future", 74, 78),
        turn("other", 65, 69, meeting="TS3003a"),
        current,
    ]
    chosen = previous_dialogue(current, turns)
    assert [r["audio_id"] for r in chosen] == ["previous"]
    assert "Secret target" not in json.dumps(chosen)


def test_history_bounds_are_chronological_and_whole_turns():
    turns = [turn(str(i), i * 3, i * 3 + 2, "x" * 10) for i in range(8)]
    chosen = previous_dialogue(turn("now", 30, 35), turns, max_turns=3, max_chars=40)
    assert [r["audio_id"] for r in chosen] == ["6", "7"]


def test_written_case_uses_fixed_terms_and_preserves_manual_words():
    assert lexical_tokens("T_V_ L_C_D_") == lexical_tokens("T. V. L. C. D.")
    assert written_case("I use a Remote Control and L_C_D_ with Alice") == (
        "I use a remote control and LCD with Alice"
    )


def fixture_sources(tmp_path):
    archive = tmp_path / "manual.zip"
    data = io.BytesIO()
    sf.write(data, np.sin(np.arange(48000) * 0.05) * 0.1, 16000, format="WAV", subtype="PCM_16")
    rows, meetings = [], []
    with zipfile.ZipFile(archive, "w") as z:
        for family, speaker in (("IS1009", "devspeaker"), ("TS3003", "testspeaker")):
            meeting = family + "a"
            meetings.append(
                f'<meeting observation="{meeting}"><speaker '
                f'global_name="{speaker}" nxt_agent="A"/></meeting>'
            )
            words = []
            for i in range(12):
                start = i * 5 + 1
                text = "Use this software" if i % 2 == 0 else "We can discuss this"
                rows.append(
                    {
                        "audio_id": f"{meeting}-{i}",
                        "meeting_id": meeting,
                        "speaker_id": speaker,
                        "begin_time": float(start),
                        "end_time": float(start + 3),
                        "text": text.upper(),
                        "audio": {"bytes": data.getvalue(), "path": f"{i}.wav"},
                    }
                )
                for j, word in enumerate(text.split()):
                    words.append(
                        f'<w starttime="{start + j * 0.5}" '
                        f'endtime="{start + j * 0.5 + 0.4}">{word}</w>'
                    )
            z.writestr(f"words/{meeting}.A.words.xml", "<root>" + "".join(words) + "</root>")
        z.writestr("corpusResources/meetings.xml", "<root>" + "".join(meetings) + "</root>")
    parquet = tmp_path / "source.parquet"
    pq.write_table(pa.Table.from_pylist(rows), parquet)
    return parquet, archive, rows


def test_manual_reference_rejects_lexical_mismatch(tmp_path):
    _, archive, rows = fixture_sources(tmp_path)
    manual = ManualWords(archive)
    try:
        assert manual.reference(rows[0]) == "Use this software"
        assert manual.reference({**rows[0], "text": "INVENTED WORDS"}) is None
    finally:
        manual.close()


def test_builder_real_wav_contract_and_context_independence(tmp_path):
    parquet, archive, _ = fixture_sources(tmp_path)
    output = tmp_path / "dataset"
    result = build_tech_secondary(output, [parquet], archive, limit=20, controls_per_split=5)
    assert result["splits"] == {"dev": 10, "test": 10}
    assert result["target_occurrences"] == 10
    assert validate(output)["clips"] == 20
    dataset = load_manifest(output / "manifest.jsonl")
    assert len(dataset) == 20
    assert {r.speaker for r in dataset if r.split == "dev"}.isdisjoint(
        {r.speaker for r in dataset if r.split == "test"}
    )
    for row in dataset:
        ctx = load_context(row.context_path)
        assert tuple(t.text for t in ctx.terms) == TECH_TERMS
        assert row.text != row.text.upper()
    records = list(read_jsonl(output / "records.jsonl"))
    for record in records:
        assert all(
            p["end_time"] <= record["upstream"]["begin_time"] - 0.05
            for p in record["previous_turns"]
        )
    # Existing published data is immutable, even when asked to build again.
    with pytest.raises(FileExistsError):
        build_tech_secondary(output, [parquet], archive, limit=20, controls_per_split=5)


def test_builder_rejects_exposed_speaker_and_leaves_no_output(tmp_path):
    parquet, archive, _ = fixture_sources(tmp_path)
    excluded = tmp_path / "excluded.jsonl"
    excluded.write_text(json.dumps({"speaker": "testspeaker", "id": "old"}) + "\n")
    output = tmp_path / "dataset"
    with pytest.raises(ValueError, match="overlaps excluded speakers"):
        build_tech_secondary(
            output, [parquet], archive, exclude_manifest=excluded, limit=20, controls_per_split=5
        )
    assert not output.exists()


def test_split_selection_refuses_partial_deliveries():
    with pytest.raises(ValueError, match="Not enough eligible"):
        select_clips([], limit=20, controls_per_split=2)
    with pytest.raises(ValueError, match="even integer"):
        select_clips([], limit=21)
