"""Offline integrity checks for family splits, manual captions and prior context."""

import io
import json
import zipfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from contextvoice.data.ami_pool import (
    FIXED_TERMS,
    History,
    build_ami_pool,
    build_positive_groups,
    clip_context,
    positive_groups,
    positive_subset,
    select_pool,
    written_reference,
)
from contextvoice.data.public import read_jsonl, validate


def turn(uid, start, end, text, meeting="EN2002a", **extra):
    return dict(
        audio_id=uid,
        begin_time=start,
        end_time=end,
        written_text=text,
        meeting_id=meeting,
        family=meeting[:6],
        speaker_id="speaker",
        split="dev",
        **extra,
    )


def test_prior_context_uses_all_completed_history_and_no_target_or_future():
    rows = [
        turn("old", 1, 3, "Steve mentioned XML"),
        turn("overlap", 98, 101, "Sarah and PCB"),
        turn("future", 106, 110, "Nokia prototype"),
    ]
    current = turn("now", 100, 105, "Steve wants PCB and Nokia")
    previous = History([*rows, current]).previous(current)
    bundle, targets, rare, evidence = clip_context(current, previous)
    assert bundle["snippets"] == ["speaker: Steve mentioned XML"]
    assert "Steve" in targets and "Steve" in rare
    assert "Nokia" not in targets and "Sarah" not in [t["text"] for t in bundle["terms"]]
    assert evidence == {"Steve": "old"}
    assert [t["text"] for t in bundle["terms"]][: len(FIXED_TERMS)] == list(FIXED_TERMS)
    other, _, _, _ = clip_context({**current, "written_text": "Completely different"}, previous)
    assert other == bundle  # Frozen context does not depend on the target transcript.
    indexed = History([*rows, current])
    assert indexed.names_before(current) == evidence
    assert clip_context(current, previous, name_evidence=indexed.names_before(current))[0] == bundle


def test_written_acronyms_and_duration_selection():
    assert written_reference("A P_C_B_ and X_M_L_ with Steve") == "A PCB and XML with Steve"
    assert written_reference("The interface is usable") == "The interface is usable"
    rows = [
        turn(str(i), 0, length, "Some caption") for i, length in enumerate((3.99, 4, 20, 20.01))
    ]
    assert {r["audio_id"] for r in select_pool(rows)} == {"1", "2"}
    with pytest.raises(ValueError):
        select_pool(rows, 0)


def fixture_sources(tmp_path, *, shared_speaker=False):
    audio = io.BytesIO()
    sf.write(audio, np.sin(np.arange(80000) * 0.04) * 0.1, 16000, format="WAV", subtype="PCM_16")
    rows, meetings = [], []
    archive = tmp_path / "manual.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for family in ("EN2002", "ES2004"):
            speaker = "same" if shared_speaker else family + "speaker"
            meeting = family + "a"
            meetings.append(
                f'<meeting observation="{meeting}"><speaker global_name="{speaker}" nxt_agent="A"/></meeting>'
            )
            words = []
            for i, text in enumerate(
                ("Steve uses X_M_L_", "Steve wants P_C_B_", "Discuss this interface")
            ):
                start = i * 10 + 1
                mirror = text.replace("X_M_L_", "X. M. L.").replace("P_C_B_", "P. C. B.").upper()
                rows.append(
                    {
                        "audio_id": f"{meeting}-{i}",
                        "meeting_id": meeting,
                        "speaker_id": speaker,
                        "begin_time": float(start),
                        "end_time": float(start + 5),
                        "text": mirror,
                        "audio": {"bytes": audio.getvalue(), "path": f"{meeting}-{i}.wav"},
                    }
                )
                for j, word in enumerate(text.split()):
                    words.append(
                        f'<w starttime="{start + j}" endtime="{start + j + 0.6}">{word}</w>'
                    )
            z.writestr(f"words/{meeting}.A.words.xml", "<root>" + "".join(words) + "</root>")
        z.writestr("corpusResources/meetings.xml", "<root>" + "".join(meetings) + "</root>")
    parquet = tmp_path / "source.parquet"
    pq.write_table(pa.Table.from_pylist(rows), parquet)
    return parquet, archive


def test_builder_publishes_real_wavs_and_caption_refs_with_disjoint_speakers(tmp_path):
    parquet, archive = fixture_sources(tmp_path)
    root = tmp_path / "pool"
    exposed = tmp_path / "earlier.jsonl"
    exposed.write_text(json.dumps({"id": "ami-EN2002a-0", "speaker": "EN2002speaker"}) + "\n")
    stats = build_ami_pool(root, [parquet], archive, exposed_manifests=[exposed])
    assert stats["clips"] == 6 and stats["splits"] == {"dev": 3, "test": 3}
    assert stats["clips_with_rare_targets"] == 4
    assert stats["clips_with_exposed_audio"] == 1
    assert validate(root)["clips"] == 6
    rows = list(read_jsonl(root / "manifest.jsonl"))
    assert {r["speaker"] for r in rows if r["split"] == "dev"}.isdisjoint(
        {r["speaker"] for r in rows if r["split"] == "test"}
    )
    records = list(read_jsonl(root / "records.jsonl"))
    assert records[0]["prior_exposed_audio_sources"] == [str(exposed)]
    for row, record in zip(rows, records):
        assert row["id"] == record["id"]
        assert record["license"] == "CC-BY-4.0"
        assert record["caption_reference"]["xml_member"].endswith(".words.xml")
        assert all(
            p["end_time"] <= record["upstream"]["begin_time"] - 0.05
            for p in record["previous_turns"]
        )
        bundle = json.loads((root / "contexts" / (row["context_id"] + ".json")).read_text())
        assert all(t in [x["text"] for x in bundle["terms"]] for t in row["target_terms"])
    assert "Steve" not in rows[0]["target_terms"] and "Steve" in rows[1]["target_terms"]
    with pytest.raises(FileExistsError):
        build_ami_pool(root, [parquet], archive)


def test_cross_split_speaker_rejected_before_publication(tmp_path):
    parquet, archive = fixture_sources(tmp_path, shared_speaker=True)
    root = tmp_path / "pool"
    with pytest.raises(ValueError, match="both splits"):
        build_ami_pool(root, [parquet], archive)
    assert not root.exists()


def group_turn(uid, start, end, text, **extra):
    words = [
        {
            "text": word,
            "start": start + index * 0.1,
            "end": start + index * 0.1 + 0.05,
            "word_index": index,
        }
        for index, word in enumerate(text.split())
    ]
    result = turn(
        uid,
        start,
        end,
        text,
        source_parquet="source.parquet",
        caption={
            "text": text,
            "manual_text": text,
            "words": words,
            "xml_member": "words/EN2002a.A.words.xml",
        },
        **extra,
    )
    result["text"] = text
    return result


def test_groups_have_literal_words_same_speaker_and_no_duplicate_windows():
    turns = [
        group_turn("old", 0, 2, "Steve spoke"),
        group_turn("short", 5, 7, "Use XML"),
        group_turn("next", 7.2, 10.2, "in this tool"),
        group_turn("far", 30, 31, "PCB"),
        group_turn("far-next", 40, 45, "not adjacent"),
    ]
    groups = positive_groups(turns, History(turns))
    assert len(groups) == 1
    group = groups[0]
    assert group["caption"]["manual_text"] == "Use XML in this tool"
    assert group["anchor_audio_id"] == "short"
    assert [p["audio_id"] for p in group["components"]] == ["short", "next"]
    assert group["begin_time"] == 5 and group["end_time"] == 10.2


def test_positive_subset_and_group_builder_keep_context_and_audio(tmp_path):
    parquet, archive = fixture_sources(tmp_path)
    original = tmp_path / "original"
    build_ami_pool(original, [parquet], archive)
    positive = tmp_path / "positive"
    result = positive_subset(positive, original)
    assert result["clips"] == 6 and result["clips_with_targets"] == 6
    for row in read_jsonl(positive / "manifest.jsonl"):
        assert row["target_terms"]
        context_path = f"contexts/{row['context_id']}.json"
        assert (positive / context_path).read_bytes() == (original / context_path).read_bytes()
        assert (positive / row["audio"]).read_bytes() == (original / row["audio"]).read_bytes()
    grouped = tmp_path / "grouped"
    result = build_positive_groups(grouped, positive, [parquet], archive)
    assert result["clips"] == 6 and result["supplemental_groups"] == 0
    assert validate(grouped)["clips"] == 6


def test_real_short_group_audio_uses_only_original_samples(tmp_path):
    rows, words = [], []
    settings = [
        (0, 5, "Use X_M_L_", "Use X. M. L.", 0.03),
        (10, 2, "P_C_B_", "P. C. B.", 0.05),
        (12.2, 3, "Discuss this now", "Discuss this now", 0.07),
    ]
    arrays = []
    for index, (start, duration, manual_text, mirror, phase) in enumerate(settings):
        samples = np.sin(np.arange(duration * 16000) * phase) * 0.1
        wav = io.BytesIO()
        sf.write(wav, samples, 16000, format="WAV", subtype="PCM_16")
        arrays.append(sf.read(io.BytesIO(wav.getvalue()), dtype="float32")[0])
        rows.append(
            {
                "audio_id": f"EN2002a-{index}",
                "meeting_id": "EN2002a",
                "speaker_id": "speaker",
                "begin_time": float(start),
                "end_time": float(start + duration),
                "text": mirror.upper(),
                "audio": {"bytes": wav.getvalue(), "path": f"{index}.wav"},
            }
        )
        for position, word in enumerate(manual_text.split()):
            words.append(
                f'<w starttime="{start + position * 0.2}" endtime="{start + position * 0.2 + 0.1}">{word}</w>'
            )
    parquet, annotations = tmp_path / "source.parquet", tmp_path / "manual.zip"
    pq.write_table(pa.Table.from_pylist(rows), parquet)
    with zipfile.ZipFile(annotations, "w") as archive:
        archive.writestr(
            "corpusResources/meetings.xml",
            '<root><meeting observation="EN2002a"><speaker global_name="speaker" nxt_agent="A"/></meeting></root>',
        )
        archive.writestr("words/EN2002a.A.words.xml", "<root>" + "".join(words) + "</root>")
    original, positive, grouped = (tmp_path / name for name in ("original", "positive", "grouped"))
    build_ami_pool(original, [parquet], annotations)
    positive_subset(positive, original)
    result = build_positive_groups(grouped, positive, [parquet], annotations)
    assert result["clips"] == 2 and result["supplemental_groups"] == 1
    record = next(r for r in read_jsonl(grouped / "records.jsonl") if "components" in r)
    manifest = next(r for r in read_jsonl(grouped / "manifest.jsonl") if r["id"] == record["id"])
    assert manifest["text"] == "PCB Discuss this now"
    assert manifest["target_terms"] == ["PCB"]
    assert record["caption_reference"]["xml_member"] == "words/EN2002a.A.words.xml"
    actual, rate = sf.read(grouped / manifest["audio"], dtype="float32")
    assert rate == 16000
    np.testing.assert_array_equal(actual, np.concatenate(arrays[1:]))
