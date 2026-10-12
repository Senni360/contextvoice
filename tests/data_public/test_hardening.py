"""Offline regressions for identity, atomic publication and provenance integrity."""

import hashlib
import io
import json
import tarfile

import numpy as np
import pytest
import soundfile as sf

from contextvoice.data import public


def wav(amplitude=0.1):
    stream = io.BytesIO()
    sf.write(
        stream, amplitude * np.sin(np.arange(1600) * 0.1), 16000, format="WAV", subtype="PCM_16"
    )
    return stream.getvalue()


def context_row(uid="first", path="one/same.wav", domain="Technology"):
    return {
        "uniq_id": uid,
        "audio": path,
        "text": "Use Kubernetes.",
        "domain_label": domain,
        "entity_list": ["Kubernetes"],
    }


def archive(path, members):
    with tarfile.open(path, "w") as tar:
        for name, payload in members:
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            tar.addfile(member, io.BytesIO(payload))


def hear_row(uid, path, digest):
    return {
        "example_id": uid,
        "audio": path,
        "audio_sha256": digest,
        "parent_id": "parent",
        "language": "en",
        "condition": "C0",
        "context": "",
        "branch_word": "flour",
        "reference_text": "Add flour.",
        "speaker": "voice",
    }


@pytest.mark.parametrize(
    "second",
    [
        context_row("second", "two/same.wav"),
        context_row("second", "two/SAME.wav"),
        context_row("first", "two/other.wav"),
        context_row("first!", "two/other.wav"),
    ],
)
def test_contextasr_collisions_rejected_before_archive_access(tmp_path, second):
    first = context_row("first?" if second["uniq_id"] == "first!" else "first")
    metadata = tmp_path / "metadata.jsonl"
    public.write_jsonl(metadata, [first, second])
    with pytest.raises(ValueError, match="Duplicate"):
        public.build_contextasr(tmp_path / "out", metadata, tmp_path / "missing.tar")
    assert not (tmp_path / "out").exists()
    assert not list(tmp_path.glob("*.building-*"))


def test_contextasr_collision_cannot_be_hidden_by_domain_filter(tmp_path):
    metadata = tmp_path / "metadata.jsonl"
    public.write_jsonl(metadata, [context_row(), context_row("second", "two/same.wav", "Other")])
    with pytest.raises(ValueError, match="basename"):
        public.build_contextasr(
            tmp_path / "out", metadata, tmp_path / "missing.tar", domains=["Technology"]
        )


def test_hear_same_basename_preserves_each_signal(tmp_path, monkeypatch):
    sources = {}
    for idx, amplitude in enumerate([0.1, 0.8]):
        source = tmp_path / f"source{idx}.wav"
        source.write_bytes(wav(amplitude))
        sources[f"audio/voice{idx}/same.wav"] = source
    monkeypatch.setattr(
        public,
        "download",
        lambda url, destination, **kw: next(
            source for path, source in sources.items() if url.endswith(path)
        ),
    )
    metadata = tmp_path / "metadata.jsonl"
    public.write_jsonl(
        metadata,
        [
            hear_row(str(idx), path, public.file_hash(source))
            for idx, (path, source) in enumerate(sources.items())
        ],
    )
    root = tmp_path / "out"
    public.build_hearincontext(root, metadata, tmp_path / "cache", groups=1, workers=2)
    rows = list(public.read_jsonl(root / "manifest.jsonl"))
    assert len({r["audio"] for r in rows}) == 2
    for row, source in zip(rows, sources.values(), strict=True):
        assert np.array_equal(sf.read(root / row["audio"])[0], sf.read(source)[0])


@pytest.mark.parametrize("kind", ["hash", "casepath", "slug"])
def test_hear_conflicting_source_identities_fail_before_download(tmp_path, monkeypatch, kind):
    first = hear_row("first?", "audio/one.wav", "a" * 64)
    second = hear_row("second", "audio/one.wav", "b" * 64)
    if kind == "casepath":
        second["audio"] = "audio/ONE.wav"
    if kind == "slug":
        second.update(example_id="first!", audio="audio/two.wav")
    metadata = tmp_path / "metadata.jsonl"
    public.write_jsonl(metadata, [first, second])
    called = []
    monkeypatch.setattr(public, "download", lambda *args, **kwargs: called.append(True))
    with pytest.raises(ValueError):
        public.build_hearincontext(tmp_path / "out", metadata, tmp_path / "cache", groups=1)
    assert not called and not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "member", ["../same.wav", "/same.wav", "C:/same.wav", "audio/NUL.wav", "audio/same.wav."]
)
def test_unsafe_archive_member_never_publishes(tmp_path, member):
    metadata = tmp_path / "metadata.jsonl"
    public.write_jsonl(metadata, [context_row()])
    source = tmp_path / "input.tar"
    archive(source, [(member, wav())])
    with pytest.raises(ValueError, match="Unsafe"):
        public.build_contextasr(tmp_path / "out", metadata, source)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("member_type", [tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.FIFOTYPE])
def test_archive_links_and_special_members_rejected(tmp_path, member_type):
    metadata = tmp_path / "metadata.jsonl"
    public.write_jsonl(metadata, [context_row()])
    source = tmp_path / "input.tar"
    with tarfile.open(source, "w") as tar:
        member = tarfile.TarInfo("same.wav")
        member.type, member.linkname = member_type, "../outside.wav"
        tar.addfile(member)
    with pytest.raises(ValueError, match="links and special"):
        public.build_contextasr(tmp_path / "out", metadata, source)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("names", [("same.wav", "same.wav"), ("same.wav", "one/same.wav")])
def test_duplicate_archive_identity_rolls_back_converted_audio(tmp_path, names):
    metadata = tmp_path / "metadata.jsonl"
    public.write_jsonl(metadata, [context_row()])
    source = tmp_path / "input.tar"
    archive(source, [(name, wav()) for name in names])
    with pytest.raises(ValueError, match="Duplicate"):
        public.build_contextasr(tmp_path / "out", metadata, source, limit=2)
    assert not (tmp_path / "out").exists()
    assert not list(tmp_path.glob("*.building-*"))


def test_nested_archive_path_must_match_metadata(tmp_path):
    metadata = tmp_path / "metadata.jsonl"
    public.write_jsonl(metadata, [context_row()])
    source = tmp_path / "input.tar"
    archive(source, [("two/same.wav", wav())])
    with pytest.raises(ValueError, match="path does not match"):
        public.build_contextasr(tmp_path / "out", metadata, source)


@pytest.mark.parametrize("remote", [False, True])
def test_hashes_runtime_and_existing_output_protection(tmp_path, monkeypatch, remote):
    metadata = tmp_path / "metadata.jsonl"
    public.write_jsonl(metadata, [context_row()])
    source = tmp_path / "input.tar"
    payload = wav()
    archive(source, [("./same.wav", payload)])
    input_archive = source
    if remote:
        monkeypatch.setattr(
            public.urllib.request, "urlopen", lambda *args, **kw: io.BytesIO(source.read_bytes())
        )
        input_archive = "https://example.invalid/archive.tar"
    root = tmp_path / "out"
    provenance = public.build_contextasr(root, metadata, input_archive, limit=1)
    record = next(public.read_jsonl(root / "records.jsonl"))
    assert record["source_audio_sha256"] == hashlib.sha256(payload).hexdigest()
    assert record["output_audio_sha256"] == public.file_hash(root / "audio/contextasr-first.wav")
    assert record["conversion_seconds"] >= 0
    assert all(record["conversion_runtime"][k] for k in ["python", "numpy", "scipy", "libsndfile"])
    assert provenance["records_sha256"] == public.file_hash(root / "records.jsonl")
    assert provenance["archive_sha256"] == (None if remote else public.file_hash(source))
    prefix = source.read_bytes()[: provenance["archive_stream_bytes_read"]]
    assert provenance["archive_stream_sha256"] == hashlib.sha256(prefix).hexdigest()
    before = {str(p): public.file_hash(p) for p in root.rglob("*") if p.is_file()}
    with pytest.raises(FileExistsError, match="fresh output"):
        public.build_contextasr(root, tmp_path / "missing.jsonl", "https://example.invalid/never")
    assert before == {str(p): public.file_hash(p) for p in root.rglob("*") if p.is_file()}


def dataset_fixture(root):
    public.convert_audio(io.BytesIO(wav()), root / "audio/x.wav")
    public.write_json(root / "contexts/c.json", public.context(["chip"]))
    row = public.manifest_row("x", "Use chip.", "c", ["chip"], "fixture", "s")
    public.write_jsonl(root / "manifest.jsonl", [row])
    return row


@pytest.mark.parametrize(
    "raw",
    [
        '{"x":1,"x":2}',
        '{"nested":{"x":1,"x":2}}',
        '{"x":NaN}',
        '{"x":Infinity}',
        '{"x":-Infinity}',
        '{"x":1e999}',
    ],
)
def test_strict_json_rejects_duplicate_keys_and_all_nonfinite_forms(raw):
    with pytest.raises(ValueError):
        public.strict_json(raw)


@pytest.mark.parametrize("where", ["manifest", "context", "metadata"])
def test_strict_json_applies_to_each_input(tmp_path, where):
    row = dataset_fixture(tmp_path)
    if where == "manifest":
        encoded = json.dumps(row).replace(
            '"text": "Use chip."', '"text": "wrong", "text": "Use chip."'
        )
        (tmp_path / "manifest.jsonl").write_text(encoded)
    elif where == "context":
        (tmp_path / "contexts/c.json").write_text(
            '{"summary":"", "summary":"","snippets":[], "terms":[]}'
        )
    else:
        metadata = tmp_path / "metadata.jsonl"
        metadata.write_text('{"audio":"one.wav", "audio":"two.wav"}')
        with pytest.raises(ValueError, match="duplicate JSON key"):
            public.build_contextasr(tmp_path / "out", metadata, tmp_path / "missing.tar")
        return
    with pytest.raises(ValueError, match="duplicate JSON key"):
        public.validate(tmp_path)


@pytest.mark.parametrize("weight", ["NaN", "Infinity", "1e999", "true"])
def test_validator_rejects_nonfinite_and_boolean_context_weights(tmp_path, weight):
    dataset_fixture(tmp_path)
    path = tmp_path / "contexts/c.json"
    path.write_text(path.read_text().replace('"weight": 1.0', '"weight": ' + weight))
    with pytest.raises(ValueError):
        public.validate(tmp_path)


@pytest.mark.parametrize("missing_from", ["context", "reference"])
def test_targets_require_exact_reference_and_context_membership(tmp_path, missing_from):
    row = dataset_fixture(tmp_path)
    if missing_from == "context":
        public.write_json(tmp_path / "contexts/c.json", public.context(["distractor"]))
    else:
        row["text"] = "Use chipset."
        public.write_jsonl(tmp_path / "manifest.jsonl", [row])
    with pytest.raises(ValueError, match="Targets must occur in both"):
        public.validate(tmp_path)


def test_invalid_final_context_never_publishes(tmp_path):
    metadata = tmp_path / "metadata.jsonl"
    row = context_row()
    row["domain_label"] = 3
    public.write_jsonl(metadata, [row])
    source = tmp_path / "input.tar"
    archive(source, [("same.wav", wav())])
    with pytest.raises(ValueError, match="context summary"):
        public.build_contextasr(tmp_path / "out", metadata, source)
    assert not (tmp_path / "out").exists()
    assert not list(tmp_path.glob("*.building-*"))


@pytest.mark.parametrize(
    "filename,raw",
    [
        ("records.jsonl", '{"id":"x", "id":"x", "duration_seconds":0.1}'),
        ("records.jsonl", '{"id":"x", "duration_seconds":NaN}'),
        ("provenance.json", '{"extra":1,"extra":2}'),
        ("provenance.json", '{"extra":1e999}'),
    ],
)
def test_validator_strictly_reads_optional_provenance(tmp_path, filename, raw):
    dataset_fixture(tmp_path)
    (tmp_path / filename).write_text(raw)
    with pytest.raises(ValueError):
        public.validate(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"id": "wrong"},
        {"duration_seconds": 1},
        {"duration_seconds": True},
        {"conversion_seconds": -1},
        {"source_audio_sha256": "invalid"},
        {"output_audio_sha256": "0" * 64},
    ],
)
def test_validator_checks_record_alignment_duration_and_hashes(tmp_path, changes):
    dataset_fixture(tmp_path)
    record = {"id": "x", "duration_seconds": 0.1, **changes}
    public.write_jsonl(tmp_path / "records.jsonl", [record])
    with pytest.raises(ValueError):
        public.validate(tmp_path)


def test_validator_checks_provenance_file_hashes(tmp_path):
    dataset_fixture(tmp_path)
    public.write_json(tmp_path / "provenance.json", {"manifest_sha256": "0" * 64})
    with pytest.raises(ValueError, match="Provenance hash"):
        public.validate(tmp_path)
