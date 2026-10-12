"""Small numerical/device-provider checks, with no acoustic weights or inference."""

import builtins
import itertools
import json
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from contextvoice.phonetics import PhoneLexicon
from contextvoice.phonetics.engine import decode_ctc
from contextvoice.phonetics.phones import phone_distance
from contextvoice.types import Phone, PhoneSeq, Term


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ctc_probabilities_are_stable_posteriors_and_runs_are_not_forced_alignment(dtype):
    logits = np.array(
        [
            [1000, 999, -1000],
            [999, 1000, -1000],
            [999, 1000, -1000],
            [1000, 999, -1000],
            [999, 1000, -1000],
        ],
        dtype=dtype,
    )
    seq = decode_ctc(
        logits, {0: "<pad>", 1: "aɪ", 2: "p"}, blank_id=0, frame_stride=0.02, duration=0.5
    )
    assert [p.symbol for p in seq.phones] == ["aɪ", "aɪ"]
    assert [(p.start, p.end) for p in seq.phones] == [(0.02, 0.06), (0.08, 0.1)]
    assert all(p.prob == pytest.approx(1 / (1 + np.exp(-1))) for p in seq.phones)
    assert seq.phones[-1].end < 0.5


def test_full_span_phone_search_matches_independent_exhaustive_distance():
    forms = [
        " ".join(form)
        for size in (1, 2, 3)
        for form in itertools.product(("p", "b", "a"), repeat=size)
    ]
    terms = [Term(str(i), ipa=form) for i, form in enumerate(forms)]
    lexicon = PhoneLexicon(terms)
    for query in forms:
        actual = lexicon.search(query, top_k=len(terms), max_distance=1)
        expected = sorted((phone_distance(query, term.ipa), term.text) for term in terms)
        assert [(m.distance, m.text) for m in actual] == expected


def test_multisymbol_phone_search_returns_original_timed_indices():
    phones = PhoneSeq([Phone("s", 0, 0.1), Phone("aɪ", 0.1, 0.2), Phone("t", 0.2, 0.3)])
    match = PhoneLexicon([Term("eye", ipa="aɪ")]).search(phones, substring=True)[0]
    assert match.distance == 0 and match.score == 1
    assert (match.phone_start, match.phone_end, match.start, match.end) == (1, 2, 0.1, 0.2)


def test_onnx_normalizes_per_chunk_uses_only_cpu_provider_and_never_imports_torch(
    monkeypatch, tmp_path
):
    module = pytest.importorskip("contextvoice.phonetics.onnx_engine")
    options, inputs, providers = [], [], []
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "torch":
            pytest.fail("CPU ONNX adapter imported torch")
        return original_import(name, *args, **kwargs)

    class Session:
        def __init__(self, path, *, sess_options, providers):
            assert path.endswith("model.fp32.onnx")
            options.append(sess_options)
            providers_seen = providers
            assert providers_seen == ["CPUExecutionProvider"]

        def run(self, outputs, feed):
            data = feed["input_values"]
            assert data.dtype == np.float32 and data.flags.c_contiguous
            inputs.append(data.copy())
            return [np.array([[[0, 2], [0, 2]]], np.float32)]

    def session_factory(path, **kwargs):
        providers.append(kwargs["providers"])
        return Session(path, **kwargs)

    ort = NS(
        SessionOptions=NS,
        ExecutionMode=NS(ORT_SEQUENTIAL="sequential"),
        InferenceSession=session_factory,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setattr(builtins, "__import__", guarded_import)
    (tmp_path / "vocab.json").write_text(
        json.dumps({"blank_id": 0, "sample_rate": 16000, "id_to_phoneme": {"0": "<pad>", "1": "p"}})
    )
    engine = module.OnnxPhonemeEngine(tmp_path, threads=2, chunk_seconds=0.1)
    assert engine._session is None
    assert engine.recognize(np.zeros(399, np.float32)).phones == []
    assert not providers
    # Strided float32 input: normalization also produces contiguous native input.
    audio = np.arange(6400, dtype=np.float32)[::2]
    result = engine.recognize(audio)
    assert providers == [["CPUExecutionProvider"]] and len(inputs) == 2
    for offset, supplied in enumerate(inputs):
        chunk = audio[offset * 1600 : (offset + 1) * 1600]
        expected = (chunk - chunk.mean()) / np.sqrt(chunk.var() + 1e-7)
        np.testing.assert_allclose(supplied[0], expected, atol=1e-6)
    assert [(p.start, p.end) for p in result.phones] == [(0, 0.04), (0.1, 0.14)]
    assert options[0].intra_op_num_threads == 2 and options[0].inter_op_num_threads == 1
    engine.recognize(np.ones(1600, np.float32))
    assert len(options) == 1 and np.count_nonzero(inputs[-1]) == 0
    engine.close()
    assert engine._session is None and engine._vocab is None
