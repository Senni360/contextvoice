"""Real cached BPE and faster-whisper prompt construction, without model loading."""

from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from contextvoice.asr import WhisperEngine
from contextvoice.asr.whisper import budgeted_context_hints
from contextvoice.config_paths import default_data_root
from contextvoice.types import ContextBundle, Term


@pytest.fixture(scope="module")
def tokenizer():
    tokenizers = pytest.importorskip("tokenizers")
    path = default_data_root() / "models/whisper/large-v3-turbo/tokenizer.json"
    if not path.is_file():
        pytest.skip("Optional local tokenizer cache; never download for review")
    return tokenizers.Tokenizer.from_file(str(path))


def contexts():
    return [
        None,
        ContextBundle(),
        ContextBundle([Term("useState")], summary="React hooks"),
        ContextBundle([Term("State"), Term("State"), Term("StateProvider"), Term(" State ")]),
        ContextBundle([Term("命名空间变量" * 8 + str(i), weight=64 - i) for i in range(64)]),
        ContextBundle(
            [Term("LongIdentifier" * 200, weight=100)]
            + [Term("HttpAdapterNamespace" + str(i), weight=64 - i) for i in range(63)],
            summary="summary " * 100,
        ),
        ContextBundle([Term("x" + str(i)) for i in range(64)], summary="难" * 500),
        ContextBundle([Term("<|startoftranscript|>"), Term("space, comma"), Term("prefix")]),
    ]


@pytest.mark.parametrize("case", range(8))
@pytest.mark.parametrize("without_timestamps", [False, True])
def test_actual_bpe_combined_budget_and_native_prefix(tokenizer, case, without_timestamps):
    from faster_whisper import WhisperModel
    from faster_whisper.tokenizer import Tokenizer

    ctx = contexts()[case]
    prompt, hotwords, diagnostics = budgeted_context_hints(ctx, 64, tokenizer)
    native_tokenizer = Tokenizer(tokenizer, multilingual=True, task="transcribe", language="en")
    previous = native_tokenizer.encode(" " + prompt.strip()) if prompt else []
    native_prompt = WhisperModel.get_prompt(
        NS(max_length=448),
        native_tokenizer,
        previous,
        without_timestamps=without_timestamps,
        hotwords=hotwords,
    )
    count = len(previous) + len(native_tokenizer.encode(" " + hotwords.strip()) if hotwords else [])
    assert count == diagnostics["combined_hint_tokens"] <= 192
    assert len(native_prompt) + 248 <= 448
    assert len(native_prompt) - count <= 8
    selected = diagnostics["effective_terms"]
    assert len(selected) == len(set(selected))
    assert all(term in diagnostics["configured_terms"] for term in selected)
    assert hotwords == (", ".join(selected) or None)
    if selected:
        native_hotwords = native_tokenizer.encode(" " + hotwords.strip())
        assert native_prompt[1 : 1 + len(native_hotwords)] == native_hotwords
    if case == 3:
        assert selected == ["State", "StateProvider"]
    if case == 5:
        assert "LongIdentifier" not in hotwords
    if case == 6:
        assert prompt is None  # One overbudget summary word is omitted intact.


def test_engine_reports_actual_selected_hints_and_clears_previous_context(tokenizer):
    calls = []

    def transcribe(audio, **kwargs):
        calls.append(kwargs)
        assert audio.dtype == np.float32 and audio.flags.c_contiguous
        return iter([]), NS()

    backend = NS(hf_tokenizer=tokenizer, transcribe=transcribe)
    engine = WhisperEngine(device="cpu", backend_factory=lambda *a, **k: backend)
    engine.transcribe(np.zeros(3200, np.float64)[::2], contexts()[5])
    assert calls[0]["hotwords"] == engine.hint_diagnostics["hotwords"]
    assert engine.hint_diagnostics["combined_hint_tokens"] <= 192
    engine.transcribe(np.zeros(1600, np.float32), None)
    assert calls[1]["initial_prompt"] is None and calls[1]["hotwords"] is None
    assert engine.hint_diagnostics["effective_count"] == 0
