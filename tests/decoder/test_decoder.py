"""Offline contract, adversarial-response, phonetic-gate and real logit tests."""

import contextlib
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from contextvoice.decoder import (
    ConstrainedSpanDecoder,
    NBestRescorer,
    PrefixTrieBias,
    TokenBiasFilter,
    build_uncertain_spans,
)
from contextvoice.decoder._chat import DecoderChat, decoder_spent_usd, strict_json
from contextvoice.decoder.spans import normalized_phone_distance
from contextvoice.decoder.whisper_adapter import configure_task
from contextvoice.types import (
    Candidate,
    ContextBundle,
    Phone,
    PhoneSeq,
    RichTranscript,
    Span,
    Term,
    Transcript,
    WordHyp,
)


def reply(value):
    def chat(messages, **kwargs):
        assert kwargs["tag"] == "decoder"
        assert kwargs["json_mode"] is True
        return SimpleNamespace(text=value if isinstance(value, str) else json.dumps(value))

    return chat


def phones(ipa="j u z s t e ɪ t", prob=0.9):
    symbols = ipa.split()
    return PhoneSeq(
        [Phone(s, i / len(symbols), (i + 1) / len(symbols), prob) for i, s in enumerate(symbols)]
    )


def rich():
    term = Term("useState", spoken_forms=["use state"], ipa="juzsteɪt")
    return RichTranscript(
        [
            Span(
                "use state",
                0,
                1,
                [
                    Candidate("use state", 0.5),
                    Candidate("useState", 0.9, term=term),
                    Candidate("deleteDatabase", 1, term=Term("deleteDatabase", ipa="xyz")),
                ],
            ),
            Span("here", 1, 2, [Candidate("here", 1)]),
        ],
        base=Transcript("use state here"),
        phones=phones(),
    )


def test_reranking_selects_existing_candidate_and_clears_stale_words():
    base = Transcript(
        "rename use state",
        [WordHyp("rename", 0, 1, 0.9)],
        nbest=[("rename use state", -0.3), ("rename useState", -0.4)],
    )
    engine = NBestRescorer(
        chat_fn=reply({"scores": [{"id": 0, "score": 0.1}, {"id": 1, "score": 1}]})
    )
    result = engine.rescore(base, ContextBundle([Term("useState")]))
    assert result.transcript.text == "rename useState"
    assert result.transcript.words == []
    assert base.words and base.text == "rename use state"
    assert result.selected_id == 1


@pytest.mark.parametrize(
    "response",
    [
        '{"scores":[{"id":0,"score":NaN},{"id":1,"score":1}]}',
        {"scores": [{"id": False, "score": 0.5}, {"id": 1, "score": 0.8}]},
        {"scores": [{"id": 0, "score": 0.5}, {"id": 0, "score": 0.8}]},
        {"scores": [{"id": 0, "score": 0.5}]},
        {"scores": [{"id": 0, "score": 0.5}, {"id": 1, "score": 2}]},
        {"scores": [{"id": 0, "score": 0.5}, {"id": 1, "score": 0.8}], "text": "invented"},
        '```json\n{"scores": []}\n```',
        '{"scores":[],"scores":[]}',
    ],
)
def test_invalid_nbest_response_preserves_base(response):
    base = Transcript("heard", nbest=[("other", -0.2)])
    result = NBestRescorer(chat_fn=reply(response)).rescore(base)
    assert result.transcript is base
    assert result.status.startswith("fallback:")


def test_acoustic_gate_and_tie_break():
    base = Transcript("base", nbest=[("base", -0.1), ("unrelated", -3)])
    scores = {"scores": [{"id": 0, "score": 0}, {"id": 1, "score": 1}]}
    result = NBestRescorer(llm_weight=2, chat_fn=reply(scores)).rescore(base)
    assert result.transcript.text == "base"
    assert result.scores[1]["eligible"] is False
    tied = Transcript("base", nbest=[("base", -0.1), ("other", -0.1)])
    result = NBestRescorer(
        chat_fn=reply({"scores": [{"id": 0, "score": 0.5}, {"id": 1, "score": 0.5}]})
    ).rescore(tied)
    assert result.selected_id == 0


def test_single_hypothesis_never_calls_model():
    def fail(*args, **kwargs):
        pytest.fail("unnecessary model call")

    result = NBestRescorer(chat_fn=fail).rescore(Transcript("base"))
    assert result.status == "no_alternatives"


def test_nbest_invalid_acoustic_scores_fall_back():
    result = NBestRescorer(chat_fn=reply({})).rescore(
        Transcript("heard", nbest=[("other", float("nan"))])
    )
    assert result.status == "fallback:ValueError"


def test_span_choice_filters_phonetically_unrelated_and_does_not_mutate():
    def chat(messages, **kwargs):
        request = json.loads(messages[1]["content"])["spans"][0]
        assert [c["text"] for c in request["candidates"]] == ["use state", "useState"]
        return SimpleNamespace(text='{"choices":[{"span_id":0,"candidate_id":1}]}')

    source = rich()
    result = ConstrainedSpanDecoder(chat_fn=chat, g2p=lambda _: "").decode(source)
    assert result.rich.plain() == "useState here"
    assert result.rich.spans[0].candidates[0].source == "llm"
    assert source.spans[0].best == "use state"
    assert result.rich.spans[1].best == "here"


@pytest.mark.parametrize(
    "response",
    [
        {"choices": [{"span_id": 0, "candidate_id": 2}]},
        {"choices": [{"span_id": 0, "candidate_id": "useState"}]},
        {"choices": [{"span_id": 0, "candidate_id": True}]},
        {"choices": [{"span_id": 9, "candidate_id": 1}]},
        {"choices": []},
        {"choices": [{"span_id": 0, "candidate_id": 1}, {"span_id": 0, "candidate_id": 1}]},
        {"choices": [{"span_id": 0, "candidate_id": 1}], "text": "invented"},
    ],
)
def test_invalid_span_choice_falls_back_to_heard(response):
    result = ConstrainedSpanDecoder(chat_fn=reply(response), g2p=lambda _: "").decode(rich())
    assert result.rich.plain() == "use state here"
    assert result.status.startswith("fallback:")


@pytest.mark.parametrize("evidence", [None, PhoneSeq(), phones(prob=0.1)])
def test_noisy_or_missing_phones_abstain(evidence):
    def fail(*args, **kwargs):
        pytest.fail("unnecessary model call")

    source = rich()
    source.phones = evidence
    # Even if fusion put a context candidate first, invalid evidence must abstain.
    source.spans[0].candidates.reverse()
    result = ConstrainedSpanDecoder(chat_fn=fail).decode(source)
    assert result.rich.plain() == "use state here"
    assert result.status.startswith("abstained:")


def test_phone_match_tolerates_one_noisy_phone_and_g2p_failure():
    source = rich()
    source.phones = phones("j u z s d e ɪ t")

    def unavailable(_):
        raise ImportError("G2P not installed")

    result = ConstrainedSpanDecoder(
        g2p=unavailable, chat_fn=reply({"choices": [{"span_id": 0, "candidate_id": 1}]})
    ).decode(source)
    assert result.rich.plain() == "useState here"


def test_candidate_cannot_borrow_another_terms_acoustic_evidence():
    source = rich()
    source.spans[0].candidates = [
        Candidate("use state", 0.5),
        Candidate("deleteDatabase", 0.9, term=Term("useState", ipa="juzsteɪt")),
    ]
    result = ConstrainedSpanDecoder(g2p=lambda _: "", chat_fn=reply({})).decode(source)
    assert result.rich.plain() == "use state here"
    assert result.status.startswith("abstained:")


def test_builds_multiword_uncertainty_and_keeps_confident_word():
    transcript = Transcript(
        "use state here",
        [WordHyp("use", 0, 0.4, 0.4), WordHyp("state", 0.4, 1, 0.4), WordHyp("here", 1, 2, 0.99)],
    )
    ctx = ContextBundle(
        [Term("useState", spoken_forms=["use state"], ipa="juzsteɪt"), Term("unrelated", ipa="xxx")]
    )
    result = build_uncertain_spans(transcript, phones(), ctx, g2p=lambda _: "")
    assert len(result.spans) == 2
    assert [c.text for c in result.spans[0].candidates] == ["use state", "useState"]
    assert len(result.spans[1].candidates) == 1


def test_no_timestamps_keeps_full_transcript():
    source = Transcript("preserve  punctuation!")
    result = build_uncertain_spans(source, phones(), ContextBundle())
    assert result.plain() == source.text


def test_absent_phones_preserves_identifier_punctuation_and_exact_asr_text():
    source = Transcript(
        "Edit  index.ts!",
        [
            WordHyp("Edit", 0, 0.1, 0.4),
            WordHyp("index", 0.1, 0.3, 0.4),
            WordHyp(".", 0.3, 0.4, 0.4),
            WordHyp("ts!", 0.4, 1, 0.4),
        ],
    )
    result = ConstrainedSpanDecoder(chat_fn=reply({})).transcribe(source, None)
    assert result.rich.plain() == source.text
    assert result.status.startswith("abstained:")


def test_split_identifier_fragments_stay_attached_with_phone_evidence():
    source = Transcript(
        "use state in index.ts!",
        [
            WordHyp("use", 0, 0.4, 0.4),
            WordHyp("state", 0.4, 1, 0.4),
            WordHyp("in", 1, 1.2, 0.99),
            WordHyp("index", 1.2, 1.4, 0.99),
            WordHyp(".", 1.4, 1.5, 0.99),
            WordHyp("ts!", 1.5, 2, 0.99),
        ],
    )
    ctx = ContextBundle([Term("useState", ipa="juzsteɪt")])
    decoder = ConstrainedSpanDecoder(
        g2p=lambda _: "", chat_fn=reply({"choices": [{"span_id": 0, "candidate_id": 1}]})
    )
    assert decoder.transcribe(source, phones(), ctx).rich.plain() == "useState in index.ts!"


def test_phone_distance_normalizes_spacing_and_stress():
    assert normalized_phone_distance("j u z s t e ɪ t", "/ˈjuzsteɪt/") == 0
    assert normalized_phone_distance("", "juz") == 1
    assert normalized_phone_distance("abcd", "abxd") == 0.25


def test_trie_completion_and_cancellation():
    trie = PrefixTrieBias([([1, 2, 3], 1)], strength=3)
    assert trie.sequence_bonus([1]) == 1
    assert trie.sequence_bonus([1, 2, 3]) == 3
    assert trie.sequence_bonus([1, 2, 9]) == 0
    assert trie.sequence_bonus([9, 1, 2, 3, 9]) == 3
    assert trie.sequence_bonus([1, 2, 3, 1, 2, 3]) == 6


def test_trie_shared_prefix_weights_and_suffix_restart():
    trie = PrefixTrieBias([([1, 2], 1), ([1, 3], 2), ([1, 3], 2)], strength=2)
    assert trie.sequence_bonus([1, 2]) == 2
    assert trie.sequence_bonus([1, 3]) == 4
    assert trie.sequence_bonus([1, 1, 3]) == 4
    assert trie.sequence_bonus([1, 9]) == 0


def test_actual_logits_change_argmax_and_preserve_masks_controls_prompts():
    trie = PrefixTrieBias([([1, 2], 1)], strength=4)
    hook = TokenBiasFilter(trie, sample_begin=1, text_token_limit=5)
    logits = np.array([[0.0, 0.0, -0.1, -0.2, -np.inf, 8.0, 9.0]])
    hook.apply(logits, np.array([[1, 1]]))
    assert logits[0, 2] > logits[0, 0]  # continuation changed text-token choice
    assert np.isneginf(logits[0, 4])
    assert logits[0, 5:].tolist() == [8, 9]
    # Prompt's matching token is excluded: initial root reward, no continuation.
    logits = np.zeros((1, 7))
    hook.apply(logits, np.array([[1]]))
    assert logits[0, 1] == 2 and logits[0, 2] == 0


def test_beam_reordering_uses_each_full_history():
    hook = TokenBiasFilter(
        PrefixTrieBias([([1, 2], 1)], strength=4), sample_begin=1, text_token_limit=5
    )
    first, reordered = np.zeros((2, 7)), np.zeros((2, 7))
    histories = np.array([[6, 1], [6, 3]])
    hook.apply(first, histories)
    hook.apply(reordered, histories[::-1])
    np.testing.assert_array_equal(first[::-1], reordered)


def test_configure_task_inserts_before_timestamp_filter_and_captures_nbest():
    class ApplyTimestampRules:
        pass

    tokenizer = SimpleNamespace(
        eot=8, encode=lambda s: [1, 2], decode=lambda ids: " ".join(map(str, ids))
    )
    task = SimpleNamespace(
        tokenizer=tokenizer,
        sample_begin=1,
        logit_filters=[object(), ApplyTimestampRules()],
        sequence_ranker=SimpleNamespace(rank=lambda ids, scores: [0]),
        options=SimpleNamespace(length_penalty=None),
    )
    ranker = configure_task(task, ContextBundle([Term("useState")]))
    assert isinstance(task.logit_filters[1], TokenBiasFilter)
    assert isinstance(task.logit_filters[2], ApplyTimestampRules)
    assert ranker.rank([[np.array([1, 2]), np.array([1, 3])]], [[-1.0, -2.0]]) == [0]
    assert ranker.hypotheses == [("1 2", -0.5), ("1 3", -1.0)]


def test_import_does_not_load_heavy_model_or_network_modules():
    code = (
        "import contextvoice.decoder; import sys; "
        'assert not ({"torch","whisper","faster_whisper","contextvoice.llm"} & set(sys.modules))'
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("text", ['{"a":1,"a":2}', '{"a":NaN}', "[]", "prose"])
def test_strict_json_rejects_unsafe_json(text):
    with pytest.raises(ValueError):
        strict_json(text)


def test_cloud_budget_reserves_and_blocks_without_network(tmp_path, monkeypatch):
    from contextvoice import config, llm

    monkeypatch.setattr(config, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(config, "LOCKS_DIR", tmp_path)
    monkeypatch.setattr(llm, "LEDGER", tmp_path / "ledger.jsonl")
    monkeypatch.setattr(llm, "_LEDGER_LOCK", contextlib.nullcontext())
    monkeypatch.setattr(llm, "secret", lambda _: "offline-placeholder")
    monkeypatch.setattr(llm, "_pricing", lambda _: {"prompt": 0, "completion": 0.001, "request": 0})
    calls = []

    def fake(*args, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"choices": [{"message": {"content": "{}"}}], "usage": {"cost": 0.2}},
        )

    monkeypatch.setattr(llm.httpx, "post", fake)
    client = DecoderChat("test/cloud", budget_usd=0.5)
    messages = [{"role": "user", "content": "offline test"}]
    client(messages, max_tokens=100)
    client(messages, max_tokens=100)
    with pytest.raises(llm.BudgetExceeded, match="Tag decoder budget"):
        client(messages, max_tokens=100)
    assert len(calls) == 2
    assert decoder_spent_usd(llm.LEDGER) == pytest.approx(0.4)


def test_local_chat_holds_gpu_lock(tmp_path, monkeypatch):
    from contextvoice import llm, util

    active = []

    @contextlib.contextmanager
    def lock(**kwargs):
        active.append(True)
        yield
        active.pop()

    def fake(messages, **kwargs):
        assert active
        return SimpleNamespace(text="{}", cost_usd=0)

    monkeypatch.setattr(util, "gpu_lock", lock)
    monkeypatch.setattr(llm, "chat", fake)
    DecoderChat()([])
    assert not active


def test_decoder_ledger_ignores_other_workers_and_rejects_corruption(tmp_path):
    path = tmp_path / "spend.jsonl"
    path.write_text(
        '{"tag":"decoder","cost_usd":0.1}\n{"tag":"synth-data","cost_usd":3}\n', encoding="utf-8"
    )
    assert decoder_spent_usd(path) == 0.1
    path.write_text("broken", encoding="utf-8")
    with pytest.raises(ValueError):
        decoder_spent_usd(path)
