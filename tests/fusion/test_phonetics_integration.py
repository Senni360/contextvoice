"""Optional offline integration after the phonetics worker lands on main."""

import pytest

from contextvoice.fusion import fuse
from contextvoice.types import ContextBundle, Phone, PhoneSeq, Term, Transcript, WordHyp

phonetics = pytest.importorskip("contextvoice.phonetics")


@pytest.mark.parametrize(
    "heard,spoken,written,expected",
    [
        ("cloud", "claude", "Claude", "Claude"),
        ("off provider", "auth provider", "AuthProvider", "AuthProvider"),
        ("cue", "queue", "Queue", "cue"),
    ],
)
def test_default_worker_adapter_with_real_g2p_and_fake_timed_phones(
    heard, spoken, written, expected
):
    try:
        ipa = phonetics.g2p(spoken)
    except (ImportError, OSError, RuntimeError) as exc:
        pytest.skip(f"Optional native G2P unavailable: {exc}")
    symbols = ipa.split()
    audio = PhoneSeq(
        [
            Phone(symbol, i / len(symbols), (i + 1) / len(symbols), 0.95)
            for i, symbol in enumerate(symbols)
        ]
    )
    labels = heard.split()
    base = Transcript(
        heard,
        [
            WordHyp(label, i / len(labels), (i + 1) / len(labels), 0.25)
            for i, label in enumerate(labels)
        ],
    )
    rich = fuse(base, audio, ContextBundle([Term(written, [spoken])]))
    assert rich.plain() == expected
