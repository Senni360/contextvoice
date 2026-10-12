from concurrent.futures import ThreadPoolExecutor

import pytest

from contextvoice.phonetics import g2p, phone_distance
from contextvoice.phonetics.g2p import spoken_text


def test_identifier_splitting_and_empty_input():
    assert spoken_text("useState") == "use State"
    assert spoken_text("HTTPServer.tsx") == "HTTP Server tsx"
    assert spoken_text("auth_provider") == "auth provider"
    assert g2p("  ") == ""


def test_real_bundled_g2p_without_global_espeak():
    pytest.importorskip("espeakng_loader")
    pytest.importorskip("phonemizer")
    phones = g2p("use state")
    assert phones and "ˈ" not in phones and "|" not in phones
    assert phone_distance(phones, g2p("useState")) == 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(g2p, ["cat", "bat", "use state", "cat"] * 4))
    assert results[0] == results[3] == g2p("cat")
