"""Lazy, thread-safe phonemizer backed by the wheel-bundled eSpeak NG DLL."""

from __future__ import annotations

import os
import re
import threading
from functools import lru_cache

from .phones import tokenize_ipa

_LOCK = threading.RLock()
_BACKENDS: dict[str, object] = {}
_DLL_HANDLES: list[object] = []


def _backend(language: str):
    if language in _BACKENDS:
        return _BACKENDS[language]
    try:
        import espeakng_loader
        from phonemizer.backend import EspeakBackend
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
    except ImportError as exc:
        raise RuntimeError(
            "G2P requires phonemizer and espeakng-loader in the active venv"
        ) from exc
    library = espeakng_loader.get_library_path()
    data = espeakng_loader.get_data_path()
    EspeakWrapper.set_library(library)
    # phonemizer 3.3 has no set_data_path; the DLL reads this environment variable.
    # Later upstream/fork releases also accept the explicit wrapper path.
    os.environ["ESPEAK_DATA_PATH"] = data
    if hasattr(EspeakWrapper, "set_data_path"):
        EspeakWrapper.set_data_path(data)
    if os.name == "nt" and not _DLL_HANDLES:
        _DLL_HANDLES.append(os.add_dll_directory(os.path.dirname(library)))
    backend = EspeakBackend(
        language=language,
        with_stress=False,
        preserve_punctuation=False,
        language_switch="remove-flags",
    )
    _BACKENDS[language] = backend
    return backend


def spoken_text(text: str) -> str:
    """Split camelCase/snake_case identifiers; explicit Term.spoken_forms take precedence."""
    text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", text)
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return re.sub(r"[_/\\.\-]+", " ", text).strip()


@lru_cache(maxsize=16384)
def g2p(text: str, language: str = "en-us") -> str:
    """Return space-separated, unstressed IPA, without a global eSpeak executable.

    Native/backend imports happen on first nonempty call. Cached per text/language.
    A lock serializes access to the native eSpeak state.
    """
    if not isinstance(text, str):
        raise TypeError("g2p expects text")
    if not text.strip():
        return ""
    with _LOCK:
        backend = _backend(language)
        from phonemizer.separator import Separator

        result = backend.phonemize(
            [spoken_text(text)],
            separator=Separator(phone=" ", word=" | ", syllable=""),
            strip=True,
            njobs=1,
        )[0]
    return " ".join(tokenize_ipa(result))
