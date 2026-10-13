"""Conservative T3/composer terms: ordinary prose is never a substitution target.

No dictionary download is needed: plain words fail closed unless they are an
observed, explicitly known technology entity. Code shapes are separate evidence.
"""

from __future__ import annotations

import getpass
import math
import os
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from contextvoice.context.collector import _secret_path, spoken_forms
from contextvoice.types import ContextBundle, Term

# Exact observed spelling only; never turn ordinary "whisper" into "Whisper".
# This small semantic exception includes dictionary-ambiguous product names.
TECHNOLOGY_ENTITIES = frozenset(
    {
        "T3",
        "Whisper",
        "EmbeddingGemma",
        "Gemma",
        "Kokoro",
        "ContextVoice",
        "Python",
        "PyTorch",
        "Torch",
        "NumPy",
        "SciPy",
        "SQLite",
        "PostgreSQL",
        "React",
        "TypeScript",
        "JavaScript",
        "Rust",
        "Go",
        "Docker",
        "GitHub",
        "HuggingFace",
        "OpenAI",
        "Claude",
        "Gemini",
        "Parakeet",
        "CUDA",
        "ONNX",
        "FastAPI",
        "Playwright",
        "Helium",
        "Electron",
        "Vite",
        "Ollama",
        "DeepSeek",
        "OpenRouter",
        "Qwen",
        "Linux",
        "Windows",
        "macOS",
        "Kubernetes",
        "Redis",
        "Zod",
        "Tailwind",
        "WhisperEngine",
        "EmbeddingGemma2",
    }
)
_ACRONYMS = frozenset(
    {
        "ASR",
        "TTS",
        "LLM",
        "GPU",
        "CPU",
        "API",
        "SDK",
        "HTTP",
        "HTTPS",
        "JSON",
        "SQL",
        "WER",
        "IPA",
        "MCP",
        "RAG",
        "CLI",
        "UI",
        "UX",
    }
)
_TOKEN = re.compile(r"(?<![\w.])[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z0-9_-]+)*(?!\w)")
_CODE = re.compile(r"(?<!`)`([^`\r\n]{1,200})`(?!`)")
_PATH = re.compile(r"(?:[A-Za-z]:[\\/]+|\\\\|~/|/|\b[\w.-]+[\\/])[\w.@+()~/\\:-]+")
_URL = re.compile(r"\b[a-z][a-z0-9+.-]*://\S+", re.IGNORECASE)
_CAMEL = re.compile(r"[a-z][A-Z]")
_ACRONYM_PREFIX = re.compile(r"[A-Z]{2,}[A-Z][a-z]")
_SNAKE = re.compile(r"[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\Z")
_CENTRAL_ENTITY = re.compile(r"(?<!\w)(?:t3|embedding\s*gemma(?:\s*2)?)(?!\w)", re.IGNORECASE)
_WHISPER_MODEL_CONTEXT = re.compile(
    r"\b(?:ASR|transcription|transcribe|model|models|audio|speech|Kokoro|Parakeet|Gemma|T3)\b",
    re.IGNORECASE,
)
_FILE = re.compile(
    r"[A-Za-z0-9_@+-][A-Za-z0-9_.@+-]*\.(?:py|pyi|ts|tsx|js|jsx|mjs|cjs|json|md|txt|yaml|yml|toml|rs|go|c|cpp|h|hpp|cs|java|sh|ps1|sql|html|css|vue|svelte|lock|proto|xml|ini|cfg)\Z",
    re.IGNORECASE,
)


def _field(message: Any, name: str, default: str = "") -> str:
    value = (
        message.get(name, default)
        if isinstance(message, Mapping)
        else getattr(message, name, default)
    )
    return value if isinstance(value, str) else default


def _usernames(project_path: str | None) -> set[str]:
    names = {os.environ.get("USERNAME", ""), os.environ.get("USER", ""), Path.home().name}
    try:
        names.add(getpass.getuser())
    except (KeyError, OSError):
        pass
    if project_path:
        names.update(
            re.findall(r"(?:^|[\\/])(?:Users|home)[\\/]+([^\\/]+)", project_path, re.IGNORECASE)
        )
    return {name.casefold() for name in names if name}


def _candidates(text: str, excluded: set[str]) -> dict[str, str]:
    found: dict[str, str] = {}

    def add(token: str, code: bool = False) -> None:
        if token.casefold() in excluded or len(token) > 100 or _secret_path(Path(token)):
            return
        if _FILE.fullmatch(token):
            found[token] = "file"
        elif token in TECHNOLOGY_ENTITIES or token in _ACRONYMS:
            found[token] = "technology"
        elif (
            _CAMEL.search(token)
            or _ACRONYM_PREFIX.search(token)
            or _SNAKE.fullmatch(token)
            or code
            and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", token)
        ):
            found[token] = "identifier"

    # Paths have precedence over backticks/code shapes. Retain only real file
    # basenames, never directory segments or an OS account name.
    text = _URL.sub(" ", text)

    def code_path(match: re.Match[str]) -> str:
        value = match.group(1).strip()
        if "/" not in value and "\\" not in value:
            return match.group()
        name = value.replace("\\", "/").rsplit("/", 1)[-1]
        if _FILE.fullmatch(name):
            add(name)
        return " "

    text = _CODE.sub(code_path, text)

    def path(match: re.Match[str]) -> str:
        # Bare paths end at whitespace; backticked paths support spaces above.
        # A line/column suffix is metadata, not part of the basename.
        value = re.sub(r":\d+(?::\d+)?$", "", match.group()).rstrip(".,:;)")
        name = value.replace("\\", "/").rsplit("/", 1)[-1]
        if _FILE.fullmatch(name):
            add(name)
        return " "

    text = _PATH.sub(path, text)
    # Preserve observed spelling of unambiguous central names and the Whisper
    # model in acoustic/model prose. Never invent capitalisation for a word.
    for match in _CENTRAL_ENTITY.finditer(text):
        token = match.group()
        if token.casefold() not in excluded:
            found[token] = "technology"
    if _WHISPER_MODEL_CONTEXT.search(text):
        for match in re.finditer(r"(?<!\w)whisper(?!\w)", text, re.IGNORECASE):
            if match.group().casefold() not in excluded:
                found[match.group()] = "technology"
    for match in _CODE.finditer(text):
        value = match.group(1).strip()
        # Simple backticked identifiers only, not free prose, shell commands or
        # arbitrary enum values extracted from an assignment.
        add(value, code=True)
    for match in _TOKEN.finditer(text):
        add(match.group())
    return found


def collect_t3_messages(
    messages: Sequence[Any],
    *,
    title: str = "",
    touched_files: Sequence[str] = (),
    project_path: str | None = None,
    max_messages: int = 20,
    max_message_chars: int = 4000,
    max_total_message_chars: int = 24000,
    max_terms: int = 256,
) -> ContextBundle:
    """Collect chronological T3Message objects or role/text/message_id mappings.

    Newest messages receive the bounded character budget. User evidence is
    stronger; recurrence counts distinct message IDs (or distinct text/role when
    no ID is supplied), never raw token repetitions. Tools/system are ignored.
    Sanitized prose stays in bounded snippets even when it contributes no terms.
    """
    from contextvoice.context.t3 import _sanitize  # lazy: shared redactor, no import cycle

    for value in (max_messages, max_message_chars, max_total_message_chars, max_terms):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("T3 collection limits must be nonnegative integers")
    excluded = _usernames(project_path)
    clean: list[tuple[str, str, str]] = []
    remaining = max_total_message_chars
    for message in reversed(messages[-max_messages:] if max_messages else []):
        role = _field(message, "role")
        if role not in {"user", "assistant"} or remaining <= 0:
            continue
        text = _sanitize(_field(message, "text")[:64000])[: min(max_message_chars, remaining)]
        if text.strip():
            clean.append((role, text, _field(message, "message_id") or role + ":" + text))
            remaining -= len(text)
    clean.reverse()
    evidence: dict[str, dict[str, str]] = defaultdict(dict)
    kinds: dict[str, str] = {}
    for role, text, identity in clean:
        for token, kind in _candidates(text, excluded).items():
            previous = evidence[token].get(identity)
            evidence[token][identity] = "user" if "user" in (previous, role) else role
            kinds[token] = kind
    # Titles are optional supporting evidence, not user messages or recurrence.
    # Evaluators must omit titles unless known to predate the target.
    for token, kind in _candidates(_sanitize(title)[:300], excluded).items():
        kinds.setdefault(token, kind)
        evidence.setdefault(token, {})
    files: set[str] = set()
    for raw in touched_files[:256]:
        if not isinstance(raw, str) or len(raw) > 2048 or _sanitize(raw) != raw:
            continue
        parts = raw.replace("\\", "/").split("/")
        if ".." in parts or any(_secret_path(Path(part)) for part in parts) or "://" in raw:
            continue
        name = parts[-1]
        if _FILE.fullmatch(name) and name.casefold() not in excluded and len(name) <= 100:
            files.add(name)
            kinds[name] = "file"
            evidence.setdefault(name, {})
    terms = []
    for token, roles in evidence.items():
        users = sum(role == "user" for role in roles.values())
        assistants = len(roles) - users
        weight = 1.5 + (2.5 if users else 0.7 if assistants else 0)
        weight += 1.5 * math.log2(1 + users) + 0.5 * math.log2(1 + assistants)
        weight += 0.3 if kinds[token] == "technology" else 0
        weight += 0.3 if token in files else 0
        kind = "proper_noun" if kinds[token] == "technology" else kinds[token]
        terms.append(Term(token, spoken_forms(token), round(weight, 4), kind, "t3:messages"))
    terms.sort(key=lambda term: (-term.weight, term.text))
    snippets = [text[:500] for _, text, _ in clean[-8:]]
    return ContextBundle(
        terms=terms[:max_terms],
        snippets=snippets,
        summary=f"T3 context: {len(clean)} messages; {min(len(terms), max_terms)} eligible terms.",
    )
