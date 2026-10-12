"""Bounded, deterministic collectors; no model calls or network access."""

from __future__ import annotations

import fnmatch
import json
import math
import os
import re
import stat
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from contextvoice.types import ContextBundle, Term

# A deliberately small offline common-word list, not a statistical language model.
_COMMON = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "of",
    "to",
    "in",
    "on",
    "for",
    "from",
    "with",
    "without",
    "by",
    "as",
    "at",
    "is",
    "are",
    "be",
    "been",
    "was",
    "were",
    "it",
    "its",
    "this",
    "that",
    "these",
    "those",
    "i",
    "you",
    "we",
    "they",
    "he",
    "she",
    "my",
    "your",
    "our",
    "their",
    "can",
    "could",
    "will",
    "would",
    "should",
    "may",
    "must",
    "do",
    "does",
    "did",
    "not",
    "no",
    "yes",
    "if",
    "else",
    "then",
    "when",
    "where",
    "why",
    "how",
    "all",
    "any",
    "some",
    "more",
    "most",
    "much",
    "very",
    "just",
    "use",
    "using",
    "used",
    "get",
    "set",
    "add",
    "remove",
    "new",
    "old",
    "make",
    "run",
    "test",
    "tests",
    "testing",
    "file",
    "files",
    "path",
    "name",
    "names",
    "value",
    "values",
    "data",
    "text",
    "string",
    "number",
    "list",
    "dict",
    "map",
    "true",
    "false",
    "none",
    "null",
    "return",
    "import",
    "export",
    "class",
    "def",
    "function",
    "const",
    "let",
    "var",
    "public",
    "private",
    "static",
    "async",
    "await",
    "try",
    "catch",
    "except",
    "finally",
    "raise",
    "throw",
    "pass",
    "break",
    "continue",
    "while",
    "switch",
    "case",
    "default",
    "int",
    "float",
    "bool",
    "str",
    "self",
    "cls",
    "super",
    "void",
    "type",
    "read",
    "write",
    "open",
    "close",
    "start",
    "end",
    "input",
    "output",
    "error",
    "errors",
    "result",
    "results",
    "code",
    "project",
    "please",
    "want",
    "need",
    "change",
    "update",
    "fix",
    "help",
    "message",
    "content",
    "user",
    "assistant",
    "system",
    "about",
    "after",
    "before",
    "between",
    "into",
    "also",
    "only",
    "other",
    "each",
    "find",
    "call",
    "called",
    "create",
    "object",
    "key",
    "keys",
    "id",
    "index",
    "length",
    "count",
    "time",
    "date",
    "sort",
    "print",
    "log",
    "len",
    "range",
    "main",
    "module",
    "interface",
    "extends",
    "implements",
    "package",
    "require",
    "include",
    "namespace",
    "select",
    "delete",
    "insert",
    "example",
    "implementation",
    "request",
    "response",
    "api",
    "http",
    "json",
    "html",
    "css",
    "python",
    "local",
    "global",
    "directory",
    "folder",
    "build",
    "install",
    "version",
    "options",
    "option",
    "configuration",
    "context",
    "summary",
    "snippets",
    "terms",
    "source",
    "weight",
    "kind",
    "spoken",
    "forms",
    "constructor",
    "debug",
    "assert",
    "undefined",
    "typeof",
    "instanceof",
    "yield",
    "lambda",
    "elif",
    "theirs",
    "us",
    "me",
    "them",
    "has",
    "have",
    "had",
    "what",
    "which",
    "who",
    "up",
    "down",
    "out",
    "off",
    "one",
    "two",
    "three",
}
_IGNORE_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "venv",
    ".venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    ".next",
    ".nuxt",
    ".cache",
    "dist",
    "build",
    "target",
    "coverage",
    "vendor",
    ".tox",
    ".idea",
}
_TEXT_EXT = {
    ".py",
    ".pyi",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".mjs",
    ".cjs",
    ".java",
    ".kt",
    ".kts",
    ".go",
    ".rs",
    ".c",
    ".h",
    ".cc",
    ".cpp",
    ".hpp",
    ".cs",
    ".swift",
    ".rb",
    ".php",
    ".scala",
    ".sh",
    ".ps1",
    ".sql",
    ".vue",
    ".svelte",
    ".html",
    ".css",
    ".scss",
    ".md",
    ".mdx",
    ".rst",
    ".txt",
    ".toml",
    ".yaml",
    ".yml",
    ".json",
    ".xml",
    ".graphql",
    ".proto",
    ".tf",
    ".ex",
    ".exs",
    ".dart",
    ".clj",
    ".cljs",
    ".lua",
    ".r",
    ".jl",
    ".fs",
    ".fsx",
    ".vb",
    ".ipynb",
}
_EXT_NAMES = {extension[1:] for extension in _TEXT_EXT}
_LOCK_NAMES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "uv.lock",
    "poetry.lock",
    "cargo.lock",
    "composer.lock",
}
_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:[.-][A-Za-z0-9_]+)*")
_PARTS = re.compile(r"[A-Z]+(?=[A-Z][a-z]|[0-9]|$)|[A-Z]?[a-z]+|[0-9]+")
_SECRET_LINE = re.compile(
    r"(?i)(?:api[_-]?key|access[_-]?token|auth[_-]?token|password|passwd|"
    r"client[_-]?secret|private[_-]?key|secret[_-]?key|token|secret)\s*[\"']?\s*[:=]"
)
_SECRET_VALUE = re.compile(
    r"(?i)\b(?:sk-[A-Za-z0-9_-]{8,}|gh[pousr]_[A-Za-z0-9_]{8,}|"
    r"AKIA[A-Z0-9]{16}|Bearer\s+[A-Za-z0-9._-]+)\b"
)


@dataclass(frozen=True)
class CollectOptions:
    """Hard resource limits; scores and traversal do not depend on wall-clock time."""

    max_terms: int = 500
    max_files: int = 1000
    max_paths: int = 10000
    max_file_bytes: int = 256_000
    max_total_bytes: int = 8_000_000
    max_chat_messages: int = 100
    max_snippets: int = 12
    snippet_chars: int = 500
    max_term_chars: int = 100
    ignore: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if name != "ignore" and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a nonnegative integer")


def spoken_forms(text: str) -> list[str]:
    """Split camel/snake case and acronyms; include filename extension pronunciations."""

    def words(part: str) -> str:
        tokens = _PARTS.findall(part)
        return " ".join(
            " ".join(t.lower()) if t.isupper() and len(t) > 1 else t.lower() for t in tokens
        )

    chunks = re.split(r"[./\\]", text)
    spoken = [words(chunk) for chunk in chunks]
    full = " dot ".join(s for s in spoken if s)
    forms = [full]
    if len(chunks) > 1 and chunks[-1].lower() in _EXT_NAMES:
        extension = " ".join(chunks[-1].lower())
        forms.insert(0, " dot ".join(spoken[:-1]) + " dot " + extension)
        forms.append(" dot ".join(spoken[:-1]))
    # ASR often renders acronyms as a single word, so retain that alternative too.
    if text.isupper() and len(chunks) == 1:
        forms.append(text.lower().replace("_", " "))
    return list(dict.fromkeys(f for f in forms if f))


def _secret_path(path: Path) -> bool:
    name = path.name.lower()
    return (
        name == ".env"
        or name.startswith(".env.")
        or name.endswith((".pem", ".key", ".p12", ".pfx", ".keystore"))
        or any(word in name for word in ("credential", "secret", "id_rsa", "id_ed25519"))
    )


def _clean(text: str) -> str:
    # Redact values as spans, including nested JSON and YAML continuation blocks.
    # Do this before tokenization/snippets, even for truncated or embedded fragments.
    text = re.sub(
        r"-----BEGIN [^-]*PRIVATE KEY-----.*?-----END [^-]*PRIVATE KEY-----",
        "",
        text,
        flags=re.DOTALL,
    )
    pieces = []
    cursor = 0
    for match in _SECRET_LINE.finditer(text):
        if match.start() < cursor:
            continue
        pieces.append(text[cursor : match.start()])
        cursor = _secret_end(text, match.end(), match.start())
    pieces.append(text[cursor:])
    return _SECRET_VALUE.sub("", "".join(pieces))


def _secret_end(text: str, start: int, key_start: int) -> int:
    """Fail closed for unterminated quoted/container values; keep adjacent keys."""
    line_start = text.rfind("\n", 0, key_start) + 1
    indent = len(text[line_start:]) - len(text[line_start:].lstrip(" \t"))
    line_end = text.find("\n", start)
    if line_end < 0:
        line_end = len(text)
    head = text[start:line_end].strip()
    pos = start
    while pos < len(text) and text[pos].isspace():
        pos += 1
    # YAML literal/folded scalars and nested maps/lists belong to their key.
    if head.startswith(("|", ">")) or (
        not head and pos < len(text) and text[pos] not in "\"'[{("
    ):
        end = line_end
        for line in text[line_end:].splitlines(keepends=True):
            if line.strip() and len(line) - len(line.lstrip(" \t")) <= indent:
                break
            end += len(line)
        return end
    stack = []
    quote = ""
    end = pos
    container = pos < len(text) and text[pos] in "[{("
    quoted = pos < len(text) and text[pos] in "\"'"
    while end < len(text):
        char = text[end]
        if quote:
            if char == "\\":
                end += 2
                continue
            if text.startswith(quote, end):
                end += len(quote)
                quote = ""
                if quoted and not stack:
                    return end
                continue
        elif char in "\"'":
            quote = char * 3 if text.startswith(char * 3, end) else char
            end += len(quote)
            continue
        elif char in "[{(":
            stack.append({"[": "]", "{": "}", "(": ")"}[char])
        elif stack and char == stack[-1]:
            stack.pop()
            if container and not stack:
                return end + 1
        elif not stack and char in ",\n}\r":
            return end
        end += 1
    return len(text)


def _linked(path: Path) -> bool:
    """Reject symlinks and every Windows reparse point, including junctions."""
    try:
        info = path.lstat()
        return stat.S_ISLNK(info.st_mode) or bool(
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        )
    except OSError:
        return True


def _safe_path(path: Path, root: Path | None = None) -> bool:
    try:
        if root is not None:
            return not _linked(path) and path.resolve().is_relative_to(root)
        # Explicit inputs and roots must not reach a file through a linked parent.
        return not any(_linked(parent) for parent in (path.absolute(), *path.absolute().parents))
    except (OSError, ValueError):
        return False


@dataclass
class _Evidence:
    count: int = 0
    documents: set[str] = field(default_factory=set)
    sources: set[str] = field(default_factory=set)
    kind: str = "other"
    relevance: float = 0.0


class _Collector:
    def __init__(self, options: CollectOptions):
        self.options = options
        self.evidence: dict[str, _Evidence] = {}
        self.snippets: list[str] = []
        self.document_count = 0
        self.bytes_read = 0

    def add(self, text: str, source: str, kind: str, count: int, relevance: float) -> None:
        if (
            len(text) < 2
            or len(text) > self.options.max_term_chars
            or (text.strip("_").lower() in _COMMON and not text.isupper())
            or not text.strip("_")
        ):
            return
        entry = self.evidence.setdefault(text, _Evidence())
        entry.count += count
        entry.documents.add(source)
        entry.sources.add(source)
        if kind == "file" or entry.kind == "other":
            entry.kind = kind
        entry.relevance = max(entry.relevance, relevance)

    def document(
        self,
        text: str,
        source: str,
        *,
        code: bool = False,
        relevance: float = 1.0,
        snippet: bool = False,
    ) -> None:
        text = _clean(text)
        self.document_count += 1
        counts = Counter(_TOKEN.findall(text))
        # Attribute/import paths and subtraction expressions still contain individually
        # speakable identifiers. Keep the full qualified spelling and its constituents.
        for token, count in list(counts.items()):
            is_file = "." in token and token.rsplit(".", 1)[-1].lower() in _EXT_NAMES
            if code and not is_file and any(separator in token for separator in ".-"):
                for component in re.split(r"[.-]", token):
                    counts[component] += count
        for token, count in counts.items():
            if "." in token and token.rsplit(".", 1)[-1].lower() in _EXT_NAMES:
                kind = "file"
            elif code or "_" in token or any(c.isupper() for c in token[1:]):
                kind = "identifier"
            elif token[0].isupper():
                kind = "proper_noun"
            else:
                kind = "jargon"
            self.add(token, source, kind, count, relevance)
        if snippet and self.options.max_snippets and self.options.snippet_chars:
            excerpt = " ".join(text.split())[: self.options.snippet_chars]
            if excerpt:
                self.snippets.append(excerpt)
                self.snippets = self.snippets[-self.options.max_snippets :]

    def read(self, path: Path, root: Path | None = None) -> str | None:
        if not _safe_path(path, root) or _secret_path(path):
            return None
        budget = min(self.options.max_file_bytes, self.options.max_total_bytes - self.bytes_read)
        if budget <= 0:
            return None
        try:
            with path.open("rb") as stream:
                data = stream.read(budget)
            self.bytes_read += len(data)
            if b"\x00" in data:
                return None
            return data.decode("utf-8-sig", errors="strict")
        except (OSError, UnicodeError):
            return None

    def bundle(self) -> ContextBundle:
        terms = []
        for text, entry in self.evidence.items():
            parts = [p.lower() for p in _PARTS.findall(text)]
            rarity = sum(p not in _COMMON for p in parts) / max(1, len(parts))
            distinctive = float(entry.kind in {"identifier", "file", "proper_noun"})
            # Frequency saturates; IDF rewards project-specific terms occurring in fewer docs.
            idf = 1 + math.log((1 + self.document_count) / (1 + len(entry.documents)))
            weight = (
                (1 + math.log1p(entry.count))
                * (1 + 0.3 * math.log(idf))
                * (0.5 + rarity + 0.5 * distinctive)
                * entry.relevance
            )
            terms.append(
                Term(
                    text=text,
                    spoken_forms=spoken_forms(text),
                    weight=round(weight, 6),
                    kind=entry.kind,
                    source=";".join(sorted(entry.sources)[:5]),
                )
            )
        terms.sort(key=lambda term: (-term.weight, term.text))
        terms = terms[: self.options.max_terms]
        summary = "Project terms: " + ", ".join(t.text for t in terms[:30]) if terms else ""
        return ContextBundle(terms=terms, snippets=self.snippets, summary=summary)


def _matches(relative: str, is_dir: bool, rules: list[tuple[str, str]]) -> bool:
    ignored = False
    for base, rule in rules:
        negate = rule.startswith("!")
        pattern = rule[1:] if negate else rule
        directory_only = pattern.endswith("/")
        pattern = pattern.strip("/")
        if not pattern or directory_only and not is_dir:
            continue
        if base:
            if not relative.startswith(base + "/"):
                continue
            target = relative[len(base) + 1 :]
        else:
            target = relative
        candidates = (
            [target] if "/" in pattern or rule.lstrip("!").startswith("/") else target.split("/")
        )
        if any(fnmatch.fnmatchcase(c, pattern) for c in candidates):
            ignored = not negate
    return ignored


def _repo(collector: _Collector, root: Path) -> None:
    if not root.is_dir():
        raise ValueError(f"repo is not a directory: {root}")
    if not _safe_path(root):
        raise ValueError(f"repo must not traverse a symlink or reparse point: {root}")
    root = root.resolve()
    options = collector.options
    rules = [("", pattern) for pattern in options.ignore]
    inherited: dict[str, list[tuple[str, str]]] = {}
    files = paths = 0
    for directory, dirs, names in os.walk(root, followlinks=False):
        relative_dir = Path(directory).relative_to(root).as_posix()
        if relative_dir == ".":
            relative_dir = ""
        parent = Path(relative_dir).parent.as_posix()
        active = list(inherited.get(parent if parent != "." else "", rules))
        ignore_path = Path(directory) / ".gitignore"
        if ignore_path.is_file():
            ignore_text = collector.read(ignore_path, root)
            if ignore_text:
                active.extend(
                    (relative_dir, line.strip())
                    for line in ignore_text.splitlines()
                    if line.strip() and not line.lstrip().startswith("#")
                )
        inherited[relative_dir] = active
        kept = []
        for name in sorted(dirs):
            paths += 1
            if paths > options.max_paths:
                return
            relative = f"{relative_dir}/{name}".lstrip("/")
            path = Path(directory) / name
            if (
                name.lower() not in _IGNORE_DIRS
                and _safe_path(path, root)
                and not _secret_path(path)
                and not _matches(relative, True, active)
            ):
                kept.append(name)
        dirs[:] = kept
        for name in sorted(names):
            paths += 1
            if paths > options.max_paths or files >= options.max_files:
                return
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            if (
                name.lower() in _LOCK_NAMES
                or _secret_path(path)
                or not _safe_path(path, root)
                or _matches(relative, False, active)
                or path.suffix.lower() not in _TEXT_EXT
            ):
                continue
            content = collector.read(path, root)
            if content is None:
                continue
            files += 1
            source = "repo:" + relative
            collector.add(name, source, "file", 1, 1.15)
            collector.document(
                content, source, code=path.suffix.lower() not in {".md", ".mdx", ".rst", ".txt"}
            )


def _chat_texts(value: Any) -> list[str]:
    """Read only message text, never arbitrary export metadata/tool payloads."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [text for item in value for text in _chat_texts(item)]
    if not isinstance(value, dict):
        return []
    if value.get("role", value.get("sender")) in {"tool", "system"}:
        return []
    if value.get("type") in {"tool_use", "tool_result", "thinking", "image"}:
        return []
    for key in ("messages", "chat_messages", "conversations", "threads", "turns"):
        if key in value:
            return _chat_texts(value[key])
    if "message" in value:
        return _chat_texts(value["message"])
    for key in ("content", "text", "parts"):
        if key in value:
            parts = _chat_texts(value[key])
            if parts:
                # Content blocks belong to one turn; message caps and recency apply
                # to turns, not to every individual block in a Claude/T3 message.
                return ["\n".join(parts)]
    return []


def _input_text(collector: _Collector, value: str | Path) -> tuple[str, str]:
    if isinstance(value, Path):
        if not value.is_file():
            raise FileNotFoundError(value)
        return collector.read(value) or "", value.name
    # Existing file strings are paths; other strings are literal text.
    try:
        candidate = Path(value)
        if "\n" not in value and candidate.is_file():
            return collector.read(candidate) or "", candidate.name
    except (OSError, ValueError):
        pass
    budget = min(
        collector.options.max_file_bytes, collector.options.max_total_bytes - collector.bytes_read
    )
    data = value.encode("utf-8")[: max(0, budget)]
    collector.bytes_read += len(data)
    return data.decode("utf-8", errors="ignore"), "inline"


def collect(
    *,
    repo: str | Path | None = None,
    markdown: Iterable[str | Path] | str | Path | None = None,
    chat: str | Path | dict | list | None = None,
    options: CollectOptions | None = None,
) -> ContextBundle:
    """Collect exact project terms from repo, markdown and plain/T3/Claude chat.

    String inputs may be existing paths or literal text. Use Path for strict paths.
    JSON/JSONL chats are accepted, as are parsed exports; messages run oldest to newest.
    """
    collector = _Collector(options or CollectOptions())
    # Explicit user context has first claim on the shared read budget. A large repo
    # must not silently consume the budget intended for the current conversation.
    if isinstance(markdown, (str, Path)):
        markdown = [markdown]
    for index, value in enumerate(markdown or []):
        text, name = _input_text(collector, value)
        collector.document(text, f"markdown:{index}:{name}", relevance=1.3, snippet=True)
    if chat is not None:
        if isinstance(chat, (str, Path)):
            text, _ = _input_text(collector, chat)
            try:
                chat = json.loads(text)
            except ValueError:
                lines = [line for line in text.splitlines() if line.strip()]
                try:
                    chat = [json.loads(line) for line in lines]
                except ValueError as error:
                    if text.lstrip().startswith(("{", "[")):
                        raise ValueError(
                            "invalid or truncated chat JSON; increase byte limits"
                        ) from error
                    # Redact before splitting plain-text turns: otherwise a
                    # credential key is disconnected from its continuation.
                    chat = [line for line in _clean(text).splitlines() if line.strip()]
        else:
            # Parsed inputs get the same total-byte bound as on-disk JSON.
            encoded, _ = _input_text(collector, json.dumps(chat, ensure_ascii=False))
            try:
                chat = json.loads(encoded)
            except ValueError as error:
                raise ValueError("parsed chat exceeds collection byte limits") from error
        messages = _chat_texts(chat)
        messages = (
            messages[-collector.options.max_chat_messages :]
            if collector.options.max_chat_messages
            else []
        )
        for index, message in enumerate(messages):
            recency = (index + 1) / max(1, len(messages))
            collector.document(
                message, f"chat:{index}", relevance=1.3 + 0.7 * recency, snippet=True
            )
    if repo is not None:
        _repo(collector, Path(repo))
    return collector.bundle()
