"""Bounded, deterministic collectors; no model calls or network access."""

from __future__ import annotations

import fnmatch
import heapq
import json
import keyword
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
    r"(?i)(?<![A-Za-z0-9])(?:api[_-]?key|access[_-]?token|auth[_-]?token|password|passwd|"
    r"client[_-]?secret|private[_-]?key|secret[_-]?key|token|secret)\s*[\"']?\s*[:=]"
)
_SECRET_VALUE = re.compile(
    r"(?i)\b(?:sk-[A-Za-z0-9_-]{8,}|gh[pousr]_[A-Za-z0-9_]{8,}|"
    r"AKIA[A-Z0-9]{16}|Bearer\s+[A-Za-z0-9._-]+)\b"
)
_PROSE_EXT = {".md", ".mdx", ".rst", ".txt"}
_CODE_EXT = (
    _TEXT_EXT
    - _PROSE_EXT
    - {".toml", ".yaml", ".yml", ".json", ".xml", ".ipynb", ".html", ".css", ".scss"}
)
_GENERATED = ("*.min.*", "*.generated.*", "*_generated.*", "*.g.*", "*.pb.*", "*_pb2*.py")
_GENERATED_HEADER = re.compile(
    r"(?i)\b(?:auto[- ]?generated|automatically generated|generated (?:file|code)|do not edit)\b"
)
_IDENT_SHAPE = re.compile(r"[a-z][A-Z]|_|[A-Z]{2}")
# A lexical mask, not an AST: omit comments, docstrings and ordinary string literals.
_CODE_NOISE = re.compile(
    r'''"""[\s\S]*?(?:"""|$)|\x27\x27\x27[\s\S]*?(?:\x27\x27\x27|$)|"(?:\\.|[^"\\])*(?:"|$)|\x27(?:\\.|[^\x27\\])*(?:\x27|$)|`(?:\\.|[^`\\])*(?:`|$)|/\*[\s\S]*?(?:\*/|$)|//[^\n]*|\#[^\n]*'''
)
_DECLARATION = re.compile(
    r"\b(class|interface|struct|trait|enum|type|def|function|fn|func)[ \t]+([A-Za-z_]\w*)"
)
_ASSIGNMENT = re.compile(r"\b(?:export\s+)?(?:const|let|var)\s+([A-Za-z_]\w*)")
_INLINE_CODE = re.compile(r"`([^`\n]+)`")
_PY_ALL = re.compile(r"\b__all__\s*=\s*[\[(]([\s\S]*?)[\])]")
_QUOTED_NAME = re.compile(r"['\"]([A-Za-z_]\w*)['\"]")
_PY_REEXPORT = re.compile(r"\b([A-Za-z_]\w*)\s+as\s+\1\b")
_JS_EXPORT = re.compile(r"\bexport\s+(?:type\s+)?\{([^}]+)\}")
_EXPORT_MEMBER = re.compile(r"\bexports\.([A-Za-z_]\w*)")
_EXPORT_DECL = re.compile(
    r"\bexport\s+(?:default\s+)?(?:async\s+)?(function|class|const|let|interface|type)\s+([A-Za-z_]\w*)"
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
    include_generated: bool = False
    enrich_pronunciations: bool = False
    include_dependencies: bool = False

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if name not in {
                "ignore",
                "include_generated",
                "enrich_pronunciations",
                "include_dependencies",
            } and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
                raise ValueError(f"{name} must be a nonnegative integer")
        if not isinstance(self.include_generated, bool):
            raise TypeError("include_generated must be a boolean")
        if not isinstance(self.enrich_pronunciations, bool):
            raise TypeError("enrich_pronunciations must be a boolean")
        if not isinstance(self.include_dependencies, bool):
            raise TypeError("include_dependencies must be a boolean")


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
    prefix = text[line_start:key_start]
    indent = len(prefix) - len(prefix.lstrip(" \t"))
    line_end = text.find("\n", start)
    if line_end < 0:
        line_end = len(text)
    head = text[start:line_end].strip()
    pos = start
    while pos < len(text) and text[pos].isspace():
        pos += 1
    # YAML literal/folded scalars and nested maps/lists belong to their key.
    nested_quoted_key = not head and re.match(r"['\"][^\n]+?['\"]\s*:", text[pos:])
    if (
        head.startswith(("|", ">"))
        or nested_quoted_key
        or (not head and pos < len(text) and text[pos] not in "\"'[{(")
    ):
        return _continuation_end(text, line_end, indent)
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
            return _continuation_end(text, end, indent) if char in "\n\r" else end
        end += 1
    return len(text)


def _continuation_end(text: str, end: int, indent: int) -> int:
    for line in text[end:].splitlines(keepends=True):
        if line.strip() and len(line) - len(line.lstrip(" \t")) <= indent:
            break
        end += len(line)
    return end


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
            # strict realpath avoids pathlib's extra stat/non-strict fallback on Windows.
            resolved = os.path.realpath(path, strict=True)
            return not _linked(path) and os.path.commonpath((resolved, str(root))) == str(root)
        # Explicit inputs and roots must not reach a file through a linked parent.
        return not any(_linked(parent) for parent in (path.absolute(), *path.absolute().parents))
    except (OSError, ValueError):
        return False


@dataclass(slots=True)
class _Evidence:
    count: int = 0
    documents: set[str] = field(default_factory=set)
    kind: str = "other"
    relevance: float = 0.0
    strength: float = 0.0
    quality: float = 0.0
    channels: int = 0


class _Collector:
    def __init__(self, options: CollectOptions):
        self.options = options
        self.evidence: dict[str, _Evidence] = {}
        self.snippets: list[str] = []
        self.document_count = 0
        self.bytes_read = 0

    def add(
        self,
        text: str,
        source: str,
        kind: str,
        count: int,
        relevance: float,
        strength: float = 1.0,
        declared: bool = False,
        channel: int = 0,
    ) -> None:
        known = self.evidence.get(text)
        if (
            len(text) < 2
            or keyword.iskeyword(text)
            or len(text) > self.options.max_term_chars
            or (
                text.strip("_").lower() in _COMMON
                and not text.isupper()
                and not declared
                and (known is None or known.strength < 2.0)
            )
            or not text.strip("_")
        ):
            return
        entry = known
        if entry is None:
            entry = self.evidence[text] = _Evidence()
        # A repeated paragraph/minified expression cannot buy unlimited evidence.
        entry.count += min(count, 6)
        entry.documents.add(source)
        if kind == "file" or entry.kind == "other":
            entry.kind = kind
        entry.relevance = max(entry.relevance, relevance)
        entry.strength = max(entry.strength, strength)
        # Keep structural evidence paired with its source. A declaration in a
        # test must not inherit the relevance of a production-code reference.
        entry.quality = max(entry.quality, strength * relevance)
        entry.channels |= channel
        if source.startswith(("chat:", "markdown:")):
            entry.channels |= 1
        if kind == "file":
            entry.channels |= 4

    def document(
        self,
        text: str,
        source: str,
        *,
        code: bool = False,
        relevance: float = 1.0,
        snippet: bool = False,
        repo_prose: bool = False,
    ) -> None:
        text = _clean(text)
        self.document_count += 1
        # Preserve offsets so __all__ examples inside comments/docstrings cannot
        # masquerade as actual export declarations.
        identifiers = (
            _CODE_NOISE.sub(lambda match: " " * len(match.group()), text) if code else text
        )
        declarations = (
            {
                name: 4.0
                if category in {"class", "interface", "struct", "trait", "enum", "type"}
                else 2.0
                for category, name in _DECLARATION.findall(identifiers)
            }
            if code
            else {}
        )
        if code:
            for name in _ASSIGNMENT.findall(identifiers):
                declarations.setdefault(name, 1.5)
            public = {
                name
                for match in _PY_ALL.finditer(text)
                if identifiers[match.start() : match.start() + 7] == "__all__"
                for name in _QUOTED_NAME.findall(match.group(1))
            }
            if source.endswith("/__init__.py"):
                public.update(_PY_REEXPORT.findall(identifiers))
            for block in _JS_EXPORT.findall(identifiers):
                for item in block.split(","):
                    names = _TOKEN.findall(item)
                    if names:
                        public.add(names[-1])
            public.update(_EXPORT_MEMBER.findall(identifiers))
            for name in public:
                declarations[name] = 5.0
            for category, name in _EXPORT_DECL.findall(identifiers):
                declarations[name] = max(
                    declarations.get(name, 0.0),
                    5.0 if category in {"function", "class", "const", "let"} else 3.0,
                )
        marked = (
            {t for span in _INLINE_CODE.findall(text) for t in _TOKEN.findall(span)}
            if not code
            else set()
        )
        counts = Counter(_TOKEN.findall(identifiers))
        for name in declarations:
            counts[name] = max(1, counts[name])
        # Attribute/import paths and subtraction expressions still contain individually
        # speakable identifiers. Keep the full qualified spelling and its constituents.
        for token, count in list(counts.items()):
            is_file = "." in token and token.rsplit(".", 1)[-1].lower() in _EXT_NAMES
            if code and not is_file and any(separator in token for separator in ".-"):
                for component in re.split(r"[.-]", token):
                    counts[component] += count
        for token, count in counts.items():
            shaped = bool(_IDENT_SHAPE.search(token))
            if "." in token and token.rsplit(".", 1)[-1].lower() in _EXT_NAMES:
                kind = "file"
                strength = 0.55
            elif code or shaped or token in marked:
                kind = "identifier"
                strength = declarations.get(token, 1.25 if shaped else 0.45)
                if token in marked:
                    strength = max(strength, 1.4)
            elif token[0].isupper():
                kind = "proper_noun"
                strength = 0.3
            else:
                kind = "jargon"
                strength = 0.08
            if repo_prose and kind == "jargon":
                continue
            if token.startswith("_"):
                strength *= 0.5
            self.add(
                token,
                source,
                kind,
                count,
                relevance,
                strength,
                token in declarations or token in marked,
                channel=2 if repo_prose and not code else 0,
            )
        if snippet and self.options.max_snippets and self.options.snippet_chars:
            excerpt = " ".join(text.split())[: self.options.snippet_chars]
            if excerpt:
                self.snippets.append(excerpt)
                self.snippets = self.snippets[-self.options.max_snippets :]

    def read(self, path: Path, root: Path | None = None, limit: int | None = None) -> str | None:
        if not _safe_path(path, root) or _secret_path(path):
            return None
        budget = min(self.options.max_file_bytes, self.options.max_total_bytes - self.bytes_read)
        if limit is not None:
            budget = min(budget, limit)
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
        scored = []
        for text, entry in self.evidence.items():
            parts = [p.lower() for p in _PARTS.findall(text)]
            rarity = sum(p not in _COMMON for p in parts) / max(1, len(parts))
            if entry.strength >= 2.0:
                rarity = max(0.7, rarity)
            distinctive = float(entry.kind in {"identifier", "file", "proper_noun"})
            # Frequency saturates; IDF rewards project-specific terms occurring in fewer docs.
            idf = 1 + math.log((1 + self.document_count) / (1 + len(entry.documents)))
            weight = (
                (1 + math.log1p(min(entry.count, 100)))
                * (1 + 0.1 * math.log(idf))
                * (0.5 + rarity + 0.5 * distinctive)
                * entry.quality
            )
            scored.append((round(weight, 6), text, entry))
        # Materialize pronunciations/Term objects only for the bounded winners.
        key = lambda item: (-item[0], item[1])
        selected = []
        retained = set()
        # Reserve small portions for current context, filenames and repo docs;
        # unused slots return to the globally strongest candidates.
        for channel, quota in (
            (1, self.options.max_terms // 10),
            (4, self.options.max_terms // 20),
            (2, self.options.max_terms // 20),
        ):
            winners = heapq.nsmallest(
                quota,
                (item for item in scored if item[2].channels & channel and item[1] not in retained),
                key=key,
            )
            selected.extend(winners)
            retained.update(item[1] for item in winners)
        selected.extend(
            heapq.nsmallest(
                self.options.max_terms - len(selected),
                (item for item in scored if item[1] not in retained),
                key=key,
            )
        )
        selected.sort(key=key)
        terms = []
        for weight, text, entry in selected:
            terms.append(
                Term(
                    text=text,
                    spoken_forms=spoken_forms(text),
                    weight=weight,
                    kind=entry.kind,
                    source=";".join(sorted(entry.documents)[:5]),
                )
            )
        summary = "Project terms: " + ", ".join(t.text for t in terms[:30]) if terms else ""
        return ContextBundle(terms=terms, snippets=self.snippets, summary=summary)


def _matches(relative: str, is_dir: bool, rules: list[tuple[str, str]]) -> bool:
    ignored = False
    targets = {}
    for base, rule in rules:
        negate = rule.startswith("!")
        pattern = rule[1:] if negate else rule
        directory_only = pattern.endswith("/")
        pattern = pattern.strip("/")
        if not pattern or directory_only and not is_dir:
            continue
        if base not in targets:
            if base and not relative.startswith(base + "/"):
                targets[base] = None
            else:
                target = relative[len(base) + 1 :] if base else relative
                targets[base] = (target, target.split("/"))
        if targets[base] is None:
            continue
        target, components = targets[base]
        candidates = [target] if "/" in pattern or rule.lstrip("!").startswith("/") else components
        if any(fnmatch.fnmatchcase(c, pattern) for c in candidates):
            ignored = not negate
    return ignored


def _category(relative: str, suffix: str = "") -> int:
    parts = {p.lower() for p in relative.split("/")[: -1 if suffix else None]}
    if (
        parts
        & {"docs", "doc", "docs-v3", "docs-v4", "documentation", "changelog", "changes", "news"}
        or suffix in _PROSE_EXT
    ):
        return 2
    if parts & {
        "tests",
        "test",
        "__tests__",
        "__tests_dts__",
        "testing",
        "examples",
        "example",
        "docs_src",
        "playground",
        "tools",
        "assets",
        "questions",
        "bench",
        "benchmarks",
        "fixtures",
        "integration",
        "treeshake",
        "resolution",
        "tsc",
        ".github",
        "scripts",
    }:
        return 1
    if suffix and re.search(r"(?:^|/)(?:test_|conftest\.)|(?:\.test\.|\.spec\.|_test\.)", relative):
        return 1
    if suffix and suffix not in _CODE_EXT:
        return 1
    return 0


def _repo(collector: _Collector, root: Path) -> None:
    if not root.is_dir():
        raise ValueError(f"repo is not a directory: {root}")
    if not _safe_path(root):
        raise ValueError(f"repo must not traverse a symlink or reparse point: {root}")
    root = root.resolve()
    options = collector.options
    if (
        not options.max_files
        or not options.max_paths
        or not options.max_file_bytes
        or collector.bytes_read >= options.max_total_bytes
    ):
        return
    if (root / ".git").exists():
        collector.add(root.name, "repo:project", "proper_noun", 1, 1.6, strength=5.0, declared=True)
    rules = [("", pattern) for pattern in options.ignore]
    pending = [(0, "", root, rules)]
    candidates: list[list[tuple[str, Path]]] = [[], [], []]
    paths = 0
    while pending and paths < options.max_paths:
        _, relative_dir, directory, inherited = heapq.heappop(pending)
        # Check again before scanning: queued directories may have changed.
        if not _safe_path(directory, root):
            continue
        try:
            with os.scandir(directory) as entries:
                ordered = sorted(entries, key=lambda entry: entry.name)
        except OSError:
            continue
        active = inherited
        if any(entry.name == ".gitignore" for entry in ordered):
            ignore_text = collector.read(directory / ".gitignore", root)
            if ignore_text:
                active = inherited + [
                    (relative_dir, line.strip())
                    for line in ignore_text.splitlines()
                    if line.strip() and not line.lstrip().startswith("#")
                ]
        # Source directories are expanded before docs/tests even under max_paths.
        for entry in ordered:
            if paths >= options.max_paths:
                break
            paths += 1
            name = entry.name
            path = directory / name
            relative = f"{relative_dir}/{name}".lstrip("/")
            if _secret_path(path):
                continue
            try:
                is_dir = entry.is_dir(follow_symlinks=False)
                info = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if (
                stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            ):
                continue
            if is_dir:
                if name.lower() not in _IGNORE_DIRS and not _matches(relative, True, active):
                    heapq.heappush(pending, (_category(relative), relative, path, active))
            elif (
                stat.S_ISREG(info.st_mode)
                and path.suffix.lower() in _TEXT_EXT
                and name.lower() not in _LOCK_NAMES
                and not _matches(relative, False, active)
                and (
                    options.include_generated
                    or not any(fnmatch.fnmatchcase(name.lower(), p) for p in _GENERATED)
                )
            ):
                candidates[_category(relative, path.suffix.lower())].append((relative, path))
    for group in candidates:
        group.sort(key=lambda item: item[0])
    docs = max(1, options.max_files // 10) if options.max_files > 1 else 0
    auxiliary = options.max_files // 10
    quotas = [options.max_files - docs - auxiliary, auxiliary, docs]
    byte_budget = max(0, options.max_total_bytes - collector.bytes_read)
    reserved_aux = byte_budget // 10 if candidates[1] and quotas[1] else 0
    reserved_docs = byte_budget // 10 if candidates[2] and quotas[2] else 0
    byte_quotas = [byte_budget - reserved_aux - reserved_docs, reserved_aux, reserved_docs]
    positions = [0, 0, 0]
    files = 0

    def consume(category: int, file_limit: int, byte_limit: int) -> None:
        nonlocal files
        read = accepted = 0
        while (
            positions[category] < len(candidates[category])
            and accepted < file_limit
            and read < byte_limit
        ):
            relative, path = candidates[category][positions[category]]
            positions[category] += 1
            before = collector.bytes_read
            content = collector.read(path, root, byte_limit - read)
            read += collector.bytes_read - before
            if content is None or (
                not options.include_generated and _GENERATED_HEADER.search(content[:2000])
            ):
                continue
            accepted += 1
            files += 1
            source = "repo:" + relative
            relevance = (1.6, 0.5, 0.45)[category]
            if options.include_dependencies:
                from .project_lexicon import _add_dependencies

                _add_dependencies(collector, path.name, content, source)
            collector.add(path.name, source, "file", 1, relevance, strength=0.45)
            if options.include_dependencies and (
                path.name in {"package.json", "pyproject.toml", "Cargo.toml"}
                or path.name.startswith("requirements")
                and path.name.endswith(".txt")
            ):
                # Structured manifests contribute names, never scripts/URLs/values.
                continue
            collector.document(
                content,
                source,
                code=path.suffix.lower() in _CODE_EXT,
                relevance=relevance,
                repo_prose=category != 0,
            )

    for category in (0, 2, 1):
        consume(category, quotas[category], byte_quotas[category])
    # Return unused reservations to real source first, while preserving hard totals.
    consume(0, options.max_files - files, options.max_total_bytes - collector.bytes_read)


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
    bundle = collector.bundle()
    if collector.options.enrich_pronunciations:
        from .pronunciation import enrich_context

        bundle = enrich_context(bundle)
    return bundle
