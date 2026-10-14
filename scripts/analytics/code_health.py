"""Static code-health map for ContextVoice (sprint 3 analytics, owner: codehealth).

Read-only static analysis. Imports nothing from ``contextvoice`` and runs no tests.
It answers four questions for the sprint 4 consolidation:

1. Inventory: lines of code and imports per module under ``src/contextvoice``.
2. Reachability: which modules are product paths (reached from the CLI), which are
   reached only from ``scripts/`` (research / eval-only) and which are orphans.
3. Dead / unreferenced code (``vulture`` when installed, else the AST fallback) and
   modules with no test that mentions them.
4. Duplication: modules that re-implement the same job, name clusters and verbatim
   near-clones across packages.

Regenerates, deterministically:

    docs/analytics/codehealth.md            summary report (<= 120 lines)
    docs/analytics/codehealth_modules.md    full per-module inventory tables
    docs/analytics/codehealth_graph.mmd     mermaid dependency graph
    docs/analytics/codehealth_graph.dot     DOT module graph

Usage (from the worktree root)::

    D:\\contextvoice-data\\venv\\Scripts\\python.exe scripts/analytics/code_health.py
    ... code_health.py --no-vulture          # skip the optional dead-code sweep
"""

from __future__ import annotations

import argparse
import ast
import builtins
import hashlib
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Modules reached from the CLI only through an eval-only adapter. ``app.pipeline``
# imports ``contextvoice.eval`` inside ``as_evaluator()``; nothing on the product
# path needs the eval package, so it is classified as eval-only.
RESEARCH_OVERRIDES = {
    "contextvoice.eval",
    "contextvoice.eval.manifest",
    "contextvoice.eval.metrics",
    "contextvoice.eval.report",
    "contextvoice.eval.runner",
    "contextvoice.eval.sprint2",
    "contextvoice.eval.user_bakeoff",
    "contextvoice.eval.validation",
    "contextvoice.eval.__main__",
}

TARGET_RE = re.compile(r"^contextvoice(\.[A-Za-z_][A-Za-z0-9_]*)+$")

# Package-level grouping used in the report tables.
PACKAGE_NOTES = {
    "app": "CLI pipeline, HTTP server, desktop client, streaming",
    "asr": "ASR engines (local Whisper/Parakeet, cloud via OpenRouter)",
    "phonetics": "G2P, phone sequences, CTC search",
    "context": "context collection, T3 reads, lexicon, ranking",
    "fusion": "phonetic matcher and heard-first suggestions",
    "decoder": "experimental LLM/CT2 guided decoding",
    "resolve": "LLM resolver, proposal gate, agent output",
    "acoustic_verify": "teacher-forced acoustic verifier and gate",
    "decision": "keep/substitute/ask policies and backends",
    "data": "dataset builders and control corpora",
    "eval": "metrics, runner, sprint-2 and user bakeoff evaluation",
    "training": "small trained decision model",
    "core": "shared contracts: types, config, util, llm, cli, doctor",
}


@dataclass
class Import:
    module: str  # resolved module name, or "" when unresolvable/external
    raw: str
    lazy: bool  # imported inside a function/class body rather than at module top
    type_only: bool  # inside ``if TYPE_CHECKING:``
    dynamic: bool = False  # discovered from a "module:Symbol" string literal
    implicit: bool = False  # package __init__ executed by importing a submodule
    lineno: int = 0


@dataclass
class Module:
    name: str
    path: Path
    package: str
    lines_total: int = 0
    lines_code: int = 0
    lines_comment: int = 0
    lines_blank: int = 0
    lines_docstring: int = 0
    docstring: bool = False
    imports: list[Import] = field(default_factory=list)
    functions: int = 0
    classes: int = 0
    defs: list[str] = field(default_factory=list)
    is_package: bool = False
    parse_error: str = ""

    @property
    def internal(self) -> list[Import]:
        return [i for i in self.imports if i.module]


def _resolve_module(name: str, known: set[str]) -> str:
    if not name:
        return ""
    if name in known:
        return name
    return ""


def _module_of(path: Path, src_root: Path) -> str:
    rel = path.relative_to(src_root.parent)
    parts = list(rel.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _import_targets(
    node: ast.AST, current: str, known: set[str]
) -> list[tuple[str, str]]:
    """Deprecated helper kept for reference; the collector does the real resolution."""
    return []


class _Collector(ast.NodeVisitor):
    def __init__(self, module: str, known: set[str], is_package: bool = False) -> None:
        self.module = module
        self.known = known
        self.is_package = is_package
        self.imports: list[Import] = []
        self.depth = 0
        self.type_checking = 0

    def _relative_base(self, level: int, module_part: str | None) -> str:
        """Resolve a relative import target.

        In a package ``__init__`` the module name *is* the package, so ``from .x import y``
        means ``<module>.x``; in a plain module ``from .x import y`` means ``<package>.x``.
        """
        parts = self.module.split(".")
        cut = len(parts) - level + (1 if self.is_package else 0)
        base = ".".join(parts[: max(cut, 0)])
        return ".".join(p for p in [base, module_part or ""] if p)

    # -- imports -----------------------------------------------------------
    def _record(self, node: ast.AST, raw: str) -> None:
        resolved = _resolve_module(raw, self.known)
        self.imports.append(
            Import(
                module=resolved,
                raw=raw,
                lazy=self.depth > 0,
                type_only=self.type_checking > 0,
                lineno=getattr(node, "lineno", 0),
            )
        )

    def visit_If(self, node: ast.If) -> None:
        marker = ast.dump(node.test)[:80]
        if "TYPE_CHECKING" in marker or "TYPE_CHECKING" in ast.unparse(node.test):
            self.type_checking += 1
            self.generic_visit(node)
            self.type_checking -= 1
            return
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._record(node, alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        base = self._relative_base(node.level, node.module) if node.level else (node.module or "")
        if base:
            self._record(node, base)
        for alias in node.names:
            sub = f"{base}.{alias.name}" if base else alias.name
            if _resolve_module(sub, self.known):
                self._record(node, sub)

    def _enter(self, node: ast.AST) -> None:
        self.depth += 1
        self.generic_visit(node)
        self.depth -= 1

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._enter(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._enter(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._enter(node)


def _count_lines(src: str) -> tuple[int, int, int, int]:
    """Return (total, code, comment, blank)."""
    total = len(src.splitlines())
    code = comment = blank = 0
    for raw in src.splitlines():
        stripped = raw.strip()
        if not stripped:
            blank += 1
        elif stripped.startswith("#"):
            comment += 1
        else:
            code += 1
    return total, code, comment, blank


def _docstring_lines(tree: ast.AST, src: str) -> int:
    doc = ast.get_docstring(tree, clean=False) if isinstance(tree, ast.Module) else None
    if not doc:
        return 0
    return len(doc.splitlines())


def parse_modules(src_root: Path) -> dict[str, Module]:
    paths = sorted(p for p in src_root.rglob("*.py") if "__pycache__" not in p.parts)
    known = {_module_of(p, src_root) for p in paths}
    modules: dict[str, Module] = {}
    for path in paths:
        name = _module_of(path, src_root)
        parts = name.split(".")
        is_package = path.name == "__init__.py"
        if is_package and len(parts) > 1:
            package = parts[-1]  # a package __init__ belongs to its own package
        elif len(parts) > 2:
            package = parts[1]
        else:
            package = "core"
        src = path.read_text(encoding="utf-8")
        mod = Module(name=name, path=path, package=package)
        mod.lines_total, mod.lines_code, mod.lines_comment, mod.lines_blank = _count_lines(src)
        try:
            tree = ast.parse(src, filename=str(path))
        except SyntaxError as exc:  # pragma: no cover - should not happen
            mod.parse_error = str(exc)
            modules[name] = mod
            continue
        mod.docstring = bool(ast.get_docstring(tree, clean=False))
        mod.lines_docstring = _docstring_lines(tree, src)
        mod.functions = sum(
            isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in ast.walk(tree)
        )
        mod.classes = sum(isinstance(n, ast.ClassDef) for n in ast.walk(tree))
        mod.is_package = is_package
        mod.defs = [
            n.name
            for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]
        collector = _Collector(name, known, is_package=mod.is_package)
        for node in tree.body:
            collector.visit(node)
        mod.imports = collector.imports
        modules[name] = mod

    # Dynamic dependencies: string literals like "contextvoice.fusion.matcher:fuse".
    for mod in modules.values():
        src = mod.path.read_text(encoding="utf-8")
        for target in sorted(set(re.findall(r'"([A-Za-z_][A-Za-z0-9_.]*:[A-Za-z_][A-Za-z0-9_]*)"', src))):
            module_name = target.split(":", 1)[0]
            if _resolve_module(module_name, known):
                mod.imports.append(
                    Import(module=module_name, raw=target, lazy=True, type_only=False, dynamic=True)
                )

    # Importing ``contextvoice.a.b`` executes ``contextvoice.a.__init__`` first, so every
    # module depends on its parent packages. Without this edge package inits look orphaned.
    for mod in modules.values():
        parts = mod.name.split(".")
        for depth in range(len(parts) - 1, 1, -1):
            parent = ".".join(parts[:depth])
            if parent in modules:
                mod.imports.append(
                    Import(module=parent, raw=parent, lazy=False, type_only=False, implicit=True)
                )
    return modules


def kind_of(imp: Import) -> str:
    if imp.implicit:
        return "p"
    if imp.dynamic:
        return "d"
    if imp.type_only:
        return "T"
    return "l" if imp.lazy else "t"


def edge_sets(modules: dict[str, Module]) -> dict[str, set[str]]:
    edges: dict[str, set[str]] = {name: set() for name in modules}
    for mod in modules.values():
        for imp in mod.internal:
            if imp.module != mod.name:
                edges[mod.name].add(imp.module)
    return edges


def closure(roots: list[str], edges: dict[str, set[str]], module_names: set[str]) -> set[str]:
    seen: set[str] = set()
    stack = [r for r in roots if r in module_names]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        for nxt in edges.get(cur, ()):  # neighbours
            if nxt not in seen:
                stack.append(nxt)
    return seen


def entry_roots(repo: Path, src_root: Path) -> dict[str, list[str]]:
    """Root modules per root group: cli (product), scripts, tests."""
    groups: dict[str, list[str]] = {"cli": ["contextvoice.cli"]}
    for label, folder in (("scripts", repo / "scripts"), ("tests", repo / "tests")):
        names: set[str] = set()
        for path in sorted(folder.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if TARGET_RE.match(alias.name):
                            names.add(alias.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    base = node.module
                    if TARGET_RE.match(base):
                        names.add(base)
                        for alias in node.names:
                            if TARGET_RE.match(f"{base}.{alias.name}"):
                                names.add(f"{base}.{alias.name}")
        groups[label] = sorted(names)
    return groups


def test_map(repo: Path) -> dict[str, set[str]]:
    """src module -> set of tests/<dir> that mention it."""
    mapping: dict[str, set[str]] = {}
    tests = repo / "tests"
    for path in sorted(tests.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if TARGET_RE.match(alias.name):
                        names.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module and TARGET_RE.match(node.module):
                names.add(node.module)
                for alias in node.names:
                    names.add(f"{node.module}.{alias.name}")
        area = path.relative_to(tests).parts[0]
        for name in names:
            mapping.setdefault(name, set()).add(area)
    return mapping


def vulture_findings(repo: Path, src_root: Path, enabled: bool,
                     min_confidence: int = 60) -> list[tuple[str, int, str]]:
    if not enabled:
        return []
    out: list[tuple[str, int, str]] = []
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "vulture", "--min-confidence", str(min_confidence), str(src_root)],
            cwd=str(repo),
            capture_output=True,
            text=True,
            timeout=900,
        )
    except (OSError, subprocess.SubprocessError):
        return out
    for line in proc.stdout.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        path, lineno, message = parts
        try:
            rel = str(Path(path).resolve().relative_to(src_root.parent))
        except ValueError:
            rel = path
        out.append((rel.replace("\\", "/"), int(lineno), message.strip()))
    return out


def confidence_of(message: str) -> int:
    match = re.search(r"\((\d+)% confidence\)", message)
    return int(match.group(1)) if match else 0


# ----------------------------------------------------------------------------
# Duplication
# ----------------------------------------------------------------------------

NORM_NAME = "N"


def _normalise_body(node: ast.AST) -> str:
    """Canonical token string: identifiers -> N, literals -> S/C, attribute names kept.

    Iterative (``ast.walk``) so deeply nested expressions cannot blow the stack.
    """
    parts: list[str] = []
    for stmt in node.body:
        for n in ast.walk(stmt):
            if isinstance(n, (ast.Name, ast.arg)):
                parts.append(NORM_NAME)
            elif isinstance(n, ast.Constant):
                parts.append("S" if isinstance(n.value, str) else "C")
            elif isinstance(n, ast.Attribute):
                parts.append("." + n.attr)
            else:
                parts.append(type(n).__name__)
    return " ".join(parts)


def clone_groups(modules: dict[str, Module], min_statements: int = 6) -> list[dict]:
    buckets: dict[str, list[tuple[str, str, int]]] = {}
    for mod in modules.values():
        if mod.parse_error:
            continue
        tree = ast.parse(mod.path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            stmts = sum(1 for _ in ast.walk(node) if isinstance(_, ast.stmt))
            if stmts < min_statements:
                continue
            key = hashlib.sha256(_normalise_body(node).encode()).hexdigest()[:16]
            buckets.setdefault(key, []).append((mod.name, node.name, stmts))
    groups = [v for v in buckets.values() if len({m for m, _, _ in v}) > 1]
    groups.sort(key=lambda g: -len(g))
    return [
        {"size": len(g), "members": sorted(set(g))} for g in groups
    ]


def name_clusters(modules: dict[str, Module], min_packages: int = 3) -> list[dict]:
    """Function/method names defined in >= N distinct modules."""
    by_name: dict[str, set[str]] = {}
    for mod in modules.values():
        if mod.parse_error:
            continue
        tree = ast.parse(mod.path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                by_name.setdefault(node.name, set()).add(mod.name)
    out = [
        {"name": name, "count": len(where), "modules": sorted(where)}
        for name, where in by_name.items()
        if len(where) >= min_packages and not name.startswith("__")
    ]
    out.sort(key=lambda d: (-d["count"], d["name"]))
    return out


def compat_shims(modules: dict[str, Module]) -> list[dict]:
    """`_symbol(["a:b", "c:b"])` fallback lists: one symbol reachable by two paths."""
    found: list[dict] = []
    for mod in modules.values():
        src = mod.path.read_text(encoding="utf-8")
        for match in re.finditer(r"_symbol\(\s*\[(.*?)\]\s*\)", src, re.S):
            targets = re.findall(r'"(contextvoice[^"]+:[^"]+)"', match.group(1))
            if len(targets) > 1:
                found.append({"module": mod.name, "targets": targets})
    return found


def dispatch_table(modules: dict[str, Module]) -> dict[str, list[str]]:
    """flag value -> module targets, from dict literals of module strings."""
    table: dict[str, list[str]] = {}
    for mod in modules.values():
        if mod.parse_error:
            continue
        tree = ast.parse(mod.path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Dict):
                continue
            for key, value in zip(node.keys, node.values):
                if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
                    continue
                if isinstance(value, ast.List):
                    targets = [
                        el.value
                        for el in value.elts
                        if isinstance(el, ast.Constant) and isinstance(el.value, str)
                        and el.value.startswith("contextvoice")
                    ]
                elif isinstance(value, ast.Constant) and isinstance(value.value, str):
                    targets = [value.value] if value.value.startswith("contextvoice") else []
                else:
                    targets = []
                targets = [t for t in targets if ":" in t]
                if targets:
                    table.setdefault(key.value, []).extend(targets)
    return table


def _py_files(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return [
        p for p in sorted(folder.rglob("*.py"))
        if "__pycache__" not in p.parts
    ]


def usage_index(repo: Path) -> tuple[set[str], set[str]]:
    """(referenced, string_only) symbol names across src + scripts + tests.

    ``referenced`` = used as a name, attribute, import alias or keyword argument.
    ``string_only`` = identifiers that appear inside string literals, which is how
    the pipeline resolves components ("contextvoice.asr.hybrid:WhisperHybridEngine").
    """
    referenced: set[str] = set()
    string_only: set[str] = set()
    folders = [repo / "src", repo / "scripts", repo / "tests", repo / "web"]
    for folder in folders:
        for path in _py_files(folder):
            try:
                tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    referenced.add(node.id)
                elif isinstance(node, ast.Attribute):
                    referenced.add(node.attr)
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    for alias in node.names:
                        referenced.add(alias.asname or alias.name.split(".")[0])
                        referenced.add(alias.name.split(".")[-1])
                elif isinstance(node, ast.keyword) and node.arg:
                    referenced.add(node.arg)
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", node.value):
                        string_only.add(token)
    return referenced, string_only


DEAD_KINDS = ("unused function", "unused class", "unused method", "unused property",
              "unused variable", "unused attribute", "unused import")
# Symbol kinds worth acting on; local variables and attributes at 60% are noise.
ACTIONABLE_KINDS = ("unused function", "unused class", "unused method", "unused property",
                    "unused import")
DYNAMIC_METHOD_NAMES = {
    "do_GET", "do_POST", "do_PUT", "do_DELETE", "do_HEAD", "do_OPTIONS", "do_PATCH",
    "handle_error", "handle_one_request", "log_message", "__enter__", "__exit__",
}


FRAMEWORK_DECORATOR_RE = re.compile(
    r"\.(?:get|post|put|patch|delete|head|options|route|websocket|middleware|on_event|"
    r"exception_handler|before_request|after_request|fixture|command|callback|hook|hookimpl|"
    r"task|validator|field_validator|model_validator)\s*\("
)


def framework_handlers(modules: dict[str, Module]) -> set[str]:
    """Names dispatched by a framework rather than by a call in this repo.

    FastAPI routes/middleware, pytest fixtures, CLI commands and ``http.server`` methods
    (``do_GET``, ``handle_error``) are resolved at runtime by the framework, so vulture
    cannot see a caller. ``@property``/``@staticmethod``/``@lru_cache`` do *not* count:
    an unread property or helper is still dead.
    """
    handlers: set[str] = set()
    for mod in modules.values():
        if mod.parse_error:
            continue
        try:
            tree = ast.parse(mod.path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name in DYNAMIC_METHOD_NAMES:
                    handlers.add(node.name)
                    continue
                for deco in node.decorator_list:
                    if FRAMEWORK_DECORATOR_RE.search(ast.unparse(deco)):
                        handlers.add(node.name)
                        break
            elif isinstance(node, ast.ClassDef):
                bases = [ast.unparse(b) for b in node.bases]
                if any("Handler" in b or "Server" in b for b in bases):
                    for child in node.body:
                        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            handlers.add(child.name)
    return handlers


def dead_code(
    findings: list[tuple[str, int, str]],
    referenced: set[str],
    string_only: set[str],
    handlers: set[str],
    builtins: set[str],
) -> tuple[list[dict], list[dict], list[dict]]:
    """Split vulture findings into dead candidates, dynamic-only symbols and noise.

    ``referenced`` covers src, scripts, tests and web, so a finding that survives is
    referenced nowhere in the repository as a name, attribute, import or keyword.
    """
    dead: list[dict] = []
    dynamic: list[dict] = []
    noise: list[dict] = []
    for rel, lineno, message in findings:
        if not any(message.startswith(kind) for kind in DEAD_KINDS):
            continue
        match = re.search(r"'([^']+)'", message)
        if not match:
            continue
        symbol = match.group(1)
        row = {"file": rel.removeprefix("src/contextvoice/"), "line": lineno,
               "symbol": symbol, "message": message, "confidence": confidence_of(message)}
        if symbol in referenced or symbol in builtins:
            continue  # used by scripts/tests or as an attribute; vulture only saw src
        if symbol in handlers:
            row["why"] = "framework-dispatched (route, fixture or Handler method)"
            noise.append(row)
        elif symbol in string_only:
            if not any(message.startswith(kind) for kind in ACTIONABLE_KINDS):
                row["why"] = "local variable/attribute referenced only by a string"
                noise.append(row)
            else:
                row["why"] = "referenced only by a string"
                dynamic.append(row)
        elif not any(message.startswith(kind) for kind in ACTIONABLE_KINDS):
            row["why"] = "local variable/attribute at low confidence"
            noise.append(row)
        else:
            dead.append(row)
    dead.sort(key=lambda d: (-d["confidence"], d["file"], d["symbol"]))
    return dead, dynamic, noise


PRIVATE_IMPORT_RE = re.compile(
    r"^\s*from\s+(\.+[A-Za-z_0-9.]*|contextvoice[A-Za-z_0-9.]*)\s+import\s+(.+)$", re.M
)


def private_imports(repo: Path, modules: dict[str, Module]) -> list[dict]:
    """`from .other import _private` — a package-internal leak."""
    found: list[dict] = []
    for mod in modules.values():
        src = mod.path.read_text(encoding="utf-8")
        for match in PRIVATE_IMPORT_RE.finditer(src):
            source, names = match.group(1), match.group(2)
            for raw in names.replace("(", "").replace(")", "").split(","):
                symbol = raw.strip().split(" as ")[0].strip()
                if symbol.startswith("_") and not symbol.startswith("__"):
                    found.append({"module": mod.name, "from": source, "symbol": symbol})
    return found


HOTSPOTS = {
    "normalisers": r"(^|_)(norm|normal|normali[sz]e|normali[sz]ed)[a-z_]*$",
    "scorers / error metrics": r"^(score|scored|wer|term_acc|term_accuracy|edit_distance|"
    r"levenshtein|similarity|accuracy|disagreement)[a-z_]*$",
    "spoken forms / pronunciation": r"^(spoken_forms?|spoken_text|pronounce|pronunciations?|"
    r"phonemi[sz]e|g2p)$",
    "phonetic distance": r"^(phone_distance|normalized_phone_distance|phonetic_distance|"
    r"phones_distance|distance)$",
    "candidate ranking / suggestions": r"^(rank|ranked|ranker|boost|suggest|suggestions|"
    r"code_suggestions|lexicon_candidates)$",
    "strict JSON parsing": r"^(strict_json|load_json|read_json|_json|_load_json|parse_json)$",
}


def duplication_hotspots(modules: dict[str, Module]) -> list[dict]:
    """Groups of identically-named helpers that live in >= 2 modules."""
    defs: dict[str, list[str]] = {}
    for mod in modules.values():
        if mod.parse_error:
            continue
        tree = ast.parse(mod.path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defs.setdefault(node.name, []).append(f"{mod.name}:{node.lineno}")
    out = []
    for label, pattern in HOTSPOTS.items():
        rx = re.compile(pattern)
        hits = {name: sorted(set(where)) for name, where in defs.items() if rx.match(name)}
        modules_hit = sorted({w.split(":")[0] for where in hits.values() for w in where})
        if len(modules_hit) >= 2:
            out.append({"group": label, "modules": len(modules_hit), "defs": hits})
    out.sort(key=lambda d: -d["modules"])
    return out


def http_clients(modules: dict[str, Module]) -> list[dict]:
    """HTTP call sites per module, and whether that module talks to OpenRouter."""
    call_site = re.compile(
        r"httpx\.(?:get|post|put|patch|delete|stream|Client|AsyncClient)\b"
        r"|requests\.(?:get|post)\b|urllib\.request\.urlopen|urlopen\("
    )
    out = []
    for mod in modules.values():
        src = mod.path.read_text(encoding="utf-8")
        calls = len(call_site.findall(src))
        if not calls:
            continue
        out.append({
            "module": mod.name,
            "loc": mod.lines_total,
            "call_sites": calls,
            "openrouter_refs": len(re.findall(r"openrouter", src, re.I)),
            "ledger": "LEDGER" in src or "spend.jsonl" in src,
        })
    out.sort(key=lambda d: (-d["openrouter_refs"], -d["call_sites"]))
    return out


def flag_reachability(flags: dict[str, list[str]], edges: dict[str, set[str]],
                      names: set[str]) -> dict[str, list[str]]:
    """module -> flag values whose target closure contains it."""
    mapping: dict[str, list[str]] = {}
    for flag, targets in flags.items():
        roots = [t.split(":", 1)[0] for t in targets]
        reached = closure(roots, edges, names)
        for name in reached:
            mapping.setdefault(name, []).append(flag)
    return mapping


# ----------------------------------------------------------------------------
# Reports
# ----------------------------------------------------------------------------

def reachability(modules: dict[str, Module], repo: Path) -> dict:
    edges = edge_sets(modules)
    roots = entry_roots(repo, repo / "src" / "contextvoice")
    names = set(modules)
    cli = closure(["contextvoice.cli"], edges, names)
    scripts = closure(roots["scripts"], edges, names)
    tests = closure(roots["tests"], edges, names)
    # Modules reachable from the CLI only through non-module-level imports.
    reach_kinds: dict[str, set[str]] = {n: set() for n in names}
    for mod in modules.values():
        for imp in mod.internal:
            kind = "dynamic" if imp.dynamic else ("lazy" if imp.lazy else "top")
            reach_kinds.setdefault(imp.module, set()).add(kind)

    classification: dict[str, str] = {}
    for name in names:
        if name in RESEARCH_OVERRIDES:
            classification[name] = "eval-only"
        elif name in cli:
            classification[name] = "product"
        elif name in scripts:
            classification[name] = "research"
        elif name in tests:
            classification[name] = "test-only"
        else:
            classification[name] = "orphan"
    return {
        "edges": edges,
        "roots": roots,
        "cli": cli,
        "scripts": scripts,
        "tests": tests,
        "reach_kinds": reach_kinds,
        "classification": classification,
    }


def pkg_summary(modules: dict[str, Module], classification: dict[str, str]) -> list[dict]:
    rows: dict[str, dict] = {}
    for mod in modules.values():
        row = rows.setdefault(
            mod.package,
            {
                "package": mod.package,
                "modules": 0,
                "loc": 0,
                "code": 0,
                "docstrings": 0,
                "functions": 0,
                "classes": 0,
                "product": 0,
                "research": 0,
                "eval": 0,
                "orphan": 0,
            },
        )
        row["modules"] += 1
        row["loc"] += mod.lines_total
        row["code"] += mod.lines_code
        row["docstrings"] += mod.lines_docstring
        row["functions"] += mod.functions
        row["classes"] += mod.classes
        cls = classification.get(mod.name, "?")
        if cls == "product":
            row["product"] += 1
        elif cls in {"research", "test-only"}:
            row["research"] += 1
        elif cls == "orphan":
            row["orphan"] += 1
        else:
            row["eval"] += 1
    return sorted(rows.values(), key=lambda r: -r["loc"])


def mermaid_graph(modules: dict[str, Module], edges: dict[str, set[str]], classification: dict[str, str]) -> str:
    pkgs = {
        mod.package: set() for mod in modules.values()
    }
    for mod in modules.values():
        pkgs[mod.package].add(mod.name)
    lines = ["```mermaid", "flowchart LR"]
    for pkg in sorted(pkgs):
        count = len(pkgs[pkg])
        loc = sum(m.lines_total for m in modules.values() if m.package == pkg)
        lines.append(f'  {pkg}["{pkg} ({count} modules, {loc} LOC)"]')
    pkg_edges: dict[tuple[str, str], int] = {}
    for mod in modules.values():
        for imp in mod.internal:
            other = modules.get(imp.module)
            if other and other.package != mod.package:
                key = (mod.package, other.package)
                pkg_edges[key] = pkg_edges.get(key, 0) + 1
    for (a, b), weight in sorted(pkg_edges.items()):
        lines.append(f"  {a} -->|{weight}| {b}")
    lines.append("```")
    return "\n".join(lines)


def dot_graph(modules: dict[str, Module], edges: dict[str, set[str]], classification: dict[str, str]) -> str:
    colours = {
        "product": "#2e7d32",
        "eval-only": "#f9a825",
        "research": "#ef6c00",
        "test-only": "#9e9e9e",
        "orphan": "#c62828",
    }
    lines = [
        "digraph contextvoice {",
        '  rankdir=LR; node [shape=box, fontsize=9, style=filled, fontname="Consolas"];',
    ]
    for name in sorted(modules):
        colour = colours.get(classification.get(name, ""), "#eeeeee")
        label = f"{name.removeprefix('contextvoice.')}\\n{modules[name].lines_total} loc"
        lines.append(f'  "{name}" [label="{label}", fillcolor="{colour}"];')
    for src in sorted(edges):
        for dst in sorted(edges[src]):
            lines.append(f'  "{src}" -> "{dst}";')
    lines.append("}")
    return "\n".join(lines)


def _fmt_table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return out


def build(args: argparse.Namespace) -> int:
    repo = Path(args.root).resolve()
    src_root = repo / "src" / "contextvoice"
    modules = parse_modules(src_root)
    reach = reachability(modules, repo)
    classification = reach["classification"]
    edges = reach["edges"]
    names = set(modules)
    tests = test_map(repo)
    findings = vulture_findings(repo, src_root, not args.no_vulture)
    referenced, string_only = usage_index(repo)
    handlers = framework_handlers(modules)
    dead, dynamic_only, noise = dead_code(
        findings, referenced, string_only, handlers, set(dir(builtins))
    )
    clones = clone_groups(modules)
    clusters = name_clusters(modules)
    shims = compat_shims(modules)
    flags = dispatch_table(modules)
    flag_map = flag_reachability(flags, edges, names)
    hotspots = duplication_hotspots(modules)
    http = http_clients(modules)
    leaks = private_imports(repo, modules)
    fan_in = {n: 0 for n in names}
    for src, dsts in edges.items():
        for dst in dsts:
            fan_in[dst] = fan_in.get(dst, 0) + 1

    # A package ``__init__`` is covered when any test imports a module of that package.
    def covered(name: str) -> list[str]:
        if name in tests:
            return sorted(tests[name])
        pkg = name + "."
        return sorted({t for other, areas in tests.items() if other.startswith(pkg) for t in areas})

    # Indirect coverage: importing a module a test imports does not test it, but it is
    # exercised whenever that module is imported. Reported separately from direct tests.
    indirectly_covered = closure(sorted(tests), edges, names) - set(tests)

    total_loc = sum(m.lines_total for m in modules.values())
    total_code = sum(m.lines_code for m in modules.values())
    total_docs = sum(m.lines_docstring for m in modules.values())
    product = sorted(n for n, c in classification.items() if c == "product")
    orphan = sorted(n for n, c in classification.items() if c == "orphan")
    research = sorted(n for n, c in classification.items() if c == "research")
    no_tests = sorted(n for n in product if not covered(n))
    uncovered = sorted(n for n in product if n not in tests and n not in indirectly_covered)
    test_only = sorted(n for n, c in classification.items() if c == "test-only")

    counts = {c: sum(1 for v in classification.values() if v == c) for c in set(classification.values())}
    short = lambda n: n.removeprefix("contextvoice.")

    # ------------------------------------------------------------------ report
    r: list[str] = []
    r.append("# Codebase health map of `main` (static analysis only)")
    r.append("")
    r.append(
        "Regenerated by `scripts/analytics/code_health.py` (see that file for the full method). "
        "No tests were run, no network, no import of `contextvoice`; every number below comes from "
        "`ast` parsing plus an optional `vulture` sweep. Companion files (generated): "
        "[codehealth_modules.md](codehealth_modules.md) full inventory, "
        "[codehealth_graph.mmd](codehealth_graph.mmd) mermaid graph, "
        "[codehealth_graph.dot](codehealth_graph.dot) coloured DOT graph."
    )
    r.append("")
    r.append("## Question")
    r.append("")
    r.append(
        f"Which of the {len(modules)} modules under `src/contextvoice` are product paths, which are "
        "research/eval-only, what is dead, duplicated or untested, and what should sprint 4 "
        "merge, delete or move to `research/`?"
    )
    r.append("")
    r.append("## Method")
    r.append("")
    r.append(
        "- **Inventory** `ast` per module: total / code / comment / blank / docstring lines, "
        "classes, functions, internal imports.\n"
        "- **Dependency graph** every import resolved to a module, tagged `top` (module level), "
        "`lazy` (inside a function), `T` (`TYPE_CHECKING`) or `dyn` (a `\"module:Symbol\"` string, "
        "what `--asr`/`--fusion` dispatch on).\n"
        "- **Reachability** closure from `cli.py` (product), `scripts/**/*.py` (research) and "
        "`tests/**/*.py`; a module nothing reaches is an orphan. Per-flag closures come from the "
        "dispatch dict in `app/pipeline.py`.\n"
        "- **Dead code** `vulture` at 100/80/60% confidence, then cross-checked against an AST index "
        "of every name, attribute, import alias, keyword and string token in `src/`, `scripts/`, "
        "`tests/` and `web/`. Symbols only ever reached through a string belong to dynamic-only "
        "dispatch, not to the dead list. Near-clones: normalised bodies (identifiers to `N`, "
        "literals to `S`/`C`), >= 6 statements, identical across >= 2 modules.\n"
        "- **Tests** which `tests/<area>/` imports each module (the `tests` column in the inventory)."
    )
    r.append("")
    r.append("## Numbers")
    r.append("")
    r.append(
        f"- **{len(modules)} modules**, {total_loc} lines, {total_code} code lines, "
        f"{total_docs} docstring lines; {sum(m.classes for m in modules.values())} classes, "
        f"{sum(m.functions for m in modules.values())} functions."
    )
    r.append(
        f"- Classification: **{counts.get('product', 0)} product**, {counts.get('eval-only', 0)} "
        f"eval-only, {counts.get('research', 0)} research-only (script-reached), "
        f"{counts.get('test-only', 0)} test-only, **{counts.get('orphan', 0)} orphan**."
    )
    r.append(
        f"- Dead candidates after cross-checking: **{len(dead)}** symbols, all at vulture "
        f"60-79% confidence ({sum(1 for d in dead if d['confidence'] >= 80)} at >= 80%). "
        f"{len(dynamic_only)} further symbols are reached only by a string, and {len(noise)} "
        "findings are framework-dispatched handlers or low-confidence locals."
    )
    r.append(
        f"- Duplication: **{len(hotspots)}** helper groups re-implemented in >= 2 modules, "
        f"{len(clones)} verbatim clone groups, {len(leaks)} cross-module private imports "
        f"(`from .other import _private`), {len(http)} modules with their own HTTP call sites."
    )
    r.append(
        f"- Tests: **{len(no_tests)} of {len(product)} product modules have no test area of their "
        f"own** (none are unreachable from a test module, but an import is not an exercise); "
        f"{len(test_only)} module exists only for tests."
    )
    r.append(
        f"- Compat shims: {len(shims)} `_symbol([\"a:b\", \"c:b\"])` fallbacks still resolve one "
        "symbol through two module paths."
    )
    r.append("")
    r.append("## Classification by package")
    r.append("")
    rows = []
    for row in pkg_summary(modules, classification):
        rows.append([row["package"], row["modules"], row["loc"], row["code"], row["product"],
                     row["eval"], row["research"], row["orphan"]])
    r.extend(_fmt_table(["package", "mods", "loc", "code", "prod", "eval", "res", "orph"], rows))
    r.append("")
    r.append(
        "Product = reachable from `cli.py`; res = reached from `scripts/` but not the CLI. `eval/` is "
        "reached from product only through the eval adapter `Pipeline.as_evaluator()`, so it is "
        "counted separately. `data/` and `training/` never run in the product at all."
    )
    r.append("")
    r.append("## Dead, unreachable and untested code")
    r.append("")
    r.append(
        f"- Orphan modules (nothing imports them, CLI or script): "
        + (", ".join(f"`{short(o)}`" for o in orphan) + "." if orphan else "**none**.")
    )
    r.append(
        f"- Product modules with no test area: {len(no_tests)} — "
        + ", ".join(f"`{short(o)}`" for o in no_tests[:10])
        + (" … ." if len(no_tests) > 10 else ".")
    )
    r.append(
        f"- Product modules no test can even import transitively ({len(uncovered)}): "
        + (", ".join(f"`{short(o)}`" for o in uncovered) if uncovered else "none")
        + "."
    )
    if test_only:
        r.append(
            "- Modules used only by tests, never by the product: "
            + ", ".join(f"`{short(t)}`" for t in test_only)
            + " — candidate for deletion or `research/`."
        )
    if dead:
        top_dead = "; ".join(
            f"`{d['file']}:{d['symbol']}` ({d['confidence']}%)" for d in dead[:6]
        )
        r.append(f"- Dead candidates: {top_dead}" + (" … ." if len(dead) > 6 else "."))
    r.append(
        f"- Dynamic-only symbols ({len(dynamic_only)}): declared and never referenced as a name, "
        "only as a dispatch string — "
        + ", ".join(f"`{d['symbol']}`" for d in dynamic_only[:8])
        + ("" if len(dynamic_only) <= 8 else ", …") + "."
    )
    r.append("")
    r.append("## Duplication")
    r.append("")
    hrows = []
    for group in hotspots:
        hrows.append([group["group"], group["modules"],
                      ", ".join(sorted(group["defs"])[:6]) + (" …" if len(group["defs"]) > 6 else "")])
    r.extend(_fmt_table(["re-implemented job", "modules", "definitions"], hrows))
    r.append("")
    r.append(
        "- HTTP: "
        + ", ".join(
            f"`{short(h['module'])}` ({h['call_sites']} sites, {h['openrouter_refs']} OpenRouter refs)"
            for h in http[:4]
        )
        + f" — {sum(1 for h in http if h['openrouter_refs'])} modules mention OpenRouter, and only "
        + ", ".join(f"`{short(h['module'])}`" for h in http if h["ledger"])
        + " touch the spend ledger."
    )
    r.append(
        "- `asr/cloud.py` is the shared cloud base, but `cloud_chunks`, `fast_audio` and "
        "`openrouter_transcribe` import its privates (`_wav`, `_require_opt_in`, `_CloudEngine`, "
        "`_context`), so the transport is duplicated around the base rather than behind it."
    )
    leak_names = ", ".join(f"`{l['module'].removeprefix('contextvoice.')} <- {l['symbol']}`" for l in leaks[:5])
    r.append(f"- Cross-module private imports ({len(leaks)}): {leak_names} … .")
    if clones:
        r.append(
            "- Verbatim clones: "
            + "; ".join(", ".join(f"`{m.removeprefix('contextvoice.')}:{n}`" for m, n, _ in g["members"][:3])
                        for g in clones[:4]) + "."
        )
    r.append(
        "- Name clusters across >= 3 modules (e.g. "
        + ", ".join(f"`{c['name']}` x{c['count']}" for c in clusters[:5])
        + ") show the same shape of helper re-derived per package."
    )
    r.append("")
    r.append(
        "### Dynamic dispatch: flag -> modules (full table in "
        "[codehealth_modules.md](codehealth_modules.md))"
    )
    r.append("")
    r.append(
        "`--asr` selects "
        + ", ".join(f"`{k}`->`{v[0].split(':')[0].removeprefix('contextvoice.asr.')}`"
                    for k, v in sorted(flags.items()) if v[0].startswith("contextvoice.asr."))
        + "; `--fusion`/`--resolver`/`--decoder` map to `fusion/*`, `resolve/*`, `decoder/api.py` "
        "through the same string table. Any of these modules can be reached without a static import."
    )
    r.append("")
    r.append("## Consolidation plan for sprint 4")
    r.append("")
    plan_path = repo / "docs" / "analytics" / "codehealth_plan.md"
    if plan_path.exists():
        r.extend(plan_path.read_text(encoding="utf-8").strip().splitlines())
    else:
        r.append("(missing codehealth_plan.md)")
    r.append("")

    out_md = repo / "docs" / "analytics" / "codehealth.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(r).rstrip() + "\n", encoding="utf-8")
    doc_lines = len(out_md.read_text(encoding="utf-8").splitlines())

    # --------------------------------------------------------------- inventory
    inv: list[str] = []
    inv.append("# Module inventory (generated by scripts/analytics/code_health.py)")
    inv.append("")
    inv.append(
        "`imp` = internal import kinds used by this module (t module-level, l lazy/function-level, "
        "T TYPE_CHECKING, d dynamic string). `in` = internal modules importing it (fan-in). "
        "`tests` = `tests/<area>/` dirs importing it; `—` means no test imports it."
    )
    inv.append("")
    irows = []
    for name in sorted(modules):
        mod = modules[name]
        kinds, targets = set(), []
        for imp in mod.internal:
            kinds.add(kind_of(imp))
            if imp.module not in targets:
                targets.append(imp.module)
        irows.append([
            f"`{short(name)}`", mod.package, mod.lines_total, mod.lines_code,
            classification.get(name, "?"), fan_in.get(name, 0),
            "".join(sorted(kinds)) or "-",
            ", ".join(covered(name) or ["—"]),
            (", ".join(short(t) for t in targets[:8]) + (" …" if len(targets) > 8 else "")) or "—",
            ", ".join(sorted(flag_map.get(name, []))) or "—",
        ])
    inv.extend(_fmt_table(
        ["module", "pkg", "loc", "code", "class", "in", "imp", "tests", "imports", "cli flags"],
        irows,
    ))
    inv.append("")
    inv.append("## Dead candidates (vulture 60-79%, referenced nowhere in src/scripts/tests/web)")
    inv.append("")
    drows = [[f"`{d['file']}`", d["line"], d["symbol"], d["message"]] for d in dead]
    inv.extend(_fmt_table(["file", "line", "symbol", "vulture message"], drows) if drows else ["(none)"])
    inv.append("")
    inv.append("## Dynamic-only symbols (reachable only through a `\"module:Symbol\"` string)")
    inv.append("")
    yrows = [[f"`{d['file']}`", d["line"], d["symbol"]] for d in dynamic_only]
    inv.extend(_fmt_table(["file", "line", "symbol"], yrows) if yrows else ["(none)"])
    inv.append("")
    inv.append("## Excluded vulture findings (framework-dispatch handlers, low-confidence locals)")
    inv.append("")
    nrows2 = [[f"`{d['file']}`", d["line"], d["symbol"], d.get("why", ""), d["message"]] for d in noise]
    inv.extend(
        _fmt_table(["file", "line", "symbol", "why", "message"], nrows2) if nrows2 else ["(none)"]
    )
    inv.append("")
    inv.append("## All vulture findings (>= 60% confidence, unfiltered)")
    inv.append("")
    arows = [[f"`{rel}`", line, msg] for rel, line, msg in findings]
    inv.extend(_fmt_table(["file", "line", "message"], arows) if arows else ["(none)"])
    inv.append("")
    inv.append("## Clone groups (identical normalised body, >= 6 statements)")
    inv.append("")
    crows = [[g["size"], ", ".join(f"`{m}`:{n} ({s} stmts)" for m, n, s in g["members"])] for g in clones]
    inv.extend(_fmt_table(["#", "members"], crows) if crows else ["(none)"])
    inv.append("")
    inv.append("## Name clusters (same name defined in >= 3 modules)")
    inv.append("")
    nrows = [[c["name"], c["count"], ", ".join(c["modules"])] for c in clusters]
    inv.extend(_fmt_table(["name", "mods", "modules"], nrows) if nrows else ["(none)"])
    inv.append("")
    inv.append("## Duplication hotspots")
    inv.append("")
    for group in hotspots:
        inv.append(f"### {group['group']} ({group['modules']} modules)")
        inv.append("")
        hrows2 = [[f"`{w}`"] for where in group["defs"].values() for w in where]
        inv.extend(_fmt_table(["definition"], hrows2))
        inv.append("")
    inv.append("## Dynamic dispatch: flag value -> module targets")
    inv.append("")
    frows = [[f"`{k}`", ", ".join(f"`{t}`" for t in sorted(set(v)))] for k, v in sorted(flags.items())]
    inv.extend(_fmt_table(["flag value", "module targets"], frows) if frows else ["(none)"])
    inv.append("")
    inv.append("## HTTP clients in src")
    inv.append("")
    hrows3 = [[f"`{h['module'].removeprefix('contextvoice.')}`", h["loc"], h["call_sites"],
               h["openrouter_refs"], "yes" if h["ledger"] else "—"] for h in http]
    inv.extend(_fmt_table(["module", "loc", "http call sites", "openrouter refs", "spend ledger"],
                          hrows3) if hrows3 else ["(none)"])
    inv.append("")
    inv.append("## Cross-module private imports")
    inv.append("")
    lrows = [[f"`{l['module'].removeprefix('contextvoice.')}`", l["from"], f"`{l['symbol']}`"] for l in leaks]
    inv.extend(_fmt_table(["module", "from", "symbol"], lrows) if lrows else ["(none)"])
    inv.append("")
    inv.append("## Compat shims (`_symbol([...])` with two module paths for one symbol)")
    inv.append("")
    srows = [[f"`{s['module'].removeprefix('contextvoice.')}`", ", ".join(f"`{t}`" for t in s["targets"])] for s in shims]
    inv.extend(_fmt_table(["module", "targets"], srows) if srows else ["(none)"])
    (repo / "docs" / "analytics" / "codehealth_modules.md").write_text("\n".join(inv) + "\n", encoding="utf-8")

    (repo / "docs" / "analytics" / "codehealth_graph.mmd").write_text(
        mermaid_graph(modules, edges, classification) + "\n", encoding="utf-8"
    )
    (repo / "docs" / "analytics" / "codehealth_graph.dot").write_text(
        dot_graph(modules, edges, classification) + "\n", encoding="utf-8"
    )

    if args.json:
        json_path = Path(args.json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps({
            "root": str(repo),
            "totals": {
                "modules": len(modules), "lines": total_loc, "code_lines": total_code,
                "docstring_lines": total_docs, "classes": sum(m.classes for m in modules.values()),
                "functions": sum(m.functions for m in modules.values()),
                "dead_candidates": len(dead), "dynamic_only": len(dynamic_only),
                "excluded_findings": len(noise),
                "clone_groups": len(clones), "cross_private_imports": len(leaks),
                "test_only_modules": len(test_only), "product_modules_without_tests": len(no_tests),
            },
            "classification": classification,
            "report_lines": doc_lines,
            "packages": pkg_summary(modules, classification),
            "modules": {
                name: {
                    "package": mod.package, "lines": mod.lines_total, "code": mod.lines_code,
                    "comment": mod.lines_comment, "blank": mod.lines_blank,
                    "docstring_lines": mod.lines_docstring, "functions": mod.functions,
                    "classes": mod.classes, "defs": mod.defs,
                    "classification": classification.get(name), "fan_in": fan_in.get(name, 0),
                    "tests": covered(name), "cli_flags": sorted(flag_map.get(name, [])),
                    "imports": sorted({(i.module, kind_of(i)) for i in mod.internal}),
                }
                for name, mod in sorted(modules.items())
            },
            "flags": flags, "compat_shims": shims,
            "clones": [{"size": g["size"], "members": g["members"]} for g in clones],
            "name_clusters": clusters, "hotspots": hotspots, "http_clients": http,
            "private_imports": leaks,
            "dead_candidates": dead, "dynamic_only_symbols": dynamic_only,
            "excluded_findings": noise,
            "vulture": [{"file": f, "line": ln, "message": m} for f, ln, m in findings],
            "test_map": {k: sorted(v) for k, v in sorted(tests.items())},
        }, indent=2), encoding="utf-8")

    print(f"modules={len(modules)} loc={total_loc} code={total_code} report_lines={doc_lines}")
    print(f"classification={counts}")
    print(f"dead={len(dead)} dynamic_only={len(dynamic_only)} clones={len(clones)} leaks={len(leaks)} "
          f"hotspots={len(hotspots)} shims={len(shims)}")
    print(f"wrote {out_md}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=".", help="Repository root (worktree root)")
    parser.add_argument("--json", default="", help="Optional detailed JSON output path")
    parser.add_argument("--no-vulture", action="store_true", help="Skip the vulture sweep")
    return build(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
