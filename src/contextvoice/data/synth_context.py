"""Small deterministic repository collector until the context worker is integrated."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

CODE_SUFFIXES = {".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs"}
SKIP = {"node_modules", ".git", "dist", "build", "vendor", "__pycache__"}
DECLARATION = re.compile(
    r"\b(?:def|class|function|interface|type|enum|const|let|fn|struct)\s+([A-Za-z_]\w{2,60})"
)


def spoken_form(text: str) -> str:
    """Spell acronyms/extensions; split camelCase and snake_case without losing digits."""
    parts = text.rsplit(".", 1)
    extension = ""
    if len(parts) == 2 and len(parts[1]) <= 5:
        text, extension = parts
    text = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", text)
    text = re.sub(r"([a-z\d])([A-Z])", r"\1 \2", text)
    words = re.split(r"[_\-/\s]+", text)
    result = " ".join(" ".join(w.lower()) if w.isupper() else w.lower() for w in words if w)
    if extension:
        result += " dot " + " ".join(extension.lower())
    return result.strip()


def collect_standin(repo: Path, *, max_terms: int = 100):
    from contextvoice.types import ContextBundle, Term

    counts: Counter[str] = Counter()
    sources: dict[str, str] = {}
    kinds: dict[str, str] = {}
    snippets = []
    for path in sorted(repo.rglob("*")):
        relative = path.relative_to(repo)
        if any(part in SKIP for part in relative.parts) or path.suffix not in CODE_SUFFIXES:
            continue
        if not path.is_file() or path.stat().st_size > 150_000:
            continue
        # Avoid tests/examples dominating core identifiers.
        if any(part.lower() in {"tests", "test", "examples", "fixtures"} for part in relative.parts):
            continue
        content = path.read_text(encoding="utf-8", errors="replace")
        identifiers = DECLARATION.findall(content)
        for word in [path.name, *identifiers]:
            if word.startswith("_") or len(word) > 64:
                continue
            if word != path.name and not ("_" in word or any(c.isupper() for c in word)):
                continue
            counts[word] += 1
            sources.setdefault(word, f"repo:{relative.as_posix()}")
            kinds[word] = "file" if word == path.name else "identifier"
        if identifiers and len(snippets) < 6:
            snippets.append(f"{relative.as_posix()}: {', '.join(identifiers[:8])}")
    terms = [
        Term(text=word, spoken_forms=[spoken_form(word)], weight=min(2.0, 0.6 + count / 10),
             kind=kinds[word], source=sources[word])
        for word, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:max_terms]
    ]
    if not terms:
        raise ValueError(f"No terms extracted from {repo}")
    return ContextBundle(terms=terms, snippets=snippets,
                         summary=f"Coding in {repo.name}; repository identifiers and source files.")


def collect_context(repo: Path, *, max_terms: int = 100, backend: str = "standin"):
    """Explicit backend keeps resumed datasets stable as parallel code arrives."""
    if backend == "standin":
        return collect_standin(repo, max_terms=max_terms)
    if backend == "context":
        from contextvoice.context import collect
        bundle = collect(repo=repo)
        bundle.terms = bundle.top_terms(max_terms)
        return bundle
    raise ValueError(f"Unknown context backend: {backend}")


def context_dict(bundle) -> dict:
    return {"summary": bundle.summary, "snippets": bundle.snippets,
            "terms": [{"text": t.text, "spoken_forms": t.spoken_forms, "weight": t.weight,
                       "kind": t.kind, "source": t.source} for t in bundle.terms]}


def term_pattern(term: str):
    return re.compile(r"(?<![\w])" + re.escape(term) + r"(?![\w])")


def normalize_request(row: dict, context: dict) -> dict:
    """Reject invented targets, then produce the spoken ground truth deterministically."""
    text = row.get("text", "")
    targets = row.get("target_terms", [])
    known = {term["text"]: term for term in context["terms"]}
    if not isinstance(text, str) or not 5 <= len(text.split()) <= 45:
        raise ValueError("Request must have 5 to 45 words")
    if not isinstance(targets, list) or not 1 <= len(targets) <= 45:
        raise ValueError("Request needs a nonempty, bounded target list")
    if any(not isinstance(t, str) or t not in known or not term_pattern(t).search(text)
           for t in targets):
        raise ValueError("Every target must occur exactly in text and context")
    # Include all context terms actually said, preventing omitted targets from affecting metrics.
    detected = sorted((t for t in known if term_pattern(t).search(text)), key=lambda t: (-len(t), t))
    replacements = {t: (known[t]["spoken_forms"] or [spoken_form(t)])[0] for t in detected}
    pattern = re.compile(r"(?<![\w])(?:" + "|".join(map(re.escape, detected)) + r")(?![\w])")
    spoken = pattern.sub(lambda match: replacements[match.group()], text)
    spoken = spoken.replace("`", "").replace("_", " ")
    return {"text": text.strip(), "spoken": spoken.strip(), "target_terms": detected}
