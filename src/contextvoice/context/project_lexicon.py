"""Offline, bounded project lexicon. Caller attests bundles are strictly prior.

No installed-app access, labels, memory learning, provider APIs or model calls.
Repository contents describe the supplied checkout: historical evaluation must
use a checkout pinned before the clip, or omit ``repo`` entirely.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from contextvoice.types import ContextBundle, Term

from .collector import CollectOptions, _clean, _Collector, _repo, _safe_path, spoken_forms
from .pronunciation import enrich_context
from .t3_terms import collect_t3_messages

_PACKAGE = re.compile(r"(?:@[A-Za-z0-9_.-]+/)?[A-Za-z][A-Za-z0-9_.-]{0,99}\Z")
_REQ = re.compile(r"^\s*([A-Za-z][A-Za-z0-9_.-]*)(?:\[.*?\])?(?=\s|[<>=!~;]|$)")


@dataclass(frozen=True)
class ProjectLexiconOptions:
    collect: CollectOptions = field(
        default_factory=lambda: CollectOptions(include_dependencies=True)
    )
    max_git_commits: int = 40
    max_git_bytes: int = 64000
    git_timeout_s: float = 3.0
    max_forms: int = 12

    def __post_init__(self) -> None:
        for name in ("max_git_commits", "max_git_bytes", "max_forms"):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value <= 100000:
                raise ValueError(f"{name} must be a bounded nonnegative integer")
        if not math.isfinite(self.git_timeout_s) or not 0 < self.git_timeout_s <= 30:
            raise ValueError("git_timeout_s must be in (0, 30]")


def _add_dependencies(collector: _Collector, name: str, text: str, source: str) -> None:
    """Parse names only; never package URLs, values, scripts or registry settings."""
    names: list[str] = []
    text = _clean(text)
    try:
        if name == "package.json":
            data = json.loads(text)
            if not isinstance(data, dict):
                return
            for key in (
                "dependencies",
                "devDependencies",
                "peerDependencies",
                "optionalDependencies",
            ):
                group = data.get(key, {})
                if isinstance(group, dict):
                    names.extend(group)
            if isinstance(data.get("name"), str):
                names.append(data["name"])
        elif name in {"pyproject.toml", "Cargo.toml"}:
            data = tomllib.loads(text)
            if name == "pyproject.toml":
                project = data.get("project", {})
                reqs = list(project.get("dependencies", []))
                for group in project.get("optional-dependencies", {}).values():
                    if isinstance(group, list):
                        reqs.extend(group)
                for group in data.get("dependency-groups", {}).values():
                    if isinstance(group, list):
                        reqs.extend(group)
                poetry = data.get("tool", {}).get("poetry", {})
                names.extend(poetry.get("dependencies", {}))
                for group in poetry.get("group", {}).values():
                    if isinstance(group, dict):
                        names.extend(group.get("dependencies", {}))
                names.extend(
                    match.group(1)
                    for req in reqs
                    if isinstance(req, str) and (match := _REQ.match(req))
                )
            else:
                for key in ("dependencies", "dev-dependencies", "build-dependencies"):
                    names.extend(data.get(key, {}))
                for target in data.get("target", {}).values():
                    if isinstance(target, dict):
                        for key in ("dependencies", "dev-dependencies", "build-dependencies"):
                            names.extend(target.get(key, {}))
        elif name.startswith("requirements") and name.endswith(".txt"):
            names.extend(
                match.group(1) for line in text.splitlines() if (match := _REQ.match(line))
            )
    except (ValueError, TypeError, AttributeError):
        return  # Invalid/truncated manifest contributes no structured dependency evidence.
    for package in sorted({n for n in names if isinstance(n, str) and _PACKAGE.fullmatch(n)}):
        collector.add(package, "dependency:" + source, "jargon", 1, 1.8, 5.0, declared=True)


def _timestamp(value: Any) -> float | None:
    if isinstance(value, datetime):
        return value.timestamp() if value.tzinfo is not None else None
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
            return parsed.timestamp() if parsed.tzinfo is not None else None
        except ValueError:
            return None
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value) / 1000 if value > 100000000000 else float(value)
    return None


def _prior_messages(messages: Sequence[Any], before: Any, limit: int) -> list[dict]:
    cutoff = _timestamp(before)
    if cutoff is None:
        raise ValueError(
            "timestamped prior_messages require an explicit timezone-aware before cutoff"
        )
    eligible = []
    for message in messages:
        get = (
            message.get
            if isinstance(message, Mapping)
            else lambda key, default=None, item=message: getattr(item, key, default)
        )
        stamp = _timestamp(get("created_at", get("timestamp", get("createdAt"))))
        if stamp is None or stamp >= cutoff:
            continue
        text = get("text", get("content", ""))
        if isinstance(text, str):
            eligible.append(
                (
                    stamp,
                    {
                        "role": get("role", ""),
                        "text": text,
                        "message_id": get("message_id", get("id", "")),
                    },
                )
            )
    eligible.sort(key=lambda item: item[0])
    return [message for _, message in eligible[-limit:]] if limit else []


def _git_context(repo: Path, before: Any, options: ProjectLexiconOptions) -> ContextBundle:
    if not options.max_git_commits or not options.max_git_bytes or not _safe_path(repo):
        return ContextBundle()
    cutoff = _timestamp(before) if before is not None else datetime.now(UTC).timestamp()
    if cutoff is None:
        raise ValueError("before must be timezone-aware")
    args = [
        "git",
        "--no-pager",
        "-c",
        "core.quotePath=true",
        "-C",
        str(repo),
        "log",
        f"--max-count={options.max_git_commits}",
        f"--before=@{int(cutoff)}",
        "--format=%ct%x00%s",
        "--no-decorate",
        "--no-show-signature",
    ]
    # Bound capture while the child runs. No shell, pager, hooks, network or stderr exposure.
    try:
        process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        import threading

        timer = threading.Timer(options.git_timeout_s, process.kill)
        timer.start()
        try:
            raw = process.stdout.read(options.max_git_bytes + 1)
            if len(raw) > options.max_git_bytes:
                process.kill()
                raw = raw[: options.max_git_bytes].rsplit(b"\n", 1)[0]
            process.wait(timeout=options.git_timeout_s)
        finally:
            timer.cancel()
            process.stdout.close()
            if process.poll() is None:
                process.kill()
                process.wait()
    except (OSError, subprocess.TimeoutExpired):
        return ContextBundle()
    messages = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        stamp, separator, subject = line.partition("\0")
        if separator and stamp.isdigit() and float(stamp) < cutoff:
            messages.append({"role": "assistant", "text": _clean(subject)[:500]})
    result = collect_t3_messages(messages, max_messages=options.max_git_commits)
    return ContextBundle(terms=[replace(term, source="gitlog:subject") for term in result.terms])


def enrich_project_forms(ctx: ContextBundle, *, max_forms: int = 12) -> ContextBundle:
    """Add literal camel/acronym readings; no corrections or labels are inferred."""
    from .pronunciation import EnrichmentOptions

    base = enrich_context(ctx, options=EnrichmentOptions(max_added_forms=max_forms))
    terms = []
    for term in base.terms:
        forms = list(dict.fromkeys([*term.spoken_forms, *spoken_forms(term.text)]))
        # JSON commonly sounds like Jason; this is a literal acronym pronunciation.
        for form in list(forms):
            if re.search(r"\bj s o n\b", form):
                forms.append(re.sub(r"\bj s o n\b", "jason", form))
        terms.append(replace(term, spoken_forms=list(dict.fromkeys(forms))[:max_forms]))
    return replace(base, terms=terms, snippets=list(base.snippets))


def build_project_lexicon(
    repo: str | Path | None = None,
    prior_context: ContextBundle | None = None,
    prior_messages: Sequence[Any] = (),
    before: Any = None,
    options: ProjectLexiconOptions | None = None,
) -> ContextBundle:
    """Collect repo symbols/files/dependencies/gitlog plus strictly preceding T3.

    ``prior_context`` is caller-attested pre-clip context. Never supply the
    current sent message, a reference transcript, future messages or gold labels.
    Timestamped messages with missing/equal/future times are excluded.
    """
    opts = options or ProjectLexiconOptions()
    if len(prior_messages) > opts.collect.max_paths:
        raise ValueError("prior message input exceeds bounded collection limit")
    bundles = []
    if prior_context:
        bundles.append(prior_context)
    if prior_messages:
        bundles.append(
            collect_t3_messages(
                _prior_messages(prior_messages, before, opts.collect.max_chat_messages),
                max_messages=opts.collect.max_chat_messages,
            )
        )
    if repo is not None:
        collector = _Collector(opts.collect)
        _repo(collector, Path(repo))
        bundles.extend((collector.bundle(), _git_context(Path(repo), before, opts)))
    merged: dict[str, Term] = {}
    snippets = []
    for bundle in bundles:
        bounded_snippets = (
            bundle.snippets[-opts.collect.max_snippets :] if opts.collect.max_snippets else []
        )
        snippets.extend(
            _clean(value)[: opts.collect.snippet_chars]
            for value in bounded_snippets
            if isinstance(value, str)
        )
        for term in bundle.terms[: opts.collect.max_terms * 4]:
            if (
                not term.text
                or len(term.text) > opts.collect.max_term_chars
                or _clean(term.text) != term.text
                or not math.isfinite(term.weight)
                or term.weight <= 0
            ):
                continue
            clean_forms = [
                form
                for form in term.spoken_forms[: opts.max_forms]
                if isinstance(form, str) and len(form) <= 256 and _clean(form) == form
            ]
            clean_term = replace(
                term, spoken_forms=clean_forms, source=_clean(term.source[:2000])[:500], ipa=None
            )
            previous = merged.get(term.text)
            if previous:
                clean_term = replace(
                    clean_term,
                    weight=max(previous.weight, term.weight),
                    spoken_forms=list(dict.fromkeys([*previous.spoken_forms, *clean_forms]))[
                        : opts.max_forms
                    ],
                    source=";".join(sorted({previous.source, clean_term.source}))[:500],
                )
            merged[term.text] = clean_term
    terms = sorted(merged.values(), key=lambda term: (-term.weight, term.text))[
        : opts.collect.max_terms
    ]
    return enrich_project_forms(
        ContextBundle(
            terms=terms,
            snippets=snippets[-opts.collect.max_snippets :] if opts.collect.max_snippets else [],
            summary="Project terms: " + ", ".join(term.text for term in terms[:30])
            if terms
            else "",
        ),
        max_forms=opts.max_forms,
    )


def ranked_boost_terms(
    ctx: ContextBundle, top_n: int = 64, query: str | None = None, *, max_chars: int = 3000
) -> list[str]:
    """Return names for a supported OpenRouter context interface, not API keywords.

    No provider-specific payload is invented here. Callers record unsupported
    features. Query is an optional live prior-context query; never a reference.
    """
    if (
        type(top_n) is not int
        or not 0 <= top_n <= 512
        or type(max_chars) is not int
        or max_chars < 0
    ):
        raise ValueError("invalid boost limits")
    words = set(re.findall(r"[a-z0-9]+", (query or "").casefold()))

    def rank(term: Term):
        overlap = len(
            words
            & set(re.findall(r"[a-z0-9]+", " ".join([term.text, *term.spoken_forms]).casefold()))
        )
        return (-overlap, -term.weight, term.text)

    selected, seen, used = [], set(), 0
    for term in sorted(ctx.terms, key=rank):
        if len(selected) >= top_n:
            break
        text = term.text
        if (
            text in seen
            or not _PACKAGE.fullmatch(text)
            or _clean(text) != text
            or not math.isfinite(term.weight)
            or term.weight <= 0
            or used + len(text) + 2 > max_chars
        ):
            continue
        selected.append(text)
        seen.add(text)
        used += len(text) + 2
    return selected
