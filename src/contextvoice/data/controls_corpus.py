"""Fixed corpus definitions, independent of transcription output or ground truth context."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

VERSION = "controls-v1"
VOICES = (
    "af_bella",
    "af_heart",
    "af_nicole",
    "af_sarah",
    "am_adam",
    "am_michael",
    "bf_emma",
    "bm_george",
)
ABLATIONS = ("none", "unrelated", "project", "homophones")
MANIFEST_FIELDS = {
    "id",
    "audio",
    "text",
    "spoken",
    "context_id",
    "target_terms",
    "source",
    "speaker",
    "split",
}

# Written/spoken mappings are corpus definitions, never inferred from a reference.
TERM_DEFS = (
    ("Claude", "cloud", "proper_noun"),
    ("useState", "use state", "identifier"),
    ("Rich", "rich", "proper_noun"),
    ("ClickHouse", "click house", "proper_noun"),
    ("AuthProvider", "auth provider", "identifier"),
    ("Cloudflare", "cloud flare", "proper_noun"),
    ("Clause", "clause", "identifier"),
    ("Provider", "provider", "identifier"),
    ("React", "react", "proper_noun"),
    ("Zod", "zod", "proper_noun"),
    ("Zustand", "zoo stand", "proper_noun"),
    ("useEffect", "use effect", "identifier"),
)
CONFUSABLE = {"Claude", "useState", "Rich", "ClickHouse", "AuthProvider", "Clause", "Provider"}


def context_definitions() -> dict[str, dict]:
    """Serialized ContextBundle: weights belong to Term entries under ``terms``."""
    terms = [
        {
            "text": text,
            "spoken_forms": [spoken],
            "weight": 1.0,
            "kind": kind,
            "source": "corpus:fictional-project",
        }
        for text, spoken, kind in TERM_DEFS
    ]
    snippets = [
        "Project dependencies: React, Zod, Zustand, Rich and ClickHouse.",
        "Component inventory: AuthProvider, Provider, Clause, useState and useEffect.",
        "Integration backlog: Claude and Cloudflare adapters.",
    ]
    return {
        "none": {"terms": [], "summary": "", "snippets": []},
        "unrelated": {
            "terms": [
                {
                    "text": t,
                    "spoken_forms": [t.lower()],
                    "weight": 1.0,
                    "kind": "proper_noun",
                    "source": "corpus:fictional-garden",
                }
                for t in ("Lavender", "Marigold", "Azalea", "Juniper")
            ],
            "summary": "A garden inventory records flower beds and irrigation.",
            "snippets": ["Inventory categories: Lavender, Marigold, Azalea and Juniper."],
        },
        "project": {
            "terms": terms,
            "summary": "A fictional application integrates coding libraries.",
            "snippets": snippets,
        },
        "homophones": {
            "terms": [{**t, "weight": 3.0 if t["text"] in CONFUSABLE else 0.25} for t in terms],
            "summary": "The active fictional project prioritizes its component and integration names.",
            "snippets": snippets,
        },
    }


@dataclass(frozen=True)
class ControlSpec:
    group_id: str
    family: str
    category: str
    domain: str
    split: str
    text: str
    spoken: str
    target_terms: tuple[str, ...]
    voice: str
    speed: float


# Split is assigned explicitly to whole template families, before voice/noise expansion.
# Six variations per ordinary family; eight per near-homophone family; five per positive.
ORDINARY = (
    (
        "weather",
        "dev",
        "ordinary",
        "The {x} cloud moved across the sky.",
        ("small", "dark", "thin", "grey", "high", "low"),
    ),
    (
        "contract",
        "test",
        "ordinary",
        "Read the clause about {x} before signing.",
        ("payment", "delivery", "rent", "repairs", "insurance", "renewal"),
    ),
    (
        "food",
        "dev",
        "ordinary",
        "The {x} tasted rich after cooking.",
        ("soup", "sauce", "stew", "broth", "gravy", "pudding"),
    ),
    (
        "mouse",
        "test",
        "coding",
        "Please click the {x} button once.",
        ("blue", "green", "small", "round", "left", "right"),
    ),
    (
        "civic",
        "test",
        "ordinary",
        "We use state {x} to plan the trip.",
        ("maps", "roads", "parks", "routes", "records", "guides"),
    ),
    (
        "service",
        "dev",
        "ordinary",
        "Ask the provider about the {x} service.",
        ("phone", "water", "power", "postal", "health", "internet"),
    ),
    (
        "storage",
        "test",
        "coding",
        "Keep the {x} backup in cloud storage.",
        ("daily", "weekly", "monthly", "recent", "local", "encrypted"),
    ),
    (
        "query",
        "dev",
        "coding",
        "Check the clause in the {x} query.",
        ("search", "report", "billing", "audit", "export", "lookup"),
    ),
    (
        "format",
        "test",
        "coding",
        "Export the {x} document as rich text.",
        ("draft", "final", "short", "long", "revised", "shared"),
    ),
    (
        "preferences",
        "dev",
        "coding",
        "Please use state preferences for the {x} display.",
        ("map", "chart", "table", "menu", "preview", "calendar"),
    ),
)
NEAR = (
    (
        "cloud-report",
        "test",
        "ordinary",
        "Describe the cloud above the {x}.",
        ("hill", "lake", "farm", "town", "bridge", "harbor", "forest", "valley"),
    ),
    (
        "clause-edit",
        "dev",
        "coding",
        "Edit the clause in the {x} agreement.",
        ("rental", "hosting", "support", "sales", "service", "supplier", "license", "travel"),
    ),
    (
        "rich-color",
        "test",
        "ordinary",
        "Choose a rich {x} color for the room.",
        ("blue", "red", "green", "purple", "brown", "orange", "gold", "yellow"),
    ),
    (
        "click-house",
        "dev",
        "ordinary",
        "On the map, click house number {x}.",
        ("two", "three", "four", "five", "six", "seven", "eight", "nine"),
    ),
    (
        "state-benefits",
        "test",
        "ordinary",
        "Residents use state {x} during the winter.",
        (
            "benefits",
            "services",
            "facilities",
            "shelters",
            "transport",
            "funding",
            "assistance",
            "programs",
        ),
    ),
)
POSITIVE = (
    (
        "claude-integration",
        "dev",
        "Claude",
        "cloud",
        "Ask {term} to review the {x}.",
        ("patch", "change", "function", "module", "proposal"),
    ),
    (
        "hook-update",
        "test",
        "useState",
        "use state",
        "Update {term} inside the {x} component.",
        ("search", "profile", "settings", "checkout", "preview"),
    ),
    (
        "rich-output",
        "dev",
        "Rich",
        "rich",
        "Use {term} to format the {x} output.",
        ("terminal", "console", "table", "status", "progress"),
    ),
    (
        "database-inspect",
        "test",
        "ClickHouse",
        "click house",
        "Inspect the {x} table in {term}.",
        ("events", "sessions", "orders", "metrics", "errors"),
    ),
    (
        "auth-component",
        "test",
        "AuthProvider",
        "auth provider",
        "Move {term} into the {x} module.",
        ("account", "login", "security", "session", "identity"),
    ),
)


def corpus_specs() -> tuple[ControlSpec, ...]:
    specs = []
    for category, families in (("negative", ORDINARY), ("near_homophone", NEAR)):
        for family, split, domain, template, values in families:
            for j, value in enumerate(values):
                text = template.format(x=value)
                i = len(specs)
                specs.append(
                    ControlSpec(
                        f"{VERSION}-{family}-{j:02d}",
                        family,
                        category,
                        domain,
                        split,
                        text,
                        text,
                        (),
                        VOICES[i % 8],
                        (0.95, 1.0, 1.05)[i % 3],
                    )
                )
    for family, split, term, spoken, template, values in POSITIVE:
        for j, value in enumerate(values):
            i = len(specs)
            specs.append(
                ControlSpec(
                    f"{VERSION}-{family}-{j:02d}",
                    family,
                    "positive",
                    "coding",
                    split,
                    template.format(term=term, x=value),
                    template.format(term=spoken, x=value),
                    (term,),
                    VOICES[i % 8],
                    (0.95, 1.0, 1.05)[i % 3],
                )
            )
    validate_specs(specs)
    return tuple(specs)


def validate_specs(specs) -> None:
    from contextvoice.eval.metrics import contains_term

    terms = {t[0]: t[1] for t in TERM_DEFS}
    splits, ids = {}, set()
    for spec in specs:
        if spec.group_id in ids:
            raise ValueError("duplicate group id")
        ids.add(spec.group_id)
        if splits.setdefault(spec.family, spec.split) != spec.split:
            raise ValueError("template family crosses splits")
        if spec.category != "positive":
            if spec.target_terms or any(contains_term(spec.text, t) for t in terms):
                raise ValueError("negative reference contains a project identifier")
            if spec.spoken != spec.text:
                raise ValueError("negative spoken/reference mismatch")
        else:
            if not spec.target_terms:
                raise ValueError("positive lacks targets")
            expected = spec.text
            for term in spec.target_terms:
                if not contains_term(spec.text, term):
                    raise ValueError("positive target absent")
                expected = expected.replace(term, terms[term])
            if expected != spec.spoken:
                raise ValueError("positive spoken/reference mismatch")


def definition_hash() -> str:
    from dataclasses import asdict

    payload = {
        "version": VERSION,
        "specs": [asdict(s) for s in corpus_specs()],
        "contexts": context_definitions(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
