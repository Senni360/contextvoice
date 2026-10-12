"""Public evaluation API; no engines, network, GPU, or datasets are loaded on import."""

from .manifest import (
    Dataset,
    ManifestError,
    Utterance,
    load_context,
    load_manifest,
    safe_relative_path,
)
from .metrics import (
    TextMetrics,
    contains_term,
    false_context_terms,
    normalize_words,
    score_text,
    term_accuracy,
    word_error_rate,
)
from .report import aggregate_reports, markdown_report, write_report
from .runner import (
    PipelineInput,
    PipelineOutput,
    aggregate_results,
    evaluate,
    load_audio,
    run_evaluation,
)

__all__ = [
    "Dataset",
    "ManifestError",
    "PipelineInput",
    "PipelineOutput",
    "TextMetrics",
    "Utterance",
    "aggregate_reports",
    "aggregate_results",
    "contains_term",
    "evaluate",
    "false_context_terms",
    "load_audio",
    "load_context",
    "load_manifest",
    "markdown_report",
    "normalize_words",
    "run_evaluation",
    "safe_relative_path",
    "score_text",
    "term_accuracy",
    "word_error_rate",
    "write_report",
]
