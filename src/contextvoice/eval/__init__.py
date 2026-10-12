"""Public evaluation API; no engines, network, GPU, or datasets are loaded on import."""

from .manifest import Dataset, ManifestError, Utterance, load_context, load_manifest, safe_relative_path
from .metrics import (TextMetrics, contains_term, false_context_terms, normalize_words, score_text,
                      term_accuracy, word_error_rate)
from .report import aggregate_reports, markdown_report, write_report
from .runner import PipelineOutput, aggregate_results, evaluate, load_audio, run_evaluation

__all__ = ["Dataset", "ManifestError", "Utterance", "load_context", "load_manifest",
           "safe_relative_path", "TextMetrics", "contains_term", "false_context_terms",
           "normalize_words", "score_text", "term_accuracy", "word_error_rate",
           "PipelineOutput", "aggregate_results", "evaluate", "load_audio", "run_evaluation",
           "aggregate_reports", "markdown_report", "write_report"]
