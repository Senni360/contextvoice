import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("s2_models", Path(__file__).resolve().parents[2] / "scripts/resolve_s2_models.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_summary_keeps_micro_denominators_and_failures():
    rows = [{"model": "test", "status": status, "latency_ms": latency,
             "metrics": {"target_hits": hits, "target_count": count, "term_fa": fa,
                         "word_errors": errors, "reference_words": words}}
            for status, latency, hits, count, fa, errors, words in [
                ("selected", 100, 1, 1, 0, 1, 2),
                ("error_base_fallback", None, 0, 3, 1, 1, 8)]]
    out = runner.summarize(rows)["test"]
    assert out["term_acc"] == .25 and out["wer"] == .2
    assert out["rows"] == 2 and out["latency_n"] == 1
    assert out["term_fa_total"] == 1 and out["statuses"]["error_base_fallback"] == 1
