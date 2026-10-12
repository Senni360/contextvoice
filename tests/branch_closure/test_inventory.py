"""Meaningful audit failure modes, using only stdlib and authored source bytes."""

import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "branch_closure.py"
SPEC = importlib.util.spec_from_file_location("branch_closure", SCRIPT)
closure = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(closure)


class InventoryTests(unittest.TestCase):
    def test_missing_content_is_not_mistaken_for_ancestry_proof(self):
        result = closure.compare("tests/a.py", b"def test_a():\n    assert True\n", None)
        self.assertEqual(result["classification"], "missing")
        self.assertIsNone(result["target_sha256"])

    def test_formatting_changes_preserve_ast_and_assertions(self):
        old = b"def test_a():\n    assert a == 2\n"
        new = b"def test_a():\n    # explanation\n    assert (a == 2)\n"
        result = closure.compare("tests/a.py", old, new)
        self.assertTrue(result["ast_equal"])
        self.assertEqual(result["removed_assertion_count"], 0)
        self.assertEqual(result["missing_test_names"], [])

    def test_removed_test_and_assertion_are_visible(self):
        old = b"def test_a():\n    assert a == 2\n"
        result = closure.compare("tests/a.py", old, b"value = 2\n")
        self.assertEqual(result["missing_test_names"], ["test_a"])
        self.assertEqual(result["removed_assertion_count"], 1)

    def test_stronger_contract_still_requires_human_review(self):
        old = b"def test_a():\n    assert result == 1\n"
        new = b"def test_a():\n    assert result == 0\n"
        result = closure.compare("tests/a.py", old, new)
        self.assertEqual(result["classification"], "evolved_requires_review")
        self.assertEqual(result["removed_assertion_count"], 1)

    def test_duplicate_assertions_are_counted(self):
        old = b"def test_a():\n    assert ok\n    assert ok\n"
        new = b"def test_a():\n    assert ok\n"
        self.assertEqual(closure.compare("tests/a.py", old, new)["removed_assertion_count"], 1)

    def test_document_addition_preserves_historical_lines(self):
        result = closure.compare(
            "docs/a.md", b"# History\nMeasured 5/7\n", b"# History\nClosure added\nMeasured 5/7\n"
        )
        self.assertEqual(result["absent_historical_line_count"], 0)

    def test_audited_source_is_never_executed_or_serialized(self):
        source = b"raise RuntimeError('should never execute')\ndef test_a():\n    assert ok\n"
        result = closure.compare("tests/a.py", source, source)
        self.assertEqual(result["classification"], "exact")
        self.assertNotIn("should never execute", str(result))


if __name__ == "__main__":
    unittest.main()
