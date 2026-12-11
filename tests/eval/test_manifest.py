import importlib.util
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from contextvoice.config_paths import default_data_root
from contextvoice.eval.manifest import (
    ManifestError,
    load_context,
    load_manifest,
    safe_relative_path,
)

TEMP_ROOT = default_data_root() / "runs/eval/test-tmp"
TEMP_ROOT.mkdir(parents=True, exist_ok=True)


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=TEMP_ROOT)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "manifest.jsonl"
        self.row = {
            "id": "u1",
            "audio": "audio/u1.wav",
            "text": "call useState",
            "target_terms": ["useState"],
            "context_id": "repo-zod",
            "split": "test",
        }

    def write(self, rows=None):
        self.path.write_text(
            "\n".join(json.dumps(row) for row in (rows or [self.row])) + "\n", encoding="utf-8"
        )
        return self.path

    def test_load_and_safe_resolution(self):
        dataset = load_manifest(self.write())
        row = dataset.utterances[0]
        self.assertEqual(row.audio_path, self.root / "audio" / "u1.wav")
        self.assertEqual(row.context_path, self.root / "contexts" / "repo-zod.json")
        self.assertEqual(len(dataset.sha256), 64)
        self.assertEqual(safe_relative_path(self.root, r"audio\u1.wav"), row.audio_path)

    def test_absolute_traversal_devices_and_ads_rejected(self):
        paths = [
            "../x.wav",
            r"audio\..\x.wav",
            "audio//x.wav",
            "./x.wav",
            "/x.wav",
            r"C:\x.wav",
            "C:x.wav",
            r"\x.wav",
            r"\\host\share\x.wav",
            "x.wav:secret",
            "audio/NUL.wav",
            "CON",
            "audio/COM1.wav",
            "audio/x. ",
            "audio/x.",
            "x\x00.wav",
        ]
        for path in paths:
            with self.subTest(path=path), self.assertRaises(ManifestError):
                safe_relative_path(self.root, path)

    def test_symlink_escape(self):
        outside = self.root.parent / (self.root.name + "-outside")
        outside.mkdir()
        self.addCleanup(outside.rmdir)
        try:
            (self.root / "link").symlink_to(outside, target_is_directory=True)
        except OSError as exc:
            if os.name != "nt":
                self.skipTest(f"symlink creation unavailable: {exc}")
            # NTFS junctions do not need elevated symlink privileges on Windows.
            result = subprocess.run(
                ["cmd.exe", "/c", "mklink", "/J", str(self.root / "link"), str(outside)],
                check=False,
                capture_output=True,
                text=True,
            )
            if result.returncode:
                self.skipTest(f"junction creation unavailable: {result.stderr}")
        with self.assertRaises(ManifestError):
            safe_relative_path(self.root, "link/x.wav")

    def test_invalid_rows(self):
        for patch in (
            {"text": 1},
            {"target_terms": "useState"},
            {"id": ""},
            {"audio": "../x"},
            {"context_id": "../repo"},
            {"unknown": True},
            {"target_terms": ["State"]},
            {"target_terms": ["useState", "useState"]},
            {"duration_s": True},
            {"duration_s": -1},
            {"source": None},
        ):
            with self.subTest(patch=patch), self.assertRaises(ManifestError):
                load_manifest(self.write([{**self.row, **patch}]))

    def test_duplicate_ids_and_missing_fields(self):
        with self.assertRaisesRegex(ManifestError, "duplicate utterance"):
            load_manifest(self.write([self.row, self.row]))
        for key in ("id", "audio", "text", "target_terms"):
            row = self.row.copy()
            del row[key]
            with self.subTest(key=key), self.assertRaises(ManifestError):
                load_manifest(self.write([row]))

    def test_bad_json_duplicates_nonfinite_blank_and_empty(self):
        contents = [
            "",
            "\n",
            "[]",
            '{"id":"x","id":"y"}',
            "{bad}",
            json.dumps({**self.row, "duration_s": float("nan")}),
            json.dumps(self.row) + "\n\n",
        ]
        for content in contents:
            self.path.write_text(content, encoding="utf-8")
            with self.subTest(content=content), self.assertRaises(ManifestError):
                load_manifest(self.path)

    def test_validation_precedes_split_and_limit(self):
        self.write([self.row, {**self.row, "id": "u2", "audio": "../x", "split": "dev"}])
        with self.assertRaises(ManifestError):
            load_manifest(self.path, split="test", limit=1)

    def test_bom_selection_and_limits(self):
        self.write([self.row, {**self.row, "id": "u2", "split": "dev"}])
        self.path.write_bytes(b"\xef\xbb\xbf" + self.path.read_bytes())
        self.assertEqual(len(load_manifest(self.path, split="dev")), 1)
        self.assertEqual(len(load_manifest(self.path, limit=1)), 1)
        for limit in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                load_manifest(self.path, limit=limit)
        with self.assertRaises(ManifestError):
            load_manifest(self.path, split="absent")

    def test_unicode_line_separator_inside_json_string(self):
        self.path.write_text(
            json.dumps({**self.row, "text": "call useState\u2028then continue"}, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )
        self.assertEqual(
            load_manifest(self.path).utterances[0].text, "call useState\u2028then continue"
        )

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "shared sync still installing numpy")
    def test_context_shared_contract_and_malformed_fields(self):
        path = self.root / "context.json"
        path.write_text(
            json.dumps(
                {
                    "terms": [
                        {
                            "text": "useState",
                            "spoken_forms": ["use state"],
                            "weight": 1.2,
                            "kind": "identifier",
                            "ipa": "ipa",
                        }
                    ],
                    "summary": "project",
                    "snippets": ["snippet"],
                }
            ),
            encoding="utf-8",
        )
        context = load_context(path)
        self.assertEqual(context.terms[0].text, "useState")
        self.assertEqual(context.summary, "project")
        for bad in (
            {"terms": "bad"},
            {"unknown": 1},
            {"terms": [{"text": " x"}]},
            {"terms": [{"text": "x", "weight": True}]},
            {"terms": [{"text": "x", "kind": "bogus"}]},
        ):
            path.write_text(json.dumps(bad), encoding="utf-8")
            with self.subTest(bad=bad), self.assertRaises(ManifestError):
                load_context(path)
