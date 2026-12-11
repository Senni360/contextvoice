import importlib.util
import json
import math
import tempfile
import unittest
import wave
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from contextvoice.config_paths import default_data_root
from contextvoice.eval import (
    PipelineOutput,
    aggregate_reports,
    evaluate,
    load_audio,
    load_manifest,
    markdown_report,
    write_report,
)
from contextvoice.eval.__main__ import main

TEMP_ROOT = default_data_root() / "runs/eval/test-tmp"
TEMP_ROOT.mkdir(parents=True, exist_ok=True)
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_AUDIO = HAS_NUMPY and importlib.util.find_spec("soundfile") is not None


class EvalCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=TEMP_ROOT)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def dataset(self, refs=("call useState",), **overrides):
        rows = [
            {
                "id": f"u{i}",
                "audio": f"audio/u{i}.wav",
                "text": ref,
                "target_terms": ["useState"] if "useState" in ref else [],
                "duration_s": 99,
                **overrides,
            }
            for i, ref in enumerate(refs)
        ]
        path = self.root / "manifest.jsonl"
        path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
        return load_manifest(path)

    @staticmethod
    def fake_audio(path):
        return [0, 0], 2.0


class RunnerTests(EvalCase):
    def test_injected_audio_and_deterministic_wall_timer(self):
        ticks = iter(i / 1000 for i in range(100))
        seen = []

        def pipeline(audio, ctx):
            seen.append((audio, ctx))
            return "call useState"

        report = evaluate(
            self.dataset(), pipeline, audio_loader=self.fake_audio, clock=lambda: next(ticks)
        )
        row = report["utterances"][0]
        self.assertEqual(seen, [([0, 0], None)])
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["audio_duration_s"], 2)
        self.assertEqual(row["manifest_duration_s"], 99)
        self.assertAlmostEqual(row["timings_ms"]["pipeline"], 1)
        self.assertAlmostEqual(row["timings_ms"]["total"], 6)
        self.assertAlmostEqual(row["rtf"], 0.003)
        self.assertEqual(report["summary"]["term_acc"], 1)
        self.assertIsNone(report["summary"]["timings_ms"]["gpu_wait"]["mean"])

    def test_errors_are_kept_and_excluded_from_quality_denominators(self):
        def pipeline(utterance, ctx):
            if utterance.id == "u1":
                raise RuntimeError("engine unavailable")
            return "call useState"

        report = evaluate(
            self.dataset(("call useState", "edit useState")),
            pipeline,
            input_mode="utterance",
            audio_loader=self.fake_audio,
        )
        summary = report["summary"]
        self.assertEqual((summary["attempted"], summary["succeeded"], summary["failed"]), (2, 1, 1))
        self.assertEqual(summary["term_acc"], 1)
        self.assertEqual(summary["coverage"], 0.5)
        self.assertEqual(summary["attempted_target_recall_lower_bound"], 0.5)
        failure = report["utterances"][1]
        self.assertIsNone(failure["hypothesis"])
        self.assertIsNone(failure["metrics"])
        self.assertEqual(failure["error"]["stage"], "pipeline")
        self.assertEqual(failure["error"]["message"], "engine unavailable")
        self.assertIsNotNone(failure["timings_ms"]["pipeline"])

    def test_prepare_error_and_all_failed_undefined_scores(self):
        def broken(path):
            raise FileNotFoundError("missing WAV")

        report = evaluate(self.dataset(), lambda audio, ctx: "", audio_loader=broken)
        row = report["utterances"][0]
        self.assertEqual(row["error"]["stage"], "prepare")
        self.assertIsNone(row["timings_ms"]["pipeline"])
        self.assertIsNone(row["rtf"])
        self.assertIsNone(report["summary"]["wer"])
        self.assertEqual(report["summary"]["attempted_target_recall_lower_bound"], 0)
        self.assertIsNone(report["summary"]["timings_ms"]["total"]["rtf"])

    def test_bad_duration_is_prepare_error(self):
        for duration in (0, -1, True, math.nan, math.inf, "2"):
            with self.subTest(duration=duration):
                report = evaluate(
                    self.dataset(),
                    lambda audio, ctx: "",
                    audio_loader=lambda path, duration=duration: ([], duration),
                )
                self.assertEqual(report["summary"]["failed"], 1)
                self.assertEqual(report["utterances"][0]["error"]["stage"], "prepare")

    def test_reported_stage_coverage_and_invalid_values(self):
        report = evaluate(
            self.dataset(),
            lambda a, c: PipelineOutput("call useState", {"asr": 12}),
            audio_loader=self.fake_audio,
        )
        stage = report["summary"]["stage_latencies_ms"]["asr"]
        self.assertEqual(stage["source"], "pipeline_reported")
        self.assertEqual(stage["count"], 1)
        self.assertEqual(stage["mean"], 12)
        self.assertEqual(stage["rtf"], 0.006)
        for value in (True, -1, math.nan, math.inf, "12"):
            with self.subTest(value=value):
                report = evaluate(
                    self.dataset(),
                    lambda a, c, value=value: PipelineOutput("", {"asr": value}),
                    audio_loader=self.fake_audio,
                )
                self.assertEqual(report["utterances"][0]["error"]["stage"], "output")

    def test_cancellation_propagates(self):
        def interrupted(a, c):
            raise KeyboardInterrupt()

        with self.assertRaises(KeyboardInterrupt):
            evaluate(self.dataset(), interrupted, audio_loader=self.fake_audio)

    def test_shared_gpu_lock_wraps_pipeline_only(self):
        held = []

        @contextmanager
        def fake_lock():
            held.append(True)
            try:
                yield
            finally:
                held.pop()

        def pipeline(a, c):
            self.assertEqual(held, [True])
            return "call useState"

        with patch("contextvoice.util.gpu_lock", fake_lock):
            report = evaluate(self.dataset(), pipeline, audio_loader=self.fake_audio, gpu=True)
        self.assertEqual(held, [])
        self.assertEqual(report["summary"]["succeeded"], 1)
        self.assertIsNotNone(report["utterances"][0]["timings_ms"]["gpu_wait"])

    def test_wrong_mode_and_noncallable_fail_before_rows(self):
        with self.assertRaises(ValueError):
            evaluate(self.dataset(), lambda a, c: "", input_mode="unknown")
        with self.assertRaises(TypeError):
            evaluate(self.dataset(), None)

    @unittest.skipUnless(HAS_NUMPY, "shared sync still installing numpy")
    def test_shared_transcript_rich_and_unsupported_output(self):
        from contextvoice.types import Candidate, RichTranscript, Span, Transcript

        for value in (
            Transcript("call useState"),
            RichTranscript(
                [Span("call", 0, 1), Span("use state", 1, 2, [Candidate("useState", 0.9)])]
            ),
        ):
            report = evaluate(
                self.dataset(), lambda a, c, value=value: value, audio_loader=self.fake_audio
            )
            self.assertEqual(report["summary"]["term_acc"], 1)
            self.assertEqual(report["summary"]["stage_latencies_ms"], {})
        report = evaluate(self.dataset(), lambda a, c: None, audio_loader=self.fake_audio)
        self.assertEqual(report["utterances"][0]["error"]["stage"], "output")

    @unittest.skipUnless(HAS_NUMPY, "shared sync still installing numpy")
    def test_context_fa_is_scored_before_pipeline_mutation(self):
        (self.root / "contexts").mkdir()
        (self.root / "contexts" / "ctx.json").write_text(
            '{"terms":[{"text":"useState"},{"text":"Redux"}]}', encoding="utf-8"
        )

        def mutate(a, ctx):
            ctx.terms.clear()
            return "call useState Redux"

        report = evaluate(self.dataset(context_id="ctx"), mutate, audio_loader=self.fake_audio)
        self.assertEqual(report["summary"]["term_fa"], 1)
        self.assertEqual(report["utterances"][0]["metrics"]["false_terms"], ["Redux"])

    @unittest.skipUnless(HAS_NUMPY, "shared sync still installing numpy")
    def test_missing_context_is_per_utterance_error(self):
        report = evaluate(
            self.dataset(context_id="missing"), lambda a, c: "", audio_loader=self.fake_audio
        )
        self.assertEqual(report["utterances"][0]["error"]["stage"], "prepare")
        self.assertEqual(report["utterances"][0]["error"]["type"], "FileNotFoundError")

    @unittest.skipUnless(HAS_AUDIO, "shared sync still installing numpy/soundfile")
    def test_real_wav_stereo_short_clip_and_resampling(self):
        import numpy as np

        path = self.root / "stereo.wav"
        # 2 frames < 4 channels checks the shared helper's shape heuristic is avoided.
        with wave.open(str(path), "wb") as output:
            output.setnchannels(4)
            output.setsampwidth(2)
            output.setframerate(16_000)
            output.writeframes(b"\x00\x00" * 8)
        audio, duration = load_audio(path)
        self.assertEqual(audio.shape, (2,))
        self.assertEqual(audio.dtype, np.float32)
        self.assertEqual(duration, 2 / 16_000)
        path = self.root / "8khz.wav"
        with wave.open(str(path), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(8_000)
            output.writeframes(b"\x00\x00" * 800)
        audio, duration = load_audio(path)
        self.assertEqual(len(audio), 1600)
        self.assertEqual(duration, 0.1)

    @unittest.skipUnless(HAS_AUDIO, "shared sync still installing numpy/soundfile")
    def test_empty_and_nonfinite_audio_rejected(self):
        import numpy as np
        import soundfile as sf

        path = self.root / "empty.wav"
        sf.write(path, np.array([], dtype=np.float32), 16_000)
        with self.assertRaises(ValueError):
            load_audio(path)
        path = self.root / "nan.wav"
        sf.write(path, np.array([np.nan], dtype=np.float32), 16_000, subtype="FLOAT")
        with self.assertRaises(ValueError):
            load_audio(path)


class ReportTests(EvalCase):
    def test_json_markdown_unique_output_and_pooled_counts(self):
        first = evaluate(
            self.dataset(("call useState",)),
            lambda a, c: "call useState",
            audio_loader=self.fake_audio,
            name="first",
        )
        second = evaluate(
            self.dataset(("one two three",)),
            lambda a, c: "one two",
            audio_loader=self.fake_audio,
            name="second",
        )
        json1, md1 = write_report(first, self.root / "reports")
        json2, md2 = write_report(second, self.root / "reports")
        self.assertNotEqual(json1.parent, json2.parent)
        self.assertEqual(json.loads(json1.read_text(encoding="utf-8"))["summary"]["term_acc"], 1)
        self.assertIn("unmeasured", md1.read_text(encoding="utf-8"))
        pooled = aggregate_reports([json1, json2])
        self.assertEqual(pooled["summary"]["reference_words"], 5)
        self.assertEqual(pooled["summary"]["word_errors"], 1)
        self.assertEqual(pooled["summary"]["wer"], 0.2)
        self.assertEqual(pooled["summary"]["term_acc"], 1)
        self.assertTrue(write_report(pooled, self.root / "reports")[0].is_file())
        self.assertTrue(md2.is_file())
        with self.assertRaises(ValueError):
            aggregate_reports([json1, json1])

    def test_markdown_escapes_error_cells(self):
        def bad(a, c):
            raise RuntimeError("broken | engine\nnext line")

        report = evaluate(self.dataset(), bad, audio_loader=self.fake_audio)
        markdown = markdown_report(report)
        self.assertIn("broken \\| engine next line", markdown)
        self.assertIn("failed **1**", markdown)

    def test_cli_validation_and_error_codes(self):
        manifest = self.dataset().manifest_path
        self.assertEqual(main(["validate", str(manifest)]), 0)
        self.assertEqual(main(["validate", str(self.root / "absent.jsonl")]), 2)
        self.assertEqual(main(["run", str(manifest), "--pipeline", "bad-spec"]), 2)
        self.assertEqual(
            main(
                [
                    "run",
                    str(manifest),
                    "--pipeline",
                    "builtins:str",
                    "--output-dir",
                    str(self.root / "failed"),
                ]
            ),
            1,
        )
        self.assertEqual(
            main(
                [
                    "run",
                    str(manifest),
                    "--pipeline",
                    "builtins:str",
                    "--allow-errors",
                    "--output-dir",
                    str(self.root / "failed"),
                ]
            ),
            0,
        )
        report = evaluate(
            self.dataset(), lambda a, c: "call useState", audio_loader=self.fake_audio
        )
        json_path, _ = write_report(report, self.root / "reports")
        self.assertEqual(
            main(["aggregate", str(json_path), "--output-dir", str(self.root / "pooled")]), 0
        )
