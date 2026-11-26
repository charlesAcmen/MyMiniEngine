"""Bounded, deterministic terminal sample helper tests."""

from __future__ import annotations

import contextlib
import io
import unittest

from benchmark.diagnostic_samples import (
    DiagnosticSample,
    clip_text,
    evenly_spaced_indices,
    print_diagnostic_samples,
)


class DiagnosticSampleTests(unittest.TestCase):
    def test_evenly_spaced_indices_include_ends_without_duplicates(self) -> None:
        self.assertEqual(evenly_spaced_indices(10, 3), [0, 4, 9])
        self.assertEqual(evenly_spaced_indices(2, 3), [0, 1])
        self.assertEqual(evenly_spaced_indices(0, 3), [])

    def test_clip_marks_empty_and_bounds_normalized_text(self) -> None:
        self.assertEqual(clip_text(" \n\t", 10), "<empty>")
        self.assertEqual(clip_text("one\n two", 20), "one two")
        self.assertEqual(len(clip_text("x" * 20, 10)), 10)

    def test_renderer_prints_metadata_prompt_and_output(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            print_diagnostic_samples(
                [
                    DiagnosticSample(
                        label="request=1",
                        prompt="hello",
                        output="world",
                        details=("finish_reason='stop'",),
                    )
                ]
            )
        rendered = output.getvalue()
        self.assertIn("request=1", rendered)
        self.assertIn("Prompt: hello", rendered)
        self.assertIn("Output: world", rendered)


if __name__ == "__main__":
    unittest.main()
