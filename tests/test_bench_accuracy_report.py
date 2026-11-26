"""Accuracy benchmark terminal-report regression tests."""

from __future__ import annotations

import contextlib
import io
import unittest

from benchmark.bench_accuracy import EvalResult, print_report


class AccuracyReportTests(unittest.TestCase):
    def test_zero_samples_disables_diagnostic_previews(self) -> None:
        results = [
            EvalResult(
                prompt="question",
                gold="A",
                predicted=None,
                correct=False,
                model_output="answer",
                latency=1.0,
            )
        ]
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            print_report(results, "mmlu", show_samples=0)
        self.assertNotIn("Accuracy diagnostic samples", output.getvalue())


if __name__ == "__main__":
    unittest.main()
