"""Aggregation tests for isolated serving regression trials."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from benchmark.run_serving_trials import summarize_measured_trials


class ServingTrialRunnerTests(unittest.TestCase):
    def test_summary_uses_only_supplied_measured_trial_medians(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for index, value in enumerate((9.0, 1.0, 5.0)):
                path = Path(directory) / f"trial-{index}.json"
                path.write_text(
                    json.dumps(
                        {
                            "results": {
                                "4": {
                                    "summary": {
                                        "wall_time_seconds": value,
                                        "generation_tokens_per_second": value,
                                        "ttft_ms": {"p50": value, "p99": value},
                                        "tpot_ms": {"p50": value, "p99": value},
                                    }
                                }
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                paths.append(path)

            summary = summarize_measured_trials(paths, concurrency=4)

        self.assertEqual(summary["measured_runs"], 3)
        self.assertTrue(all(value == 5.0 for value in summary["medians"].values()))


if __name__ == "__main__":
    unittest.main()
