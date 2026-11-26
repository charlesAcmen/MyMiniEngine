"""Aggregation tests for isolated cache trials."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from benchmark.run_cache_trials import summarize_measured_trials


class CacheTrialRunnerTests(unittest.TestCase):
    def test_summary_uses_only_supplied_measured_trial_medians(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for index, value in enumerate((9.0, 1.0, 5.0)):
                path = Path(directory) / f"trial-{index}.json"
                path.write_text(
                    json.dumps(
                        {
                            "summary": {
                                "wall_time_seconds": value,
                                "throughput_requests_per_second": value,
                                "ttft_p50_ms": value,
                                "ttft_p99_ms": value,
                                "latency_p50_ms": value,
                                "latency_p99_ms": value,
                                "cache_hit_rate": value,
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                paths.append(path)

            summary = summarize_measured_trials(paths)

        self.assertEqual(summary["measured_runs"], 3)
        self.assertTrue(all(value == 5.0 for value in summary["medians"].values()))
