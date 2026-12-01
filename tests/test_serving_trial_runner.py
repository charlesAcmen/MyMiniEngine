"""Aggregation tests for isolated serving regression trials."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import sys
import unittest

from benchmark.run_serving_trials import (
    run_client_and_write_log,
    summarize_measured_trials,
)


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

    def test_failed_client_output_is_written_before_error_is_propagated(self) -> None:
        command = [
            sys.executable,
            "-c",
            (
                "import sys; "
                "print('request 7 failed: HTTP 503 KV_CAPACITY_EXHAUSTED'); "
                "print('client traceback: benchmark request failed', file=sys.stderr); "
                "raise SystemExit(3)"
            ),
        ]
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "cache-on-measured-1-client.log"
            with self.assertRaises(subprocess.CalledProcessError) as raised:
                run_client_and_write_log(
                    command,
                    cwd=Path(directory),
                    environment={},
                    client_log_path=log_path,
                )

            self.assertEqual(raised.exception.returncode, 3)
            log = log_path.read_text(encoding="utf-8")
            self.assertIn(
                "request 7 failed: HTTP 503 KV_CAPACITY_EXHAUSTED",
                log,
            )


if __name__ == "__main__":
    unittest.main()
