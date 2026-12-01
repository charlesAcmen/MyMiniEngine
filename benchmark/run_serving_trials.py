"""Run isolated cache-on/off serving trials with a fresh server each time."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

from benchmark.run_cache_trials import (
    stop_server,
    unused_loopback_port,
    wait_for_server,
)


def parse_concurrencies(value: str) -> list[int]:
    values = [int(item) for item in value.split(",")]
    if not values or any(item < 1 for item in values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError(
            "concurrencies must be unique positive comma-separated integers"
        )
    return values


def result_path_from_log(text: str) -> Path:
    marker = "JSON result:"
    for line in reversed(text.splitlines()):
        if marker in line:
            return Path(line.split(marker, 1)[1].strip())
    raise RuntimeError("bench_serving did not announce a JSON result path")


def summarize_measured_trials(paths: list[Path], concurrency: int) -> dict:
    summaries = [
        json.loads(path.read_text(encoding="utf-8"))["results"][str(concurrency)][
            "summary"
        ]
        for path in paths
    ]
    selectors = {
        "wall_time_seconds": lambda item: item["wall_time_seconds"],
        "generation_tokens_per_second": lambda item: item[
            "generation_tokens_per_second"
        ],
        "ttft_p50_ms": lambda item: item["ttft_ms"]["p50"],
        "ttft_p99_ms": lambda item: item["ttft_ms"]["p99"],
        "tpot_p50_ms": lambda item: item["tpot_ms"]["p50"],
        "tpot_p99_ms": lambda item: item["tpot_ms"]["p99"],
    }
    return {
        "measured_runs": len(paths),
        "medians": {
            key: statistics.median(selector(item) for item in summaries)
            for key, selector in selectors.items()
        },
        "artifacts": [str(path) for path in paths],
    }


def run_client_and_write_log(
    command: list[str],
    *,
    cwd: Path,
    environment: dict[str, str],
    client_log_path: Path,
) -> subprocess.CompletedProcess[str]:
    """Preserve combined client output before propagating a non-zero exit."""
    completed = subprocess.run(
        command,
        cwd=cwd,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    client_log_path.write_text(
        completed.stdout or "",
        encoding="utf-8",
    )
    completed.check_returncode()
    return completed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fresh-server serving cache-on/off regression trials",
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--concurrencies", type=parse_concurrencies, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--measured-runs", type=int, default=3)
    parser.add_argument("--num-requests", type=int, default=32)
    parser.add_argument("--input-len", type=int, default=512)
    parser.add_argument("--output-len", type=int, default=32)
    parser.add_argument("--input-len-min-ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mem-fraction-static", type=float, default=0.80)
    parser.add_argument("--startup-timeout", type=float, default=180)
    args = parser.parse_args()

    if args.warmup_runs < 0 or args.measured_runs < 1:
        parser.error("warmup-runs must be non-negative and measured-runs positive")
    if args.num_requests < 1 or args.input_len < 1 or args.output_len < 1:
        parser.error("request count and token lengths must be positive")
    if not 0.0 <= args.input_len_min_ratio <= 1.0:
        parser.error("input-len-min-ratio must be in [0, 1]")

    repo_root = Path(__file__).resolve().parents[1]
    python = Path(sys.executable)
    sampling_config = repo_root / "configs" / "sampling-greedy.json"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(
        {
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
    )

    measured: dict[int, dict[str, list[Path]]] = {
        concurrency: {"cache-on": [], "cache-off": []}
        for concurrency in args.concurrencies
    }
    total_runs = args.warmup_runs + args.measured_runs
    for concurrency in args.concurrencies:
        concurrency_dir = args.output_dir / f"c{concurrency}"
        concurrency_dir.mkdir(parents=True, exist_ok=True)
        for run_index in range(total_runs):
            phase = "warmup" if run_index < args.warmup_runs else "measured"
            phase_index = (
                run_index + 1
                if phase == "warmup"
                else run_index - args.warmup_runs + 1
            )
            for mode in ("cache-on", "cache-off"):
                stem = f"{mode}-{phase}-{phase_index}"
                port = unused_loopback_port()
                base_url = f"http://127.0.0.1:{port}"
                server_log_path = concurrency_dir / f"{stem}-server.log"
                client_log_path = concurrency_dir / f"{stem}-client.log"
                result_path = concurrency_dir / f"{stem}.json"
                server_command = [
                    str(python), "-m", "miniengine",
                    "--model", str(args.model),
                    "--mode", "paged",
                    "--dtype", "bfloat16",
                    "--page-size", "256",
                    "--mem-fraction-static", str(args.mem_fraction_static),
                    "--max-running", str(concurrency),
                    "--sampling-config", str(sampling_config),
                    "--host", "127.0.0.1",
                    "--port", str(port),
                ]
                if mode == "cache-off":
                    server_command.append("--disable-radix-cache")
                client_command = [
                    str(python), "-m", "benchmark.bench_serving",
                    "--base-url", base_url,
                    "--model", str(args.model),
                    "--num-requests", str(args.num_requests),
                    "--input-len", str(args.input_len),
                    "--output-len", str(args.output_len),
                    "--input-len-min-ratio", str(args.input_len_min_ratio),
                    "--concurrencies", str(concurrency),
                    "--seed", str(args.seed),
                    "--show-samples", "0",
                ]

                with server_log_path.open("w", encoding="utf-8") as server_log:
                    process = subprocess.Popen(
                        server_command,
                        cwd=repo_root,
                        env=environment,
                        stdout=server_log,
                        stderr=subprocess.STDOUT,
                        text=True,
                    )
                    try:
                        wait_for_server(base_url, process, args.startup_timeout)
                        completed = run_client_and_write_log(
                            client_command,
                            cwd=repo_root,
                            environment=environment,
                            client_log_path=client_log_path,
                        )
                    finally:
                        stop_server(process)
                generated_path = result_path_from_log(completed.stdout)
                shutil.copy2(generated_path, result_path)
                if phase == "measured":
                    measured[concurrency][mode].append(result_path)

    summary = {
        "schema_version": 1,
        "benchmark": "serving-cache-regression",
        "warmup_runs_excluded": args.warmup_runs,
        "parameters": {
            "model": str(args.model),
            "concurrencies": args.concurrencies,
            "num_requests": args.num_requests,
            "input_len": args.input_len,
            "output_len": args.output_len,
            "input_len_min_ratio": args.input_len_min_ratio,
            "seed": args.seed,
            "mem_fraction_static": args.mem_fraction_static,
        },
        "results": {
            str(concurrency): {
                mode: summarize_measured_trials(paths, concurrency)
                for mode, paths in modes.items()
            }
            for concurrency, modes in measured.items()
        },
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
