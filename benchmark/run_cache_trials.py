"""Run isolated M3 Part-B cache trials with a fresh server each time."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import sys
import time
from urllib.request import urlopen


def unused_loopback_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_for_server(base_url: str, process: subprocess.Popen, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited during startup with {process.returncode}")
        try:
            with urlopen(f"{base_url}/health", timeout=1) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(0.25)
    raise TimeoutError(f"server did not become healthy within {timeout}s")


def stop_server(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)


def summarize_measured_trials(paths: list[Path]) -> dict:
    """Report trial count and medians without hiding individual artifacts."""
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    keys = (
        "wall_time_seconds",
        "throughput_requests_per_second",
        "ttft_p50_ms",
        "ttft_p99_ms",
        "latency_p50_ms",
        "latency_p99_ms",
        "cache_hit_rate",
    )
    return {
        "measured_runs": len(reports),
        "medians": {
            key: statistics.median(report["summary"][key] for report in reports)
            for key in keys
        },
        "artifacts": [str(path) for path in paths],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fresh-server cache-on/off trials for one concurrency",
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--workload", choices=["shared", "multiturn"], required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--measured-runs", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--num-sessions", type=int, default=16)
    parser.add_argument("--turns-per-session", type=int, default=5)
    parser.add_argument("--system-prompt-repeats", type=int, default=12)
    parser.add_argument("--num-groups", type=int, default=10)
    parser.add_argument("--questions-per-group", type=int, default=10)
    parser.add_argument("--shared-prefix-len", type=int, default=2000)
    parser.add_argument("--question-len", type=int, default=0)
    parser.add_argument("--mem-fraction-static", type=float, default=0.80)
    parser.add_argument("--startup-timeout", type=float, default=180)
    args = parser.parse_args()

    if args.concurrency < 1:
        parser.error("--concurrency must be positive")
    if args.warmup_runs < 0 or args.measured_runs < 1:
        parser.error("warmup-runs must be non-negative and measured-runs positive")
    if args.workload == "multiturn" and args.fixture is None:
        parser.error("multiturn isolated trials require --fixture")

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

    measured_by_mode: dict[str, list[Path]] = {"cache-on": [], "cache-off": []}
    total_runs = args.warmup_runs + args.measured_runs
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
            server_log_path = args.output_dir / f"{stem}-server.log"
            client_log_path = args.output_dir / f"{stem}-client.log"
            result_path = args.output_dir / f"{stem}.json"
            server_command = [
                str(python), "-m", "miniengine",
                "--model", str(args.model),
                "--mode", "paged",
                "--dtype", "bfloat16",
                "--page-size", "256",
                "--mem-fraction-static", str(args.mem_fraction_static),
                "--max-running", str(args.concurrency),
                "--sampling-config", str(sampling_config),
                "--host", "127.0.0.1",
                "--port", str(port),
            ]
            if mode == "cache-off":
                server_command.append("--disable-radix-cache")

            client_command = [
                str(python), "-m", "benchmark.bench_cache",
                "--base-url", base_url,
                "--workload", args.workload,
                "--concurrency", str(args.concurrency),
                "--max-tokens", str(args.max_tokens),
                "--show-samples", "0",
                "--output-json", str(result_path),
            ]
            if args.workload == "multiturn":
                client_command.extend(
                    [
                        "--num-sessions", str(args.num_sessions),
                        "--turns-per-session", str(args.turns_per_session),
                        "--multiturn-system-prompt-repeats",
                        str(args.system_prompt_repeats),
                        "--multiturn-fixture-in", str(args.fixture),
                    ]
                )
            else:
                client_command.extend(
                    [
                        "--num-groups", str(args.num_groups),
                        "--questions-per-group", str(args.questions_per_group),
                        "--shared-prefix-len", str(args.shared_prefix_len),
                        "--question-len", str(args.question_len),
                    ]
                )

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
                    with client_log_path.open("w", encoding="utf-8") as client_log:
                        subprocess.run(
                            client_command,
                            cwd=repo_root,
                            env=environment,
                            stdout=client_log,
                            stderr=subprocess.STDOUT,
                            text=True,
                            check=True,
                        )
                finally:
                    stop_server(process)
            if phase == "measured":
                measured_by_mode[mode].append(result_path)

    summary = {
        "schema_version": 1,
        "workload": args.workload,
        "concurrency": args.concurrency,
        "warmup_runs_excluded": args.warmup_runs,
        "modes": {
            mode: summarize_measured_trials(paths)
            for mode, paths in measured_by_mode.items()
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
