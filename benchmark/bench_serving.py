"""
Serving benchmark — throughput & latency under varying concurrency.

Sends streaming requests to a running MiniEngine server, sweeping
concurrency from 1 to 32 (configurable).  Prompts are read only from local WildChat Parquet files and truncated /
padded to the target input length.

Usage:
    # Start the server first, then:
    python -m benchmark.bench_serving
    python -m benchmark.bench_serving --input-len 512 --output-len 256 --input-len-min-ratio 0.5
    python -m benchmark.bench_serving --concurrencies 1,2,4,8,16,32

Reports per concurrency level:
    - TTFT          p50 / p99  (time to first token)
    - Completion    p50 / p99  (end-to-end request latency)
    - Generation throughput    (output tokens / s)

Requires: aiohttp, numpy, pyarrow, transformers
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import aiohttp
import numpy as np

from benchmark.result_artifacts import (
    announce_result,
    validate_result_filename,
    write_benchmark_result,
)
from benchmark.diagnostic_samples import (
    DiagnosticSample,
    clip_text,
    evenly_spaced_indices,
    print_diagnostic_samples,
)
from benchmark.server_metadata import fetch_server_model_metadata
from miniengine.cli import (
    non_negative_int,
    positive_int,
    positive_int_csv,
    unit_interval,
)


# ── Per-request metrics ────────────────────────────────────────────────


@dataclass
class RequestMetrics:
    input_len: int
    target_output_len: int | None
    request_index: int = 0
    prompt_preview: str = ""
    output_preview: str = ""
    finish_reason: str | None = None
    start_time: float = 0.0
    first_token_time: float | None = None
    end_time: float | None = None
    num_output_tokens: int = 0
    error: str | None = None

    @property
    def ttft(self) -> float | None:
        if self.first_token_time is None:
            return None
        return self.first_token_time - self.start_time

    @property
    def completion_latency(self) -> float | None:
        if self.end_time is None:
            return None
        return self.end_time - self.start_time

    @property
    def tpot(self) -> float | None:
        if self.end_time is None or self.first_token_time is None:
            return None
        if self.num_output_tokens <= 1:
            return None
        return (self.end_time - self.first_token_time) / (self.num_output_tokens - 1)


# ── Prompt generation ──────────────────────────────────────────────────


DEFAULT_PROMPT_DATA_DIR = (
    Path(__file__).resolve().parent.parent / "data" / "WildChat-1M" / "data"
)


def iter_local_prompts(prompt_data_dir: Path) -> Iterator[str]:
    """Yield usable WildChat prompts in deterministic on-disk order."""
    from pyarrow.parquet import ParquetFile

    parquet_files = sorted(prompt_data_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(
            f"No Parquet files found in {prompt_data_dir}. "
            "Download the local WildChat dataset before running this benchmark."
        )

    print(f"  Loading local WildChat prompts from: {prompt_data_dir}", flush=True)
    for parquet_path in parquet_files:
        for batch in ParquetFile(parquet_path).iter_batches(
            columns=["conversation"], batch_size=1024
        ):
            for row in batch.to_pylist():
                conversation = row["conversation"]
                if not conversation or conversation[0]["role"] != "user":
                    continue
                prompt = conversation[0]["content"].strip()
                if 20 < len(prompt) < 50000:
                    yield prompt


def chat_template_token_ids(tokenizer, messages: list[dict[str, str]]) -> list[int]:
    """Normalize tokenizer-version-specific chat-template output to token ids."""
    try:
        tokenized = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        tokenized = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
        )

    if hasattr(tokenized, "input_ids"):
        return list(tokenized["input_ids"])
    if hasattr(tokenized, "ids"):
        return list(tokenized.ids)
    return list(tokenized)


def build_exact_length_messages(
    tokenizer,
    prompt_ids: list[int],
    input_len: int,
) -> tuple[list[dict[str, str]], int]:
    """Truncate one sufficiently long prompt to an exact chat-template length."""
    empty_messages = [{"role": "user", "content": ""}]
    template_overhead = len(chat_template_token_ids(tokenizer, empty_messages))
    if input_len < template_overhead:
        raise ValueError(
            f"input_len={input_len} is smaller than template overhead={template_overhead}"
        )

    content_len = input_len - template_overhead
    if len(prompt_ids) < content_len:
        raise ValueError(
            f"Prompt has {len(prompt_ids)} content tokens, but {content_len} are required"
        )
    content = tokenizer.decode(
        prompt_ids[:content_len],
        skip_special_tokens=True,
    )
    messages = [{"role": "user", "content": content}]
    actual_input_len = len(chat_template_token_ids(tokenizer, messages))
    #this part it necessary,cause encode(decode(ids)) == ids is not guarenteed
    if actual_input_len != input_len:
        raise RuntimeError(
            "Could not build an exact chat-template input length: "
            f"wanted {input_len}, got {actual_input_len}"
        )
    return messages, actual_input_len


def prepare_requests(
    prompts: Iterable[str],
    tokenizer,
    num_requests: int,
    input_len: int,
    output_len: int | None,
    max_tokens: int,
    input_len_min_ratio: float,
) -> list[dict]:
    """
    Prepare requests with controlled input lengths and either fixed or natural output.

    input_len_min_ratio:
        Shortest input as a fraction of input_len.  1.0 makes every input
        exact; 0.5 samples uniformly from [50%, 100%].  When output_len is
        provided, every request samples exactly that many tokens.  Natural
        mode ends at EOS or max_tokens; its actual length comes from usage.
    """
    template_overhead = len(
        chat_template_token_ids(tokenizer, [{"role": "user", "content": ""}])
    )
    if input_len < template_overhead:
        raise ValueError(
            f"input_len={input_len} is smaller than template overhead={template_overhead}"
        )

    requests = []
    prompt_iter = iter(prompts)
    consumed_prompts = 0
    for i in range(num_requests):
        # Compute this request's target lengths
        if input_len_min_ratio >= 1.0:
            req_input_len = input_len
        else:
            lo_frac = input_len_min_ratio# e.g. 0.5 → sample from [50%, 100%] of target
            min_in = max(template_overhead, int(input_len * lo_frac))
            req_input_len = random.randint(min_in, input_len)
        req_output_len = output_len

        content_len = req_input_len - template_overhead
        prompt_parts: list[str] = []
        prompt_ids: list[int] = []
        while len(prompt_ids) < content_len:
            try:
                raw_prompt = next(prompt_iter)
            except StopIteration as exc:
                raise RuntimeError(
                    "WildChat data was exhausted before enough content tokens "
                    f"were found: built {len(requests)}/{num_requests} requests "
                    f"from {consumed_prompts} prompts"
                ) from exc

            consumed_prompts += 1
            prompt_parts.append(raw_prompt)
            prompt_ids = tokenizer.encode(
                "".join(prompt_parts), add_special_tokens=False
            )

        messages, actual_input_len = build_exact_length_messages(
            tokenizer, prompt_ids, req_input_len
        )
        requests.append(
            {
                "request_index": i,
                "messages": messages,
                "prompt_preview": messages[-1]["content"],
                "max_tokens": req_output_len if req_output_len is not None else max_tokens,
                "input_len": actual_input_len,
                "output_len": req_output_len,
                "fixed_output": req_output_len is not None,
            }
        )

    print(
        f"  Consumed {consumed_prompts} WildChat prompts while assembling "
        f"{num_requests} "
        f"{'fixed-output' if output_len is not None else 'natural-output'} requests",
        flush=True,
    )
    return requests


# ── HTTP client ─────────────────────────────────────────────────────────


async def send_request(
    session: aiohttp.ClientSession,
    base_url: str,
    request: dict,
) -> RequestMetrics:
    metrics = RequestMetrics(
        input_len=request["input_len"],
        target_output_len=request["output_len"],
        request_index=request["request_index"],
        prompt_preview=clip_text(request["prompt_preview"], 240),
    )
    payload = {
        "model": "default",
        "messages": request["messages"],
        "max_tokens": request["max_tokens"],
        "stream": True,
    }
    if request["fixed_output"]:
        payload["ignore_eos"] = True

    metrics.start_time = time.perf_counter()
    received_usage = False
    output_parts: list[str] = []
    try:
        async with session.post(
            f"{base_url}/v1/chat/completions", json=payload,
        ) as resp:
            if resp.status != 200:
                body = " ".join((await resp.text()).split())
                detail = f": {body[:500]}" if body else ""
                metrics.error = f"HTTP {resp.status}{detail}"
                metrics.end_time = time.perf_counter()
                return metrics

            async for line in resp.content:
                decoded = line.decode("utf-8").strip()
                if not decoded.startswith("data: "):
                    continue
                data_str = decoded[len("data: "):]
                if data_str == "[DONE]":
                    break
                try:
                    data = json.loads(data_str)
                except json.JSONDecodeError as exc:
                    metrics.error = f"Malformed SSE JSON: {exc.msg}"
                    break
                if "error" in data:
                    error = data["error"]
                    message = (
                        error.get("message") if isinstance(error, dict) else error
                    )
                    metrics.error = f"SSE server error: {message}"
                    break
                try:
                    choice = data["choices"][0]
                except (KeyError, IndexError, TypeError):
                    metrics.error = "Malformed SSE payload: missing choices[0]"
                    break
                finish_reason = choice.get("finish_reason")
                if finish_reason is not None:
                    metrics.finish_reason = str(finish_reason)
                if request.get("capture_output"):
                    content = choice.get("delta", {}).get("content")
                    if content and sum(len(part) for part in output_parts) < 800:
                        output_parts.append(content)
                # A streamed item represents one sampled id today, but text is
                # not a token counter: EOS/special ids can decode to "".
                if choice.get("finish_reason") is None and metrics.first_token_time is None:
                    metrics.first_token_time = time.perf_counter()
                usage = data.get("usage")
                if usage is not None:
                    completion_tokens = usage.get("completion_tokens")
                    if not isinstance(completion_tokens, int) or completion_tokens < 0:
                        metrics.error = "Server returned invalid usage.completion_tokens"
                    else:
                        metrics.num_output_tokens = completion_tokens
                        received_usage = True

    except Exception as exc:
        detail = str(exc) or type(exc).__name__
        metrics.error = f"{type(exc).__name__}: {detail}"

    metrics.end_time = time.perf_counter()
    metrics.output_preview = clip_text("".join(output_parts), 800)
    if metrics.error is None and not received_usage:
        metrics.error = "Server did not return usage.completion_tokens"
    return metrics


async def run_at_concurrency(
    base_url: str,
    requests: list[dict],
    concurrency: int,
) -> list[RequestMetrics]:
    """Run all requests with fixed concurrency using a worker pool."""
    results: list[RequestMetrics] = []
    queue: asyncio.Queue = asyncio.Queue()
    for r in requests:
        await queue.put(r)

    async def worker(session: aiohttp.ClientSession):
        while True:
            try:
                req = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            m = await send_request(session, base_url, req)
            results.append(m)

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=300, sock_read=120),
    ) as session:
        workers = [asyncio.create_task(worker(session)) for _ in range(concurrency)]
        await asyncio.gather(*workers)

    return results


# ── Reporting ───────────────────────────────────────────────────────────


def pct(arr, p):
    return float(np.percentile(arr, p) * 1000) if len(arr) > 0 else float("nan")


def mean_ms(arr):
    return float(np.mean(arr) * 1000) if len(arr) > 0 else float("nan")


def summarize_concurrency(results: list[RequestMetrics]) -> dict:
    """Build the machine-readable equivalent of one terminal summary row."""
    ok = [result for result in results if result.error is None]
    ttfts = np.array([result.ttft for result in ok if result.ttft is not None])
    completions = np.array(
        [
            result.completion_latency
            for result in ok
            if result.completion_latency is not None
        ]
    )
    tpots = np.array([result.tpot for result in ok if result.tpot is not None])
    total_out = sum(result.num_output_tokens for result in ok)
    if ok:
        total_time = max(result.end_time for result in ok) - min(
            result.start_time for result in ok
        )
    else:
        total_time = 0.0
    error_counts: dict[str, int] = {}
    for result in results:
        if result.error is not None:
            error_counts[result.error] = error_counts.get(result.error, 0) + 1
    return {
        "requests": len(results),
        "successes": len(ok),
        "errors": error_counts,
        "total_output_tokens": total_out,
        "wall_time_seconds": total_time,
        "generation_tokens_per_second": total_out / total_time
        if total_time > 0
        else 0.0,
        "ttft_ms": {"p50": pct(ttfts, 50), "p99": pct(ttfts, 99)},
        "completion_ms": {
            "p50": pct(completions, 50),
            "p99": pct(completions, 99),
        },
        "tpot_ms": {"p50": pct(tpots, 50), "p99": pct(tpots, 99)},
    }


def serialize_request(result: RequestMetrics) -> dict:
    """Store durations and counters; raw perf-counter epochs are not portable."""
    payload = asdict(result)
    payload.pop("start_time", None)
    payload.pop("first_token_time", None)
    payload.pop("end_time", None)
    payload.update(
        {
            "ttft_seconds": result.ttft,
            "completion_seconds": result.completion_latency,
            "tpot_seconds": result.tpot,
        }
    )
    return payload


def build_json_report(args, all_results: dict[int, list[RequestMetrics]]) -> dict:
    """Serialize one benchmark invocation without changing terminal reporting."""
    return {
        "schema_version": 1,
        "benchmark": "serving",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "parameters": result_parameters(args),
        "results": {
            str(concurrency): {
                "summary": summarize_concurrency(results),
                "requests": [serialize_request(result) for result in results],
            }
            for concurrency, results in all_results.items()
        },
    }


def result_parameters(args) -> dict:
    """Return the parameters recorded in and used to name a serving result."""
    return {
        "base_url": args.base_url,
        "model": args.model,
        "num_requests": args.num_requests,
        "input_len": args.input_len,
        "output_len": args.output_len,
        "max_tokens": args.max_tokens if args.output_len is None else None,
        "input_len_min_ratio": args.input_len_min_ratio,
        "concurrencies": args.concurrencies,
        "prompt_data_dir": str(args.prompt_data_dir),
        "sampling_config": args.sampling_config,
        "engine_config": args.engine_config,
        "scheduler_config": args.scheduler_config,
        "seed": args.seed,
    }


def print_single_result(conc, ok, total_time, ttfts, completions, tpots, total_out):
    gen_tps = total_out / total_time if total_time > 0 else 0
    print(
        f"  conc={conc:<3}  "
        f"TTFT p50={pct(ttfts,50):>7.0f}ms  p99={pct(ttfts,99):>7.0f}ms  "
        f"Compl p50={pct(completions,50):>7.0f}ms  p99={pct(completions,99):>7.0f}ms  "
        f"GenTok/s={gen_tps:>7.0f}  "
        f"ok={ok}",
        flush=True,
    )


def print_summary_table(all_results: dict[int, list[RequestMetrics]]):
    print(f"\n{'=' * 100}")
    print(
        f"{'Conc':>5}  {'TTFT_p50':>9}  {'TTFT_p99':>9}  "
        f"{'Compl_p50':>9}  {'Compl_p99':>9}  "
        f"{'TPOT_p50':>9}  {'TPOT_p99':>9}  "
        f"{'GenTok/s':>9}  {'OK':>4}"
    )
    print(" " * 7 + "(ms)" + " " * 7 + "(ms)" + " " * 8 + "(ms)" + " " * 8 + "(ms)" + " " * 8 + "(ms)" + " " * 8 + "(ms)")
    print(f"{'-' * 100}")

    for conc in sorted(all_results.keys()):
        results = all_results[conc]
        ok = [r for r in results if r.error is None]
        errors = Counter(r.error for r in results if r.error is not None)
        if not ok:
            print(f"{conc:>5}  ALL FAILED")
            print(
                "       Errors: "
                + "; ".join(
                    f"{count}x {message}"
                    for message, count in errors.most_common()
                )
            )
            continue

        ttfts = np.array([r.ttft for r in ok if r.ttft is not None])
        completions = np.array([r.completion_latency for r in ok if r.completion_latency is not None])
        tpots = np.array([r.tpot for r in ok if r.tpot is not None])
        total_out = sum(r.num_output_tokens for r in ok)
        total_time = max(r.end_time for r in ok) - min(r.start_time for r in ok)
        gen_tps = total_out / total_time if total_time > 0 else 0

        print(
            f"{conc:>5}  "
            f"{pct(ttfts,50):>9.0f}  {pct(ttfts,99):>9.0f}  "
            f"{pct(completions,50):>9.0f}  {pct(completions,99):>9.0f}  "
            f"{pct(tpots,50):>9.1f}  {pct(tpots,99):>9.1f}  "
            f"{gen_tps:>9.0f}  {len(ok):>4}"
        )
        if errors:
            print(
                "       Errors: "
                + "; ".join(
                    f"{count}x {message}"
                    for message, count in errors.most_common()
                )
            )

    print(f"{'=' * 100}")


# ── Main ────────────────────────────────────────────────────────────────


async def async_main(args, requests_pool, concurrencies):
    base_url = args.base_url
    all_results: dict[int, list[RequestMetrics]] = {}

    for conc in concurrencies:
        # Use a fresh copy of requests each time
        reqs = [dict(request) for request in requests_pool[:args.num_requests]]
        if conc == max(concurrencies):
            capture_indices = set(
                evenly_spaced_indices(len(reqs), args.show_samples)
            )
            for request in reqs:
                #flag to show if this req is one of the evenly spaced samples to capture output for
                request["capture_output"] = (
                    request["request_index"] in capture_indices
                )
        print(f"\n  Running concurrency={conc} ({len(reqs)} requests)...", flush=True)

        t0 = time.perf_counter()
        results = await run_at_concurrency(base_url, reqs, conc)
        total_time = time.perf_counter() - t0

        all_results[conc] = results

        ok = [r for r in results if r.error is None]
        ttfts = np.array([r.ttft for r in ok if r.ttft is not None])
        completions = np.array([r.completion_latency for r in ok if r.completion_latency is not None])
        tpots = np.array([r.tpot for r in ok if r.tpot is not None])
        total_out = sum(r.num_output_tokens for r in ok)

        print_single_result(conc, len(ok), total_time, ttfts, completions, tpots, total_out)

    print_summary_table(all_results)
    stressed_results = sorted(
        #max concurrency has a better chance of produducing outputs like:
        #empty responses
        #chunked responses
        #server error
        #unknown finish reason
        all_results[max(concurrencies)], key=lambda result: result.request_index
        #sort by req index:req finish seq might shuffle
    )
    captured = [
        result for result in stressed_results
        if result.request_index in set(
            evenly_spaced_indices(len(stressed_results), args.show_samples)
        )
    ]
    # Example terminal output:
    #   Diagnostic output samples (3):
    #
    #   [1] request=0 concurrency=32
    #       completion_tokens=256 finish_reason='length'
    #       error=None
    #       Prompt: The user prompt ...
    #       Output: The model response ...
        # [2] request=50 concurrency=32
        # completion_tokens=0 finish_reason=None
        # error='HTTP 500: Internal Server Error'
        # Prompt: ...
        # Output: <empty>
    # Samples come from evenly spaced requests at the highest tested concurrency.
    print_diagnostic_samples(
        [
            DiagnosticSample(
                label=f"request={result.request_index} concurrency={max(concurrencies)}",
                prompt=result.prompt_preview,
                output=result.output_preview,
                details=(
                    f"completion_tokens={result.num_output_tokens} "
                    f"finish_reason={result.finish_reason!r}",
                    f"error={result.error!r}",
                ),
            )
            for result in captured[: args.show_samples]
        ]
    )
    return all_results


def main():
    p = argparse.ArgumentParser(description="Serving benchmark (throughput + latency)")
    p.add_argument("--base-url", type=str, default="http://localhost:8000")
    p.add_argument("--model", type=str, default=None,
                   help="HuggingFace model id (for tokenizer). Auto-detected from server if not set.")
    p.add_argument("--num-requests", type=positive_int, default=100)
    p.add_argument("--input-len", type=positive_int, default=512,
                   help="Target input length in tokens")
    output_group = p.add_mutually_exclusive_group()
    output_group.add_argument(
        "--output-len", type=positive_int, default=None,
        help="Fixed sampled output length; enables benchmark-only ignore_eos",
    )
    output_group.add_argument(
        "--max-tokens", type=positive_int, default=256,
        help="Natural-mode output cap; EOS may end a request earlier (default: 256)",
    )
    p.add_argument(
        "--input-len-min-ratio", type=unit_interval, default=1.0,
        help="Shortest input / --input-len: 1.0=fixed; 0.5=random [50%%,100%%]; 0.0=random [template overhead,100%%]",
    )
    p.add_argument(
        "--concurrencies",
        type=positive_int_csv,
        default="1,2,4,8,16,32",
        help="Comma-separated concurrency levels swept sequentially against the same server; "
        "use one level per fresh-server prefix-cache trial",
    )
    p.add_argument(
        "--prompt-data-dir",
        type=Path,
        default=DEFAULT_PROMPT_DATA_DIR,
        help="Directory containing local WildChat Parquet files",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--show-samples",
        type=non_negative_int,
        default=3,
        help="Print up to N bounded response previews after timing (0 disables)",
    )
    args = p.parse_args()
    concurrencies = args.concurrencies
    random.seed(args.seed)

    # Read server-owned metadata even when the tokenizer path is supplied locally.
    try:
        server_model = fetch_server_model_metadata(args.base_url)
    except RuntimeError:
        if args.model is None:
            print(
                "  ERROR: Could not read server metadata. Use --model to specify "
                "the tokenizer path.",
                flush=True,
            )
            sys.exit(1)
        server_model = {}

    model_id = args.model or server_model.get("id")
    if model_id is None:
        print("  ERROR: Could not determine the model tokenizer path.", flush=True)
        sys.exit(1)

    args.model = model_id
    args.sampling_config = server_model.get("sampling_config")
    args.engine_config = server_model.get("engine_config")
    args.scheduler_config = server_model.get("scheduler_config")

    try:
        validate_result_filename("serving", result_parameters(args))
    except ValueError as exc:
        p.error(str(exc))

    print(f"\n{'=' * 60}")
    print(f"  Serving Benchmark")
    print(f"  Server       : {args.base_url}")
    print(f"  Model        : {model_id}")
    print(f"  Requests     : {args.num_requests}")
    print(f"  Input len    : {args.input_len}")
    if args.output_len is not None:
        print(f"  Output mode  : fixed ({args.output_len} sampled tokens; ignore_eos=true)")
    else:
        print(f"  Output mode  : natural (max_tokens={args.max_tokens}; EOS enabled)")
    configured_min_input_len = int(args.input_len * args.input_len_min_ratio)
    print(f"  Input min    : {configured_min_input_len} tokens")
    print(f"  Concurrencies: {concurrencies}")
    print(
        "  Sampling     : "
        + (
            json.dumps(args.sampling_config, sort_keys=True)
            if args.sampling_config is not None
            else "unknown (server did not expose sampling_config)"
        )
    )
    print(
        "  Engine       : "
        + (
            json.dumps(args.engine_config, sort_keys=True)
            if args.engine_config is not None
            else "unknown (server did not expose engine_config)"
        )
    )
    print(
        "  Scheduler    : "
        + (
            json.dumps(args.scheduler_config, sort_keys=True)
            if args.scheduler_config is not None
            else "unknown (server did not expose scheduler_config)"
        )
    )
    print(f"  Prompt data  : {args.prompt_data_dir}")
    print(f"{'=' * 60}")

    # Load tokenizer
    print("\n  Loading tokenizer...", flush=True)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    # Load prompts from local WildChat Parquet files only.
    prompts = iter_local_prompts(args.prompt_data_dir)

    # Prepare requests with controlled lengths
    print(f"  Preparing {args.num_requests} requests...", flush=True)
    requests_pool = prepare_requests(
        prompts, tokenizer, args.num_requests,
        args.input_len, args.output_len, args.max_tokens, args.input_len_min_ratio,
    )
    actual_in = [r["input_len"] for r in requests_pool]
    actual_out = [r["output_len"] for r in requests_pool if r["output_len"] is not None]
    output_summary = (
        f"  Output targets: min={min(actual_out)}, max={max(actual_out)}, mean={sum(actual_out)/len(actual_out):.0f}"
        if actual_out else "  Output targets: natural EOS (actual lengths reported by server usage)"
    )
    print(
        f"  Input lengths:  min={min(actual_in)}, max={max(actual_in)}, mean={sum(actual_in)/len(actual_in):.0f}\n"
        + output_summary,
        flush=True,
    )
    del tokenizer

    all_results = asyncio.run(async_main(args, requests_pool, concurrencies))
    result_path = write_benchmark_result(build_json_report(args, all_results))
    announce_result(result_path)


if __name__ == "__main__":
    main()
