# MiniEngine

A minimal LLM serving engine for educational purposes, inspired by [mini-sglang](https://github.com/sgl-project/mini-sglang).

The engine serves an OpenAI-compatible API and is structured so that the **scheduler** is the primary optimization target across a series of assignments.

## Architecture

```
┌──────────┐     ┌─────────────┐     ┌───────────┐
│  Client   │────▶│  HTTP Server │────▶│ Scheduler  │
│ (curl/py) │◀────│  (FastAPI)   │◀────│  (Thread)  │
└──────────┘     └─────────────┘     └─────┬─────┘
                                           │
                                     ┌─────▼─────┐
                                     │   Engine   │
                                     │ (HF Model) │
                                     └───────────┘
```

| Module | File | Role |
|--------|------|------|
| **config** | `miniengine/config.py` | Immutable service sampling and execution policy. |
| **core** | `miniengine/core.py` | Runtime data structures: `Request`, `TokenOutput`. |
| **engine** | `miniengine/engine.py` | HuggingFace model wrapper — prefill, decode, tokenize |
| **sampler** | `miniengine/sampler.py` | Top-k / top-p / temperature / repetition-penalty sampling |
| **scheduler** | `miniengine/scheduler.py` | Request scheduling loop (**optimization target**) |
| **server** | `miniengine/server.py` | OpenAI-compatible FastAPI server with SSE streaming |

## Quick Start

```bash
# Install
pip install -e .

# Launch the local model (no Hugging Face cache or network access).
python -m miniengine --model models/Qwen3-0.6B --dtype bfloat16 --max-running 16 \
  --sampling-config configs/sampling-default.json

# Test with curl
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "models/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 64,
    "stream": true
  }'
```

## Benchmarks

Two benchmarks are provided. Both send requests to a **running** MiniEngine server.
```bash
# Preserved Milestone 1 baseline (dynamic contiguous KV).
python -m miniengine --model models/Qwen3-0.6B --mode batched --dtype bfloat16

# Milestone 2 Part B (pre-allocated paged KV + packed prefill).
python -m miniengine --model models/Qwen3-0.6B --mode paged \
  --dtype bfloat16 --page-size 256 \
  --sampling-config configs/sampling-greedy.json

# Milestone 2 Part C (compiled decode tensor regions).
python -m miniengine --model models/Qwen3-0.6B --mode paged \
  --dtype bfloat16 --page-size 256 --mem-fraction-static 0.60 \
  --sampling-config configs/sampling-greedy.json --torch-compile

# Part C extra credit (manual CUDA graph buckets; sampling stays outside).
python -m miniengine --model models/Qwen3-0.6B --mode paged \
  --dtype bfloat16 --page-size 256 --mem-fraction-static 0.60 \
  --sampling-config configs/sampling-greedy.json \
  --torch-compile --cuda-graph \
  --cuda-graph-batch-sizes 1,2,4,8,16,32
```

Sampling is one immutable server-wide policy loaded at startup. Requests may
omit `temperature`, `top_p`, `top_k`, and `repetition_penalty`, or repeat the
configured values for client compatibility; conflicting overrides return a
4xx response. Restart the server with a different JSON file to change policy.

`--page-size` is the number of **tokens** stored by one physical KV-cache
page (default: 256).  It is a server-startup setting: the benchmark programs
only send HTTP requests to an already-running server, so changing page size
means restarting that server with the desired flag.  `--mem-fraction-static`
(default: `0.80`) bounds model weights plus the fixed pre-allocated KV pool as
a fraction of total GPU memory.

The installed FlashAttention paged-KV kernels require `--page-size` to be
divisible by 256. Radix prefix caching is enabled by default in paged mode;
use `--disable-radix-cache` for the preserved M2 comparison path. Runtime
ownership and hit counters are exposed at `GET /cache_stats`. Decode-time KV
retraction is also enabled by default in paged mode. It recomputes a selected
active request after pool exhaustion; use `--disable-retraction` to reproduce
the fail-stop baseline.

### Serving Benchmark (`bench_serving.py`)

Measures throughput and latency under varying concurrency. Prompts are read
only from the local WildChat Parquet files in data/WildChat-1M/data/ and are
truncated/padded to the target input length. The serving benchmark has no
online dataset fallback.

```bash
python -m benchmark.bench_serving --model models/Qwen3-0.6B \
  --input-len 512 --output-len 256 --num-requests 50 \
  --input-len-min-ratio 1.0 --concurrencies 1,4,8,16
```

**Key flags:**

| Flag | Default | Description |
|------|---------|-------------|
| `--input-len` | 512 | Target input length (tokens);|
| `--output-len` | unset | Fixed sampled output length. Enables benchmark-only `ignore_eos`, so every request performs exactly this many decode steps. Mutually exclusive with `--max-tokens`. |
| `--max-tokens` | 256 | Natural-mode output cap. The server stops earlier at EOS; use this to observe a production-like output-length distribution. |
| `--input-len-min-ratio` | 1.0 | Shortest input as a fraction of `--input-len`: `1.0` = fixed input length; `0.5` = uniform from `[50%, 100%]`; `0.0` = uniform from chat-template overhead to 100%. It never changes an explicit `--output-len`. |
| `--concurrencies` | 1,2,4,8,16,32 | Concurrency levels to sweep |
| `--num-requests` | 100 | Total requests per concurrency level |

**Reports per concurrency level:** TTFT p50/p99, completion latency p50/p99, TPOT p50/p99, generation throughput (tok/s). Completion-token metrics come from the server's final `usage.completion_tokens`, not decoded text chunks.

The comma-separated concurrency sweep reuses one server process. That is useful
for ordinary serving curves, but earlier levels may warm the radix cache. For a
Part-B cache-on/off comparison, pass one concurrency at a time or use the
fresh-server trial runner below.

### Prefix-cache benchmark (`bench_cache.py`)

The multiturn workload precomputes every `(session_id, turn)` question before
starting async workers. Its default synthetic system prompt is long enough to
publish at least one complete 256-token page with the local Qwen3 tokenizer.

Generate one canonical history fixture against a greedy cache-disabled server:

```bash
python -m benchmark.bench_cache --workload multiturn \
  --num-sessions 16 --turns-per-session 5 --concurrency 4 \
  --multiturn-fixture-out outputs/m3-part-b/multiturn-fixture.json
```

Then run one excluded warm-up and three measured cache-on/cache-off trials. The
runner restarts the server for every mode/trial and accepts exactly one
concurrency, preventing both cross-concurrency and cross-trial cache warming:

```bash
python -m benchmark.run_cache_trials \
  --model models/Qwen3-0.6B --workload multiturn --concurrency 4 \
  --fixture outputs/m3-part-b/multiturn-fixture.json \
  --output-dir outputs/m3-part-b/c4
```

Run the same command separately for concurrency 1 and 16. Each output directory
contains the excluded warm-up logs, three measured JSON artifacts per mode, and
a `summary.json` containing measured-run medians.

### Accuracy Benchmark (`bench_accuracy.py`)

Evaluates model correctness on MMLU (multiple choice) or GSM8K (math).

```bash
# MMLU — 200 questions, fast (short outputs)
python -m benchmark.bench_accuracy --dataset mmlu --num-samples 200

# GSM8K — 100 math word problems
python -m benchmark.bench_accuracy --dataset gsm8k --num-samples 100

# Filter MMLU by subject
python -m benchmark.bench_accuracy --dataset mmlu --subjects abstract_algebra,anatomy
```
