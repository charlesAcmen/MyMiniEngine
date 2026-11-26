# M3 bonus retraction: local RTX 3060 results

## Outcome

The implementation meets the milestone's retraction target on the local RTX
3060. With the same model, prompts, seed, concurrency, and fixed output length,
the baseline produced an explicit decode-time KV-pool failure and completed
only 1/16 requests. Retraction completed 16/16 requests.

This work used the allowed maximum of two experiment configurations. The first
configuration was a failed workload-selection attempt; the second was the
successful same-workload A/B comparison. Unit tests and the capacity probe are
correctness/feasibility gates, not additional performance experiments.

## Implementation

- `KVPoolExhaustedError` distinguishes fixed-pool capacity pressure from CUDA,
  model, and sampling failures. Only this exception is recoverable.
- The victim maximizes remaining generation tokens, with youngest arrival as
  the tie-breaker.
- The victim's committed complete pages are published to the radix cache,
  private pages are freed, and borrowed pages are unpinned.
- Already streamed output is folded into the replay prompt. Re-prefill samples
  only the next output token, so the client never receives a duplicate token.
- A retracted request waits for the surviving active set to drain. This avoids
  immediately consuming the reclaimed pages and reproducing the same failure.
- A lone over-capacity request is not retracted because replay cannot increase
  the pool's capacity.
- Paged mode enables retraction by default. `--disable-retraction` provides the
  reproducible baseline.

## Hardware and fixed configuration

- GPU: NVIDIA GeForce RTX 3060 12 GiB
- Model: `models/Qwen3-0.6B`, bfloat16
- Page size: 256 tokens
- `mem_fraction_static`: 0.75
- Pool: 288 total pages, 287 usable pages, 8.46 GB
- Radix cache: enabled on both sides
- `max_running`: 16
- Benchmark: 16 requests, concurrency 16, seed 42, fixed 2-token output,
  `ignore_eos=true`

## Experiment 1: workload selection missed the pressure point

`input_len=4352` uses 17 pages per prompt. Request arrivals split into one
request followed by a 15-request prefill. The first request released its pages
before the second batch, so 15 prompts occupied only 255 pages and left 32 free
pages. The baseline therefore completed 16/16 and did not trigger the target.
No retraction-side run was made for this configuration.

Artifacts are in `outputs/m3-retraction-2026-11-25-experiment-1/`.

## Experiment 2: target A/B

`input_len=5120` uses 20 pages per prompt. After the first isolated request,
capacity admission accepted 14 prompts: 14 x 20 = 280 pages, leaving 7. Their
first decode crossed a page boundary and required 14 pages, so the baseline was
guaranteed to exhaust the pool during decode.

Baseline server:

```bash
python -m miniengine --model models/Qwen3-0.6B --mode paged \
  --host 127.0.0.1 --port 8015 --page-size 256 \
  --mem-fraction-static 0.75 --max-running 16 --disable-retraction
```

Retraction server used the same command on port 8016 without
`--disable-retraction`.

Client command, with only the port changed between sides:

```bash
python -m benchmark.bench_serving \
  --base-url http://127.0.0.1:8015 \
  --model models/Qwen3-0.6B --num-requests 16 \
  --input-len 5120 --input-len-min-ratio 1.0 \
  --output-len 2 --concurrencies 16 --seed 42 --show-samples 2
```

| Result | Retraction off | Retraction on |
|---|---:|---:|
| Successful requests | 1/16 | 16/16 |
| Failed requests | 15/16 | 0/16 |
| Total output tokens | 2 | 32 |
| Wall time | 1.893 s before fail-stop | 26.143 s to full completion |
| TTFT p50 | 1825 ms, successful request only | 25637 ms |
| TTFT p99 | 1825 ms, successful request only | 26045 ms |
| TPOT p50 | 67.7 ms, successful request only | 48.2 ms |
| TPOT p99 | 67.7 ms, successful request only | 419.4 ms |

The baseline server and all 15 failed clients reported:

```text
KVPoolExhaustedError: KV pool exhausted: requested 1, have 0 free pages
```

The recovery server recorded:

```text
Retracted request ... after KV pool exhausted: requested 1, have 0 free pages
(remaining_tokens=1, replay_tokens=5121, active_survivors=13)
Paged prefill: requests=2 prompt_tokens=10241
cache_hit_tokens=5120 query_tokens=5121
```

The final prefill line shows that the retracted request reused its 5120-token
committed prompt from the radix cache and recomputed only the pending emitted
token before continuing.

Complete client JSON and server/client logs are in
`outputs/m3-retraction-2026-11-25-experiment-2/`. The concise terminal evidence
for report screenshots is in `baseline-events.log` and
`retraction-events.log`.

## Verification

- `python -m unittest discover -s tests -v`: 125 tests passed, including CUDA
  decode parity and suffix-prefill parity.
- `python -m compileall -q miniengine benchmark tests`: passed.
- `git -c core.whitespace=cr-at-eol diff --check`: passed.
- The historical `scripts/check_part_b.sh` is not present in this checkout, so
  it was not reported as run.
