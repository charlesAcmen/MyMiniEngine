# M3 Part B local acceptance results (2026-11-24)

## Scope and version boundary

These are local Qwen3-0.6B results from one RTX 3060. They are not combined
with any other GPU. Every configuration used one excluded warm-up followed by
three measured runs, and every run started a fresh server.

- GPU: NVIDIA GeForce RTX 3060, 12,288 MiB
- driver: 616.92
- model: `models/Qwen3-0.6B`, bfloat16
- page size: 256 tokens
- static memory fraction: 0.80
- Python: 3.14.4
- base commit: `822e6ffe9e6bdfee5648c60107b984e89aa24db0`
- uncommitted `miniengine/`, `benchmark/`, and `tests/` diff fingerprint:
  `9fb6168655a5bbb90e86302bab6ce74df78ea9c744c5c2233eb1743a672fb6d7`

The shared-prefix trials ran before the final historical-assistant tokenization
fix. That fix changes only multi-turn assistant-history assembly; it does not
affect the shared workload, which sends one user message per request. The
multi-turn and default-serving trials ran after the fix.

All raw JSON and server/client logs are under
`outputs/m3-partb-acceptance-rtx3060-2026-11-24/`.

## Method

- Cache A/B never shares a server process. Cache-off uses
  `--disable-radix-cache`.
- Concurrency 1, 4, and 16 default-serving trials are separate invocations;
  later concurrency levels cannot reuse an earlier level's cache.
- Multi-turn A/B replays one canonical fixture. Live output differences are
  counted for diagnostics, while every later prompt uses the same fixture
  assistant history in both modes.
- Reported values are medians of the three measured runs, not the warm-up.

## Shared-prefix fixed target

Configuration: 10 groups x 10 questions, approximately 2,000 shared-prefix
tokens, concurrency 4.

| Max output | Mode | Throughput (req/s) | TTFT p50 (ms) | TTFT p99 (ms) | Hit rate |
|---:|---|---:|---:|---:|---:|
| 16 | cache-on | 7.39 | 92.6 | 1161.6 | 83.8% |
| 16 | cache-off | 3.89 | 671.6 | 1656.2 | 0% |
| 8 | cache-on | 11.81 | 87.8 | 1130.7 | 83.8% |
| 8 | cache-off | 4.53 | 671.4 | 1579.5 | 0% |

At 16 output tokens, cache-on reaches 1.90x throughput and reduces TTFT p50 by
86.2%; this narrowly misses the strict 2x throughput target. The prefill-heavy
8-token follow-up reaches **2.61x throughput** and reduces TTFT p50 by
**86.9%**, satisfying both fixed-target requirements. Both configurations are
retained rather than reporting only the passing one.

## Shared-prefix length sweep

Configuration: 10 groups x 10 questions, concurrency 4, maximum output 8.
Speedup is cache-on throughput divided by cache-off throughput.

| Prefix tokens | Hit rate | Cache-on req/s | Cache-off req/s | Throughput speedup | TTFT p50 reduction |
|---:|---:|---:|---:|---:|---:|
| 200 | 0.0% | 13.77 | 13.83 | 1.00x | -2.1% |
| 500 | 71.1% | 14.40 | 10.16 | 1.42x | 60.2% |
| 2000 | 83.8% | 11.81 | 4.53 | 2.61x | 86.9% |
| 4000 | 84.3% | 7.98 | 2.39 | 3.34x | 94.9% |

The 200-token case is a useful negative control: it cannot publish a complete
256-token shared page, reports zero cache hits, and shows no speedup. Benefit
then increases monotonically with reusable prefix length.

## Multi-turn A/B

Both configurations use 8 sessions x 10 turns at concurrency 4. The short
configuration uses 12 system-prompt repeats (about 375 first-turn tokens) and
maximum output 16. The long configuration uses 48 repeats (about 1,419
first-turn tokens) and maximum output 8.

| Configuration | Mode | Throughput (req/s) | TTFT p50 (ms) | TTFT p99 (ms) | Hit rate |
|---|---|---:|---:|---:|---:|
| short | cache-on | 9.04 | 47.7 | 1074.0 | 67.4% |
| short | cache-off | 7.77 | 74.8 | 1019.5 | 0% |
| long | cache-on | 12.94 | 82.5 | 1268.7 | 82.3% |
| long | cache-off | 6.62 | 385.9 | 1316.2 | 0% |

The short case improves throughput by 16.4% and TTFT p50 by 36.2%, so it does
not meet the 50% target. The long-history case improves throughput by
**95.4%** and reduces TTFT p50 by **78.6%**, satisfying the target. TTFT p99
improves by only 3.6% because each session still has an uncached first turn;
the acceptance claim is specifically for aggregated TTFT p50.

Long-history cache-on per-turn median hit rates are:

| Turn | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Hit rate | 0.0% | 88.5% | 86.9% | 85.3% | 83.7% | 92.5% | 96.9% | 95.3% | 93.8% | 92.2% |

Cache-off is 0% on every turn. All measured trials completed 80/80 requests.

The canonical fixture keeps later prompts identical even when live generated
text differs. In the long run, cache-on differs from the fixture on 18-20 of
80 responses per trial; cache-off differs on 3-5. These are diagnostic output
differences, not history divergence: both modes replay the same fixture text
on subsequent turns.

## Default-serving regression

Configuration: 32 fixed-output requests, input target 512 tokens with a 0.5
minimum ratio, output 32 tokens, seed 42. Each concurrency and cache mode has
its own fresh-server 1+3 trial set.

| Conc | Metric | Cache-on | Cache-off | Cache-on delta |
|---:|---|---:|---:|---:|
| 1 | generation tok/s | 46.60 | 48.08 | -3.1% |
| 1 | TTFT p50 (ms) | 32.28 | 31.91 | +1.1% |
| 1 | TPOT p50 (ms) | 19.71 | 19.26 | +2.4% |
| 4 | generation tok/s | 142.10 | 143.39 | -0.9% |
| 4 | TTFT p50 (ms) | 122.82 | 124.72 | -1.5% |
| 4 | TPOT p50 (ms) | 21.30 | 21.28 | +0.1% |
| 16 | generation tok/s | 329.75 | 319.02 | +3.4% |
| 16 | TTFT p50 (ms) | 675.93 | 700.00 | -3.4% |
| 16 | TPOT p50 (ms) | 23.93 | 24.22 | -1.2% |

There is no systematic default-workload regression. Median deltas are within
3.4% for throughput, TTFT p50, and TPOT p50. The largest reported tail delta
is TPOT p99 at concurrency 1: cache-on is 7.9% higher (23.14 vs 21.45 ms).

## Integration failure found and fixed

The first real multi-turn fixture run failed on the second turn with
`Qwen3 chat template did not preserve assistant content`. Qwen3's template
strips leading newlines from historical assistant content and interprets a
literal `</think>` as reasoning markup. Rendering a corrected full string and
encoding it again was also insufficient because BPE could merge across the
prompt/output boundary and change the final committed prompt token.

`Engine.tokenize_messages()` now renders inert placeholders for historical
assistant messages and assembles token IDs in separate template/content
segments. This preserves the exact prior prompt and generated-token prefix.
The regression test covers both leading newlines and a literal `</think>`.

## Reproduction entry points

Shared and multi-turn isolated trials use:

```bash
python -m benchmark.run_cache_trials ...
```

Default-serving regression uses:

```bash
python -m benchmark.run_serving_trials \
  --model models/Qwen3-0.6B --concurrencies 1,4,16 \
  --output-dir outputs/m3-partb-acceptance-rtx3060-2026-11-24/serving-regression \
  --warmup-runs 1 --measured-runs 3 --num-requests 32 \
  --input-len 512 --output-len 32 --input-len-min-ratio 0.5 \
  --seed 42 --mem-fraction-static 0.80
```
