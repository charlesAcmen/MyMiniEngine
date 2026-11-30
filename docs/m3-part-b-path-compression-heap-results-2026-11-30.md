# M3 Part B Path-Compression and Heap-Eviction Results (2026-11-30)

## Scope

This checkpoint evaluates the prefix-cache implementation after two structural
changes:

1. unbranched page-aligned radix paths are stored as compressed multi-page
   edges, with page-boundary node splitting when a later prefix diverges; and
2. eviction performs one full-tree scan, heapifies the currently evictable
   leaves, and pushes newly exposed parents into that same local min-heap.

No serving, accuracy, or unrelated benchmark sweep was run.  The experiment is
bounded to the local RTX 3060 12 GB and the locally available Qwen3-0.6B model.

## Correctness validation

- Full CPU suite: 153 tests passed, 2 environment-gated tests skipped.
- Real-CUDA cache integration: 2 tests passed.
- Focused cache coverage includes compressed-edge creation, page-boundary
  splitting, shorter-prefix insertion, duplicate-page return, matching inside a
  compressed edge, split-time lock propagation, multi-page over-eviction,
  equal-timestamp heap ordering, one-scan deep-tree eviction, pool ownership,
  scheduler lifecycle, and same-admission-batch duplicate publication.

All new measured cache trials completed their expected request counts.  No new
trial log contained a traceback, server error, or `KV_CAPACITY_EXHAUSTED`.

## Experiment protocol

Both workloads used fresh-server cache-on/cache-off trials.  Every mode had one
excluded warm-up followed by three measured runs.  The server used paged mode,
BF16, page size 256, static-memory fraction 0.80, greedy sampling, and
concurrency 4.

### Shared-prefix workload

- 10 independent prefix groups
- 10 requests per group (100 requests per trial)
- approximately 2,000 shared-prefix tokens per group
- bare unique question tails
- maximum 8 generated tokens

Artifacts:
`outputs/m3-partb-path-compression-heap-2026-11-30/shared-p2000-c4-max8/`

### Fixed-fixture multiturn workload

- 8 independent sessions
- 10 sequential turns per session (80 requests per trial)
- system-prompt repeat count 48
- maximum 8 generated tokens
- canonical fixture reused from the 2026-11-24 acceptance run so cache-on and
  cache-off receive identical conversation histories

Artifacts:
`outputs/m3-partb-path-compression-heap-2026-11-30/multiturn-long-s8-t10-c4-r48-max8/`

## Measured medians

| Workload | Mode | Throughput (req/s) | TTFT p50 (ms) | TTFT p99 (ms) | Latency p50 (ms) | Latency p99 (ms) | Hit rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shared | cache on | 10.224 | 105.3 | 1230.8 | 274.8 | 1411.5 | 83.80% |
| Shared | cache off | 4.409 | 692.6 | 1728.2 | 859.2 | 1932.5 | 0% |
| Multiturn | cache on | 10.709 | 103.7 | 1498.3 | 307.6 | 1688.8 | 82.35% |
| Multiturn | cache off | 5.686 | 352.2 | 1426.9 | 667.7 | 1651.1 | 0% |

The cache-on/cache-off throughput ratios are approximately 2.32x for the shared
workload and 1.88x for the multiturn workload.  These ratios demonstrate current
end-to-end cache effectiveness; they do not isolate the CPU cost of path
compression or heap eviction from GPU model work.

## Comparison with the 2026-11-24 same-shape runs

The earlier same-shape medians were 11.811 versus 4.532 req/s for shared and
12.940 versus 6.621 req/s for multiturn.  The new medians are lower in both
cache-on and cache-off modes, so the cross-date difference cannot be attributed
solely to the radix changes.  This was not an A/B run of the old and new radix
implementations under one unchanged process/environment, and it is not evidence
of a path-compression speedup or regression by itself.

The heap implementation's algorithmic improvement is covered structurally by a
test that reclaims a deep tree with exactly one `_walk_nodes()` call.  The
end-to-end workloads did not record eviction duration or force a controlled
eviction storm, so no numerical eviction-latency claim is made here.

## Output-parity limitation

The shared workload reported zero fixture-output differences.  In measured
multiturn trials, cache-on differed from the canonical text on 19, 17, and 15 of
80 requests; cache-off differed on 3, 0, and 7.  The canonical history was still
used to construct every later prompt, so timing and cache-hit comparisons remain
input-comparable.  These diagnostic text differences are not explained by this
experiment and prevent an exact output-parity claim.
