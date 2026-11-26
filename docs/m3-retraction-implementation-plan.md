# M3 bonus retraction implementation plan

## Scope and invariants

- Recover only from `KVPoolExhaustedError` raised while reserving decode pages.
  CUDA OOM, model failures, and sampling failures remain fail-stop errors.
- Preserve lazy KV allocation. Do not reserve `max_new_tokens` pages at
  admission.
- Never duplicate streamed output. A retracted request is re-prefilled from
  its original prompt plus every token already emitted, then samples only the
  next token.
- Preserve radix-cache ownership: publish committed complete pages, release
  private pages, and unpin borrowed pages before requeueing the request.
- Do not retry a lone request whose sequence itself has exhausted the pool;
  retraction cannot create capacity in that case.

## Scheduling policy

On decode page exhaustion, retract one active victim with the largest
remaining generation budget. Break ties by choosing the youngest request.
This favors requests with more completed work while selecting work that is
relatively cheaper to recompute. Put the victim at the head of the waiting
queue; strict FCFS admission may keep it waiting while the surviving active
requests drain and release enough pages.

Expose `--disable-retraction` for a reproducible same-build baseline. Retraction
is enabled by default only in paged mode.

## Correctness gates

- Unit-test decode allocation failure without retraction.
- Unit-test successful completion of the identical constrained-pool workload
  with retraction, including no duplicate streamed tokens.
- Unit-test victim choice, resource release, replay-context construction,
  radix-cache pin release, and the single-request no-progress guard.
- Run the focused scheduler, paged-attention, cache-lifecycle, CLI/config, and
  server tests; then run the repository Part-B gate.

## Experiment budget

Static checks, unit tests, and a short GPU feasibility probe do not count as a
target experiment. Run at most two complete same-workload A/B experiments:

1. Baseline with `--disable-retraction`, requiring an explicit server-side
   `KV pool exhausted` and failed client requests; then default retraction on,
   requiring every request to complete.
2. Only if experiment 1 completes but misses the target, make one bounded
   policy/workload correction and repeat the same A/B pair once.

Record exact commands, GPU/model/configuration, client JSON, server logs,
retraction events, completion counts, and representative terminal screenshots.
