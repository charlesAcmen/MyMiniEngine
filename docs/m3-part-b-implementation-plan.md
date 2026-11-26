# M3 Part B implementation plan

## Decisions

- Keep the FlashAttention-compatible `page_size=256`. Make the synthetic
  multiturn system prompt long enough to publish at least one complete page.
- Precompute every `(session_id, turn)` question before starting async workers.
  A fixed seed must produce the same question matrix at every concurrency.
- Run cache-on/cache-off with the same replayable conversation history. Output
  differences are diagnostics, not an automatic performance-trial failure.
- Run one excluded warm-up and three measured trials per configuration. Start
  a fresh server for every trial and invoke `bench_serving` with one concurrency
  at a time so earlier concurrency levels cannot warm later ones.

## Cache ownership transition

1. A waiting request may pin and borrow page-aligned prefix pages from the
   radix cache. The remaining prefill pages are request-private.
2. A failed prefill publishes nothing and returns only its private pages.
3. After the complete prompt prefill and sampling transaction succeeds, publish
   every complete prompt page immediately. The active request pins that cache
   path while it continues decoding; its non-aligned tail remains private.
4. At request completion, extend the cached path with complete pages formed by
   committed generation tokens, release the private tail, then unpin.

The M2 cache-disabled packed-prefill path remains unchanged and documented.

## Correctness gates

- Prove early publication with a scheduler test: request A remains decode-ready
  while a later request B already borrows A's published prompt page and runs
  suffix-prefill. Cover partial pages, failures, duplicate publication, locks,
  eviction safety, and free-list accounting.
- Test tokenizer round-trips with local Qwen3 text covering whitespace,
  newlines, Chinese/English text, emoji, byte fallback, and generated samples.
  Special tokens are checked separately because visible decoding intentionally
  removes them.
- Test the stronger multiturn invariant directly. If `P0` is the previous
  prompt, `O0` its generated tokens, and `k = kv_seq_len - len(P0)`, the next
  prompt must begin with `P0 + O0[:k]`. On failure, report the first differing
  token and surrounding IDs/text. End-to-end cache-hit tokens must equal the
  page-aligned common-prefix length.
- Preserve the existing CUDA suffix-prefill logits parity test and add mixed
  hit/miss, exact-page, partial-tail, and transaction-failure coverage.

## Verification

- Run focused CPU unit tests and Python compilation while implementing.
- Run the existing CUDA suffix-prefill parity test when CUDA/FlashAttention is
  available.

## Experiment execution

Completed on the local RTX 3060 with Qwen3-0.6B. The fixed shared-prefix
target, prefix-length sweep, fixed-history multi-turn A/B, and fresh-server
default-serving regression at concurrency 1/4/16 each use one excluded warm-up
and three measured runs per configuration. Results, limitations, commands, and
artifact locations are recorded in
[`m3-part-b-local-results-2026-11-24.md`](m3-part-b-local-results-2026-11-24.md).
