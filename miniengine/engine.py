"""
Model engine — wraps the bare-bone CausalLM for serving.

The engine is a "black box" that the scheduler calls into.  It handles:
  1. Model loading and GPU placement (via model.py + safetensors)
  2. Tokenization / detokenization (chat-template aware via AutoTokenizer)
  3. Prefill (prompt → first token + KV cache)
  4. Decode  (previous token + KV cache → next token + updated KV cache)
  5. Token sampling (delegated to sampler.py)

For tensor parallelism, the bare-bone nn.Linear layers in model.py can be
sharded directly: Q/K/V/gate/up column-wise, O/down row-wise, with an
all-reduce after the row-parallel matmul.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from miniengine.chat_tokenization import (
    IncrementalDecoder,
    create_incremental_decoder,
    decode_token_ids,
    tokenize_chat_messages,
)
from miniengine.compilation import build_paged_decode_ops
from miniengine.config import EngineConfig, SamplingConfig
from miniengine.core import Request, RequestTooLargeError
from miniengine.cuda_graph import CudaGraphRunner
from miniengine.kv_memory_pool import KVMemoryPool
from miniengine.model import (
    CausalLM,
    ModelConfig,
    PagedAttentionOps,
    load_weights,
    require_local_model_dir,
)
from miniengine.paged_attention import (
    PrefillSuffix,
    allocate_prefill_suffix_pages,
    allocate_prefill_pages,
    build_packed_prefill_suffix,
    build_packed_prefill,
    build_paged_decode,
    commit_decode_batch,
    commit_prefill,
    commit_prefill_suffixes,
    release_request_pages,
    require_flash_attention,
    rollback_prefill_suffix_pages,
)
from miniengine.radix_cache import MatchResult, RadixCache
from miniengine.sampler import sample_batch, sample_token

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PagedPrefillAdmission:
    """Opaque Engine-owned state for one capacity-approved paged prefill."""

    _request: Request
    _reserved_private_pages: int
    _suffix: PrefillSuffix | None = None
    _match: MatchResult | None = None


@dataclass(frozen=True)
class PrefixCacheStats:
    """Stable observability snapshot without exposing cache or pool objects."""

    total_lookups: int
    total_query_tokens: int
    total_hit_tokens: int
    hit_rate: float
    total_inserted_pages: int
    total_evicted_pages: int
    cached_pages: int
    evictable_pages: int
    free_pages: int
    usable_pages: int


class Engine:
    """Model-serving wrapper for prefill, decode, and sampling."""

    def __init__(
        self,
        model_path: str,
        engine_config: EngineConfig = EngineConfig(),
        sampling_config: SamplingConfig = SamplingConfig(),
    ):
        self.config = engine_config
        self.device = engine_config.device
        self.dtype = getattr(torch, engine_config.dtype)
        self.mode = engine_config.mode
        self.sampling_config = sampling_config
        local_model_path = require_local_model_dir(model_path)

        # ── Tokenizer files are read from the same local checkpoint. ────
        logger.info("Loading tokenizer from %s …", local_model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(local_model_path), trust_remote_code=True, local_files_only=True
        )

        # ── Model (bare-bone PyTorch, loaded from safetensors) ──────────
        logger.info("Loading model config from %s …", local_model_path)
        model_config = ModelConfig.from_pretrained(str(local_model_path))
        sampling_config.validate_vocab_size(model_config.vocab_size)
        logger.info(
            "Config: layers=%d, hidden=%d, heads=%d, kv_heads=%d, head_dim=%d, "
            "intermediate=%d, vocab=%d, tie_embed=%s",
            model_config.num_hidden_layers,
            model_config.hidden_size,
            model_config.num_attention_heads,
            model_config.num_key_value_heads,
            model_config.head_dim,
            model_config.intermediate_size,
            model_config.vocab_size,
            model_config.tie_word_embeddings,
        )

        self.model = CausalLM(model_config)
        load_weights(
            self.model,
            str(local_model_path),
            dtype=self.dtype,
            device=self.device,
        )
        self.model.eval()
        self.model.set_paged_decode_ops(build_paged_decode_ops(engine_config.compile))

        # The preserved M1 baseline must not reserve paged KV memory: doing so
        # would reduce its usable batch capacity and invalidate comparisons.
        # Paged mode owns both the fixed pool and the optional FA extension.
        self.kv_pool: KVMemoryPool | None = None
        self.paged_attention_ops: PagedAttentionOps | None = None
        self.cuda_graph_runner: CudaGraphRunner | None = None
        self.radix_cache: RadixCache | None = None
        if self.mode == "paged":
            # The Engine owns resources fixed by the model architecture, dtype,
            # and accelerator for the lifetime of this serving instance.
            self.kv_pool = self._create_kv_pool(
                config=model_config,
                page_size=engine_config.page_size,
                mem_fraction_static=engine_config.mem_fraction_static,
            )
            prefill_op, decode_op = require_flash_attention()
            self.paged_attention_ops = PagedAttentionOps(prefill_op, decode_op)
            self.model.set_paged_attention_ops(self.paged_attention_ops)
            if engine_config.radix_cache_enabled:
                self.radix_cache = RadixCache(self.kv_pool)
                self.kv_pool.set_page_reclaimer(self.radix_cache.evict)

        # Bind the serving strategy once at construction. Scheduler code calls
        if engine_config.cuda_graph.enabled:
            if self.kv_pool is None:
                raise RuntimeError("CUDA graph mode requires an initialized KV pool")
            self.cuda_graph_runner = CudaGraphRunner(
                model=self.model,
                kv_caches=self.kv_pool.kv_caches,
                batch_sizes=engine_config.cuda_graph.batch_sizes,
                page_size=engine_config.page_size,
                max_model_len=model_config.max_position_embeddings,
                device=self.device,
            )

        # Bind the serving strategy once at construction. Scheduler code calls
        # these stable interfaces without branching on the mode in its hot loop.
        # The named baseline and paged methods remain public for direct tests
        # and side-by-side learning comparisons.
        self.prefill_batch: Callable[[list[Request]], list[int]]
        self.decode_batch: Callable[[list[Request]], list[int]]
        self.release_request: Callable[[Request], None]
        self.finish_request: Callable[[Request], None]
        if self.mode == "paged":
            self.prefill_batch = self.paged_prefill
            self.decode_batch = self.paged_decode
            self.release_request = self._release_paged_request
            self.finish_request = self._finish_paged_request
        else:
            self.prefill_batch = self.batched_prefill
            self.decode_batch = self.batched_decode
            self.release_request = self._release_batched_request
            self.finish_request = self._release_batched_request

        # ── Stop tokens ─────────────────────────────────────────────────
        self.stop_token_ids: set[int] = set()
        if self.tokenizer.eos_token_id is not None:
            self.stop_token_ids.add(self.tokenizer.eos_token_id)
        for tok_name in ("eos_token", "pad_token"):
            tid = getattr(self.tokenizer, f"{tok_name}_id", None)
            if tid is not None:
                self.stop_token_ids.add(tid)
        for token_str in ("<|im_end|>", "<|endoftext|>", "<|end|>"):
            tid = self.tokenizer.convert_tokens_to_ids(token_str)
            if tid is not None and tid != self.tokenizer.unk_token_id:
                self.stop_token_ids.add(tid)

        logger.info(
            "Engine ready  —  vocab=%d, stop_ids=%s, params=%dM",
            len(self.tokenizer),
            self.stop_token_ids,
            sum(p.numel() for p in self.model.parameters()) // 1_000_000,
        )

    def _create_kv_pool(
        self,
        config: ModelConfig,
        page_size: int,
        mem_fraction_static: float,
    ) -> KVMemoryPool:
        """Pre-allocate this Engine's fixed accelerator KV capacity.

        ``mem_fraction_static`` bounds model weights plus this pool as a
        fraction of total device memory.  Runtime activations and temporary
        workspaces must fit in the remaining memory, so this pool never grows.
        """
        device = torch.device(self.device)
        try:
            # CUDA device properties are stable across NVIDIA GPU generations.
            total_bytes = torch.cuda.get_device_properties(device).total_memory
        except (AssertionError, RuntimeError) as exc:
            raise RuntimeError(
                f"cannot derive a KV pool budget for {device}: CUDA device properties "
                "are unavailable"
            ) from exc
        weight_bytes = sum(
            parameter.numel() * parameter.element_size()
            for parameter in self.model.parameters()
        )
        static_budget = int(total_bytes * mem_fraction_static)
        kv_budget = static_budget - weight_bytes
        if kv_budget <= 0:
            raise ValueError(
                "static-memory budget cannot hold the loaded model weights: "
                f"weights={weight_bytes} bytes, static_budget={static_budget} bytes; "
                "increase --mem-fraction-static"
            )

        logger.info(
            "Pre-allocating KV pool: static budget=%.2f GB, model weights=%.2f GB, "
            "KV budget=%.2f GB, page_size=%d tokens",
            static_budget / 1e9,
            weight_bytes / 1e9,
            kv_budget / 1e9,
            page_size,
        )
        return KVMemoryPool.from_budget(
            num_layers=config.num_hidden_layers,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            page_size=page_size,
            dtype=self.dtype,
            device=self.device,
            bytes_budget=kv_budget,
        )

    # ── Tokenization ────────────────────────────────────────────────────

    def tokenize_messages(self, messages: list[dict[str, str]]) -> list[int]:
        """Delegate chat-template policy to the tokenizer adapter module."""
        return tokenize_chat_messages(self.tokenizer, messages)

    def validate_request_capacity(
        self, request: Request, *, num_input_tokens: int | None = None
    ) -> None:
        """Reject input that cannot fit in an empty backend, including projected replay."""
        if self.mode != "paged":
            return
        if self.kv_pool is None:
            raise RuntimeError("paged engine requires an initialized KV pool")
        input_tokens = (
            request.num_input_tokens if num_input_tokens is None else num_input_tokens
        )
        required_pages = self.kv_pool.pages_needed(input_tokens)
        if required_pages > self.kv_pool.num_usable:
            raise RequestTooLargeError(required_pages, self.kv_pool.num_usable)

    def decode_tokens(self, token_ids: list[int]) -> str:
        """Decode one complete generated sequence into user-visible text."""
        return decode_token_ids(self.tokenizer, token_ids)
    
    def prefix_cache_stats(self) -> PrefixCacheStats | None:
            """Return a transport-neutral cache snapshot for observability."""
            if self.radix_cache is None:
                return None
            if self.kv_pool is None:
                raise RuntimeError("radix cache requires an initialized KV pool")
            metrics = self.radix_cache.metrics
            return PrefixCacheStats(
                total_lookups=metrics.total_lookups,
                total_query_tokens=metrics.total_query_tokens,
                total_hit_tokens=metrics.total_hit_tokens,
                hit_rate=metrics.hit_rate,
                total_inserted_pages=metrics.total_inserted_pages,
                total_evicted_pages=metrics.total_evicted_pages,
                cached_pages=self.radix_cache.num_cached_pages,
                evictable_pages=self.radix_cache.num_evictable_pages(),
                free_pages=self.kv_pool.num_free,
                usable_pages=self.kv_pool.num_usable,
            )
    
    def create_incremental_decoder(self) -> IncrementalDecoder:
        """Create request-local Unicode-safe decoding state for HTTP streaming."""
        return create_incremental_decoder(self.tokenizer)

    def try_prepare_paged_prefill(
        self,
        request: Request,
        prepared: list[PagedPrefillAdmission],
    ) -> PagedPrefillAdmission | None:
        """Prepare cache borrowing and report whether FCFS admission can fit.

        The returned object is deliberately opaque to Scheduler: Engine owns
        page arithmetic, reclaimability, prefix pins, and rollback semantics.
        """
        if self.mode != "paged" or self.kv_pool is None:
            raise RuntimeError("paged prefill admission requires paged mode")
        reserved_private_pages = sum(
            admission._reserved_private_pages for admission in prepared
        )

        if self.radix_cache is None:
            private_pages = self.kv_pool.pages_needed(request.num_input_tokens)
            if private_pages + reserved_private_pages > self.kv_pool.num_free:
                return None
            return PagedPrefillAdmission(request, private_pages)

        suffix, match = self.prepare_prefix_cache_match(request)
        # Example: the prompt needs 4 pages.
        # The cache hits and lends 2 pages.
        # private_pages = 4 - 2 = 2
        private_pages = (
            self.kv_pool.pages_needed(request.num_input_tokens)
            - request.cache_borrowed_pages
        )
        #evictable_pages = free pages + pages that can be evicted from radix cache
        reclaimable_pages = (
            self.kv_pool.num_free + self.radix_cache.num_evictable_pages()
        )
        if private_pages + reserved_private_pages > reclaimable_pages:
            #unpin,rollback req,do not free cache-owned pages
            self.rollback_prefix_cache_match(request)
            return None
        return PagedPrefillAdmission(
            _request=request,
            _reserved_private_pages=private_pages,
            _suffix=suffix,
            _match=match,
        )

    def execute_paged_prefill(
        self,
        admissions: list[PagedPrefillAdmission],
    ) -> list[int]:
        """Execute one admitted paged batch and own all cache rollback details."""
        if not admissions:
            return []
        requests = [admission._request for admission in admissions]

        if self.radix_cache is None:
            if any(
                admission._suffix is not None or admission._match is not None
                for admission in admissions
            ):
                raise RuntimeError("non-cache admission contains cache state")
            return self.prefill_batch(requests)

        if any(
            admission._suffix is None or admission._match is None
            for admission in admissions
        ):
            raise RuntimeError("cache admission is missing prepared state")

        committed = False
        try:
            for admission in admissions:
                self.record_prefix_cache_match(
                    admission._request,
                    admission._match,
                )
            suffix_tokens = self.paged_prefill_suffixes(
                [admission._suffix for admission in admissions]
            )
            committed = True
            for request in requests:
                #prompt pages to Radix Cache
                self.publish_prompt_prefix(request)
            #filter out None tokens, which means the request has not completed prefill
            token_ids = [
                token_id for token_id in suffix_tokens
                if token_id is not None
            ]
        except Exception:
            for request in requests:
                if committed:
                    #release private pages and unpin radix cache node, but do not free borrowed pages
                    self.release_request(request)
                    request.cache_hit_tokens = 0
                else:
                    #req only has cache pages in preparing stage
                    self.rollback_prefix_cache_match(request)
            raise

        prompt_tokens = sum(request.num_input_tokens for request in requests)
        hit_tokens = sum(request.cache_hit_tokens for request in requests)
        logger.info(
            "Paged prefill: requests=%d prompt_tokens=%d "
            "cache_hit_tokens=%d query_tokens=%d",
            len(requests),
            prompt_tokens,
            hit_tokens,
            prompt_tokens - hit_tokens,
        )
        return token_ids

    def prepare_retracted_request(self, request: Request) -> None:
        """Release committed state and fold emitted tokens into replay input."""
        if self.mode != "paged":
            raise RuntimeError("request retraction is supported only in paged mode")
        replay_output = request.output_ids[request.recomputed_output_tokens :]
        # Check before transferring pages or changing request state. This uses
        # the same hard capacity rule as normal admission, not a reservation
        # for the request's entire remaining generation budget.
        self.validate_request_capacity(
            request, num_input_tokens=request.num_input_tokens + len(replay_output)
        )
        self.finish_request(request)
        request.input_ids.extend(replay_output)
        request.recomputed_output_tokens = request.num_output_tokens
        request.retraction_count += 1
        request.cache_hit_tokens = 0

    def validate_decode_admission(self, request: Request) -> None:
        """Validate the compact-KV invariant once before batched decode.

        Scheduler admission calls this after prefill has created the request's
        KV cache and appended its first output token. Keeping these checks at
        that state transition avoids repeating Python validation on each
        subsequent decode step.
        """
        if not request.output_ids:
            raise ValueError("batched decode requires a previously generated token")

        expected_layers = len(self.model.model.layers)
        if request.kv_cache is None or len(request.kv_cache) != expected_layers:
            raise ValueError("request must own one initialized KV cache per model layer")

        model_parameter = next(self.model.parameters())
        model_device = model_parameter.device
        model_dtype = model_parameter.dtype
        first_key, first_value = request.kv_cache[0]
        if first_key.ndim != 4 or first_key.shape != first_value.shape:
            raise ValueError("each request must have matching rank-four K/V tensors")

        cache_len = first_key.shape[2]
        for key, value in request.kv_cache:
            if key.ndim != 4 or key.shape != value.shape or key.shape[0] != 1:
                raise ValueError(
                    "each request KV cache must be matching batch-size-one K/V"
                )
            if key.shape[2] != cache_len:
                raise ValueError("all KV layers for a request must share one cache length")
            if key.device != model_device or key.dtype != model_dtype:
                raise ValueError("KV cache device and dtype must match the model")

    # ── Forward passes ──────────────────────────────────────────────────

    @torch.inference_mode()
    def prefill(self, request: Request) -> int:
        """
        Run the prefill phase for one request.

        Processes the full prompt in a single forward pass, stores the
        resulting KV cache on the request, and samples the first output
        token.

        Returns:
            The first generated token id.
        """
        input_ids = torch.tensor(
            [request.input_ids], dtype=torch.long, device=self.device
        )
        seq_len = input_ids.shape[1]
        position_ids = torch.arange(seq_len, device=self.device).unsqueeze(0)

        # A 5-token prompt uses RoPE positions 0..4, so it needs 5 cached rows.
        logits, kv_caches = self.model(
            input_ids, position_ids, kv_caches=None, rope_cache_len=seq_len
        )
        request.kv_cache = kv_caches

        # Sample from the last position
        return sample_token(
            logits[:, -1, :], self.sampling_config, request.output_ids
        )

    def batched_prefill(self, requests: list[Request]) -> list[int]:
        """Preserve M1's per-request prefill behind the batch strategy API."""
        token_ids: list[int] = []
        for request in requests:
            token_ids.append(self.prefill(request))
            # self.validate_decode_admission(request)
        return token_ids

    @torch.inference_mode()
    def paged_prefill(self, requests: list[Request]) -> list[int]:
        """Run one packed, padding-free prefill batch through FlashAttention.

        Page ownership is assigned before the forward pass, but ``kv_seq_len``
        is committed only after all model layers have written K/V successfully.
        Any failure returns every page acquired by this batch.
        """
        if not requests:
            return []
        if self.paged_attention_ops is None or self.kv_pool is None:
            raise RuntimeError("paged_prefill requires Engine(mode='paged')")
        pool = self.kv_pool

        try:
            #allocate + build + forward + commit collectively constitute as a transaction
            # Page allocation and model writes become request-visible only
            # after every layer has completed successfully.
            allocate_prefill_pages(requests, pool)
            packed = build_packed_prefill(requests, pool)
            logits = self.model.forward_paged_prefill(
                packed.input_ids,
                packed.position_ids,
                pool.kv_caches,
                packed.slot_mapping,
                packed.cu_seqlens,
                packed.max_seqlen,
            )
            # The model already selected each packed segment's final hidden
            # state before the vocabulary projection, so logits is (B, V).
            token_ids = sample_batch(
                logits,
                self.sampling_config,
                [request.output_ids for request in requests],
            )
            commit_prefill(requests)
            return token_ids
        except Exception:
            for request in requests:
                release_request_pages(request, pool)
            raise

    def prepare_prefix_cache_match(self, request: Request) -> tuple[PrefillSuffix, MatchResult]:
        """Borrow and pin the longest safe page-aligned prompt prefix.

        At least one query token must remain because the radix cache stores KV,
        not the final hidden state or vocabulary logits needed for sampling.
        Matching splits a compressed edge at the borrowing boundary before
        locking, so this request does not pin any unmatched suffix pages.
        The scheduler records metrics only after capacity admission succeeds.
        """
        if self.radix_cache is None or self.kv_pool is None:
            raise RuntimeError("prefix-cache matching requires paged cache mode")
        if request.page_table or request.kv_seq_len or request.cache_node is not None:
            #req has to be in a clean state before preparing prefix cache match
            raise ValueError("request already owns or borrows paged KV state")
        if request.num_input_tokens < 1:
            raise ValueError("prefix-cache prefill requires a non-empty prompt")

        max_match_tokens = (
            #-1: leave at least one query token for the model to compute hidden state and logits
            (request.num_input_tokens - 1) // self.kv_pool.page_size
        ) * self.kv_pool.page_size
        match = self.radix_cache.match_prefix(
            request.input_ids,
            max_match_tokens=max_match_tokens,
            #potential failed admission because of insufficient free pages
            record_metrics=False,
            #pin last matched node
            split_at_match=True,
        )
        if match.last_node is not None:
            self.radix_cache.inc_lock_ref(match.last_node)
        #avoid same list object being shared between req and MatchResult
        request.page_table = match.matched_pages.copy()
        request.kv_seq_len = match.matched_tokens
        #log and benchmark
        request.cache_hit_tokens = match.matched_tokens
        request.cache_borrowed_pages = len(match.matched_pages)
        #future unpin
        request.cache_node = match.last_node
        return (
            PrefillSuffix(
                request=request,
                start=match.matched_tokens,
                end=request.num_input_tokens,
            ),
            match,
        )

    def record_prefix_cache_match(
        self, request: Request, match: MatchResult
    ) -> None:
        """Count a prepared lookup only after the scheduler admits it."""
        if self.radix_cache is None:
            raise RuntimeError("radix cache is disabled")
        self.radix_cache.record_match(request.num_input_tokens, match)

    def rollback_prefix_cache_match(self, request: Request) -> None:
        """Undo one prepared admission without freeing cache-owned pages."""
        if self.radix_cache is None:
            raise RuntimeError("radix cache is disabled")
        if len(request.page_table) != request.cache_borrowed_pages:
            #page_table length = 5
            # borrowed_pages = 3        
            raise RuntimeError("cannot roll back after private suffix pages were retained")
        if request.cache_node is not None:
            #unpin,rather than direct free,which belongs to radix cache
            self.radix_cache.dec_lock_ref(request.cache_node)
        #clean up request state to avoid double unpin or double free
        request.page_table = []
        request.kv_seq_len = 0
        request.cache_hit_tokens = 0
        request.cache_borrowed_pages = 0
        request.cache_node = None

    def publish_prompt_prefix(self, request: Request) -> None:
        """Publish complete prompt pages while the request keeps decoding.

        The radix cache becomes the owner of every complete prompt page. The
        active request immediately pins the published path and continues to
        reference those same physical pages; only a non-aligned tail remains
        request-private. This transition happens only after full prefill and
        sampling have committed successfully.
        """
        if self.radix_cache is None or self.kv_pool is None:
            raise RuntimeError("prompt publication requires paged cache mode")
        if request.kv_seq_len != request.num_input_tokens:
            #ensure whole prompt kv is commited
            raise ValueError("only a fully committed prompt can be published")

        cacheable_tokens = (
            request.num_input_tokens // self.kv_pool.page_size
        ) * self.kv_pool.page_size
        #whole page
        cacheable_pages = cacheable_tokens // self.kv_pool.page_size
        if cacheable_pages <= request.cache_borrowed_pages:
            #no publish required
            return

        old_node = request.cache_node
        leaf, redundant = self.radix_cache.insert_and_return(
            request.input_ids[:cacheable_tokens],
            request.page_table[:cacheable_pages],
        )
        #look up once after insertion to get canonical page IDs
        canonical = self.radix_cache.match_prefix(
            request.input_ids,
            max_match_tokens=cacheable_tokens,
            record_metrics=False,
        )
        if (
            canonical.matched_tokens != cacheable_tokens
            or len(canonical.matched_pages) != cacheable_pages
            or canonical.last_node is not leaf
        ):
            raise RuntimeError("published prompt is not recoverable from radix cache")

        # Acquire the new, longer path before releasing the old prefix pin.
        self.radix_cache.inc_lock_ref(leaf)
        request.page_table[:cacheable_pages] = canonical.matched_pages
        #Radix Cache owns the pages
        request.cache_borrowed_pages = cacheable_pages
        request.cache_node = leaf
        self.kv_pool.free(redundant)
        if old_node is not None:
            self.radix_cache.dec_lock_ref(old_node)

    @torch.inference_mode()
    def paged_prefill_suffixes(
        self, suffixes: list[PrefillSuffix]
    ) -> list[int | None]:
        """Advance packed prompt suffixes and sample only completed prompts.

        Request-visible KV lengths are committed only after every model layer
        and every required sample succeeds. A failed batch keeps its prior
        committed prefixes and returns only pages allocated by this call.
        """
        if not suffixes:
            return []
        if self.paged_attention_ops is None or self.kv_pool is None:
            raise RuntimeError(
                "paged_prefill_suffixes requires Engine(mode='paged')"
            )
        pool = self.kv_pool
        original_page_counts: list[int] | None = None

        try:
            original_page_counts = allocate_prefill_suffix_pages(suffixes, pool)
            packed = build_packed_prefill_suffix(suffixes, pool)
            logits = self.model.forward_paged_prefill_suffix(
                packed.input_ids,
                packed.position_ids,
                pool.kv_caches,
                packed.slot_mapping,
                packed.cu_seqlens_q,
                packed.cu_seqlens_k,
                packed.block_table,
                packed.sample_indices,
                packed.max_seqlen_q,
                packed.max_seqlen_k,
            )

            completed_suffixes = [
                suffix for suffix in suffixes if suffix.completes_prompt
            ]
            sampled_tokens = (
                sample_batch(
                    logits,
                    self.sampling_config,
                    [suffix.request.output_ids for suffix in completed_suffixes],
                )
                if completed_suffixes
                else []
            )
            commit_prefill_suffixes(suffixes)

            sampled_iter = iter(sampled_tokens)
            return [
                next(sampled_iter) if suffix.completes_prompt else None
                for suffix in suffixes
            ]
        except Exception:
            if original_page_counts is not None:
                rollback_prefill_suffix_pages(
                    suffixes, original_page_counts, pool
                )
            raise

    @torch.inference_mode()
    def decode_step(self, request: Request) -> int:
        """
        Run one decode step for a request that has already been prefilled.

        Feeds the last generated token through the model together with the
        cached KV values, updates the cache, and samples the next token.

        Returns:
            The next generated token id.
        """
        input_ids = torch.tensor(
            [[request.output_ids[-1]]], dtype=torch.long, device=self.device
        )
        # Position = current KV cache length (= num tokens already processed)
        cache_len = request.kv_cache[0][0].shape[2]  # layer 0, key tensor, seq dim
        position_ids = torch.tensor([[cache_len]], device=self.device)

        # If 5 tokens are cached, decode uses position 5 and needs 6 RoPE rows.
        logits, kv_caches = self.model(
            input_ids,
            position_ids,
            kv_caches=request.kv_cache,
            rope_cache_len=cache_len + 1,
        )
        request.kv_cache = kv_caches

        return sample_token(
            logits[:, -1, :], self.sampling_config, request.output_ids
        )

    @torch.inference_mode()
    def paged_decode(self, requests: list[Request]) -> list[int]:
        """Decode one token per request without constructing temporary KV.

        The FA kernel appends K/V in place. The request-visible committed
        lengths advance only after every transformer layer finishes.
        """
        if not requests:
            return []
        if self.paged_attention_ops is None or self.kv_pool is None:
            raise RuntimeError("paged_decode requires Engine(mode='paged')")
        pool = self.kv_pool

        original_page_counts = [len(request.page_table) for request in requests]
        decode = build_paged_decode(requests, pool)
        try:
            if self.cuda_graph_runner is None:
                logits = self.model.forward_paged_decode(
                    decode.input_ids,
                    decode.position_ids,
                    pool.kv_caches,
                    decode.cache_seqlens,
                    decode.block_table,
                    # A longest committed length of 5 decodes at position 5,
                    # so every request is covered by a 6-row RoPE cache.
                    max(request.kv_seq_len for request in requests) + 1,
                )
            else:
                logits = self.cuda_graph_runner(decode)
            token_ids = sample_batch(
                logits[:, -1, :],
                self.sampling_config,
                [request.output_ids for request in requests],
            )
        except Exception:
            # A failed layer may have written the uncommitted slot, but
            # kv_seq_len still hides it. Return only pages added by this call;
            # a retry overwrites any partial value in an existing tail page.
            for request, original_count in zip(requests, original_page_counts):
                newly_allocated = request.page_table[original_count:]
                pool.free(newly_allocated)
                del request.page_table[original_count:]
            raise
        # Commit lengths only after every layer has appended successfully.
        # Sampling must also succeed so the scheduler receives the next token.
        commit_decode_batch(requests)
        return token_ids

    @staticmethod
    def _release_batched_request(request: Request) -> None:
        """Release one M1 request's dynamically allocated contiguous KV."""
        request.kv_cache = None

    def _release_paged_request(self, request: Request) -> None:
        """Release private pages and unpin, but never free borrowed pages."""
        if self.kv_pool is None:
            raise RuntimeError("paged request has no KV pool owner")
        borrowed = request.cache_borrowed_pages
        if not 0 <= borrowed <= len(request.page_table):
            #like:
            # page_table = [1, 2]
            # cache_borrowed_pages = 3
            raise RuntimeError("invalid borrowed-page count on paged request")
        #free private pages
        self.kv_pool.free(request.page_table[borrowed:])
        if request.cache_node is not None:
            #pinned some pages in radix cache, so unpin them
            if self.radix_cache is None:
                raise RuntimeError("request pins a node but radix cache is disabled")
            #decrement the reference count of the pinned node in the radix cache
            self.radix_cache.dec_lock_ref(request.cache_node)
        request.page_table = []
        request.kv_seq_len = 0
        request.cache_borrowed_pages = 0
        request.cache_node = None

    def _finish_paged_request(self, request: Request) -> None:
        """Transfer complete committed pages into the cache, then unpin."""
        if self.kv_pool is None:
            raise RuntimeError("paged request has no KV pool owner")
        if self.radix_cache is None:
            release_request_pages(request, self.kv_pool)
            return
        #do not use len(output_ids) cause
        #len(output_ids) may be greater than kv_seq_len
        processed_outputs = max(0, request.kv_seq_len - request.num_input_tokens)
        #for retraction
        output_start = request.recomputed_output_tokens
        # for example:
        # input_ids = [A, B, C]
        # output_ids = [D, E, F]
        # processed_outputs = 2
        # output_start = 0
        # committed_tokens = [A, B, C, D, E]
        committed_tokens = request.input_ids + request.output_ids[
            output_start : output_start + processed_outputs
        ]
        #complete pages required
        cacheable_tokens = (
            len(committed_tokens) // self.kv_pool.page_size
        ) * self.kv_pool.page_size
        cacheable_pages = cacheable_tokens // self.kv_pool.page_size
        old_node = request.cache_node
        #KV pages related,transactional operation,if failed,rollback to previous state
        try:
            #_leaf: the node in radix tree that represents the prefix of committed_tokens
            #redundant: the pages that are no longer needed after inserting the new prefix into the radix tree
            #pages ownership is transferred from req to radix cache, so the pool must free any redundant pages
            #redundant is common in the same admission batch where
            #cache was missed at the start,queue finds later reqs prefilled redundant pages
            _leaf, redundant = self.radix_cache.insert_and_return(
                #token key
                committed_tokens[:cacheable_tokens],
                #physical KV pages
                request.page_table[:cacheable_pages],
            )
            self.kv_pool.free(redundant)
            # The non-page-aligned tail remains request-private and cannot be
            # represented safely in the radix tree.
            self.kv_pool.free(request.page_table[cacheable_pages:])
            if old_node is not None:
                self.radix_cache.dec_lock_ref(old_node)
        except Exception:
            self._release_paged_request(request)
            raise
        request.page_table = []
        request.kv_seq_len = 0
        request.cache_borrowed_pages = 0
        request.cache_node = None


    @torch.inference_mode()
    def batched_decode(self, requests: list[Request]) -> list[int]:
        """Run one decode token for every request in a static M1 batch.

        Each request owns a compact batch-size-one KV cache. This method
        temporarily right-pads those caches to the longest request, runs one
        model forward, then reconstructs compact independent caches. Padding
        is therefore never retained by an individual request.
        """
        if not requests:
            return []

        model_parameter = next(self.model.parameters())
        model_device = model_parameter.device
        # Qwen3-0.6B has 28 layers
        num_layers = len(requests[0].kv_cache or [])
        # Admission validates that every request has the expected layer count.
        # Original hot-path check retained for learning/debug reference:
        # if num_layers == 0:
        #     raise ValueError("batched_decode requires initialized per-layer KV caches")

        cache_lengths: list[int] = []
        for request in requests:
            # Admission establishes these compact-KV invariants once. Keep
            # the original per-step checks commented for future inspection.
            # if not request.output_ids:
            #     raise ValueError("batched_decode requires a previously generated token")
            # if request.kv_cache is None or len(request.kv_cache) != num_layers:
            #     raise ValueError("all requests must have the same initialized KV layers")
            first_key, first_value = request.kv_cache[0]
            #k、V:(1,Hkv,cache_len,head_dim)
            #for qwen3-0.6B:
            # Hkv      = 8
            # head_dim = 128
            # if first_key.ndim != 4 or first_key.shape != first_value.shape:
            #     raise ValueError("each KV cache must be matching rank-four K/V tensors")
            cache_len = first_key.shape[2]
            # for key, value in request.kv_cache:
            #     all KV layers have the same cache length and ownership.
            #key.shape[0] != 1:(1, Hkv, L_i, D)√(B, Hkv, Lmax, D)×
            #     if key.ndim != 4 or key.shape != value.shape or key.shape[0] != 1:
            #         raise ValueError(
            #             "each request KV cache must be matching batch-size-one K/V"
            #         )
            #     if key.shape[2] != cache_len:
            #         raise ValueError(
            #             "all KV layers for a request must share one cache length"
            #         )
            #     if key.device != model_device or key.dtype != model_dtype:
            #         raise ValueError("KV cache device and dtype must match the model")
            cache_lengths.append(cache_len)

        batch_size = len(requests)
        max_cache_len = max(cache_lengths)
        input_ids = torch.tensor(
            #id of first generated token
            [[request.output_ids[-1]] for request in requests],
            dtype=torch.long,
            device=model_device,
        )
        position_ids = torch.tensor(
            #position ids is used in RoPE position,
            #so cache lengths ,rather than padded ones length is passed
            cache_lengths, dtype=torch.long, device=model_device
        ).unsqueeze(1)

        # Equal-length KV has no padding, so every cache entry is visible.
        # Passing None also keeps the no-mask SDPA path. Mixed lengths retain
        # the original mask, whose final column is the newly decoded token.
        attention_mask: torch.Tensor | None = None
        if len(set(cache_lengths)) != 1:
            old_positions = torch.arange(max_cache_len, device=model_device).unsqueeze(0)
            #[
            #     [T, T, T, T, T],
            #     [T, T, T, F, F],
            # ]
            old_visible = old_positions < position_ids
            new_token_visible = torch.ones(
                (batch_size, 1), dtype=torch.bool, device=model_device
            )
            attention_mask = torch.cat([old_visible, new_token_visible], dim=1)
            #(B, Lmax + 1) -> (B, 1, 1, Lmax + 1)
            attention_mask = attention_mask[:, None, None, :]

        batched_kv_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer_idx in range(num_layers):
            keys: list[torch.Tensor] = []
            values: list[torch.Tensor] = []
            for request, cache_len in zip(requests, cache_lengths):
                key, value = request.kv_cache[layer_idx]
                right_padding = max_cache_len - cache_len
                if right_padding:
                    #pad in sequence dim right side
                    key = F.pad(key, (0, 0, 0, right_padding))
                    value = F.pad(value, (0, 0, 0, right_padding))
                keys.append(key)
                values.append(value)
            batched_kv_caches.append(
                #cat in batch dim for all requests
                (torch.cat(keys, dim=0), torch.cat(values, dim=0))
            )

        #returned kv cache is still padded
        # The longest 5-token cache decodes at position 5, requiring 6 rows.
        logits, returned_kv_caches = self.model(
            input_ids,
            position_ids,
            kv_caches=batched_kv_caches,
            attention_mask=attention_mask,
            rope_cache_len=max_cache_len + 1,
        )

        for request_idx, (request, cache_len) in enumerate(
            #[
            #     (0, (req_A, 3)),
            #     (1, (req_B, 5)),
            #     (2, (req_C, 2))
            # ]
            zip(requests, cache_lengths)
        ):
            compact_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
            for returned_key, returned_value in returned_kv_caches:
                #[batch_size, num_kv_heads, seq_len, head_dim]
                key = torch.cat(
                    [
                        #request_idx:request_idx + 1:reserve batch dim
                        returned_key[request_idx:request_idx + 1, :, :cache_len, :],
                        #-1：last token，new token,compact kv
                        returned_key[request_idx:request_idx + 1, :, -1:, :],
                    ],
                    #cat by sequence dim
                    dim=2,
                    #ensure coalesced memory layout
                ).contiguous()
                value = torch.cat(
                    [
                        returned_value[request_idx:request_idx + 1, :, :cache_len, :],
                        returned_value[request_idx:request_idx + 1, :, -1:, :],
                    ],
                    dim=2,
                ).contiguous()
                compact_kv.append((key, value))
            request.kv_cache = compact_kv

        return sample_batch(
            logits[:, -1, :],
            self.sampling_config,
            [request.output_ids for request in requests],
        )

    def is_stop_token(self, token_id: int) -> bool:
        return token_id in self.stop_token_ids
