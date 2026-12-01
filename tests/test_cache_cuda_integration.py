"""Opt-in real-CUDA integration tests for cache pressure and decode modes."""

from __future__ import annotations

import gc
import os
from pathlib import Path
import unittest

import torch

from miniengine.config import (
    CompileConfig,
    CudaGraphConfig,
    EngineConfig,
    SamplingConfig,
    SchedulerConfig,
)
from miniengine.core import Request, RequestStatus
from miniengine.engine import Engine
from miniengine.kv_memory_pool import KVMemoryPool
from miniengine.radix_cache import RadixCache
from miniengine.scheduler import Scheduler


RUN_CUDA_INTEGRATION = (
    os.environ.get("MINIENGINE_RUN_CUDA_INTEGRATION") == "1"
    and torch.cuda.is_available()
)
MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "Qwen3-0.6B"


@unittest.skipUnless(
    RUN_CUDA_INTEGRATION and MODEL_DIR.is_dir(),
    "set MINIENGINE_RUN_CUDA_INTEGRATION=1 with the local Qwen3-0.6B model",
)
class CacheCudaIntegrationTests(unittest.TestCase):
    def tearDown(self) -> None:
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()

    @staticmethod
    def _run_to_completion(
        scheduler: Scheduler,
        request: Request,
        *,
        step_limit: int = 8,
    ) -> None:
        scheduler.add_request(request)
        for _ in range(step_limit):
            scheduler.step_paged()
            if request.status == RequestStatus.FINISHED:
                return
        raise AssertionError(f"request {request.request_id} did not finish")

    def test_cache_pressure_evicts_then_suffix_prefill_and_decode_continue(
        self,
    ) -> None:
        engine = Engine(
            str(MODEL_DIR),
            EngineConfig(
                mode="paged",
                dtype="bfloat16",
                device="cuda",
                page_size=256,
                mem_fraction_static=0.20,
                radix_cache_enabled=False,
            ),
            SamplingConfig(temperature=0, top_p=1, top_k=0),
        )
        old_pool = engine.kv_pool
        self.assertIsNotNone(old_pool)
        pool = KVMemoryPool(
            num_pages=6,
            page_size=256,
            num_layers=old_pool.num_layers,
            num_kv_heads=old_pool.num_kv_heads,
            head_dim=old_pool.head_dim,
            dtype=old_pool.dtype,
            device=old_pool.device,
        )
        engine.kv_pool = pool
        cache = RadixCache(pool)
        pool.set_page_reclaimer(cache.evict)
        engine.radix_cache = cache
        del old_pool
        gc.collect()
        torch.cuda.empty_cache()

        scheduler = Scheduler(
            engine,
            SchedulerConfig(max_running=1, retraction_enabled=True),
        )
        token_ids = [
            engine.tokenizer.encode(text, add_special_tokens=False)[0]
            for text in (" alpha", " beta", " gamma", " delta")
        ]
        self.assertEqual(len(set(token_ids)), 4)

        for name, token_id in zip(("a", "b", "c"), token_ids[:3]):
            request = Request(
                request_id=name,
                input_ids=[token_id] * 512,
                max_new_tokens=1,
                ignore_eos=True,
            )
            self._run_to_completion(scheduler, request)

        self.assertGreater(cache.metrics.total_evicted_pages, 0)

        suffix_request = Request(
            request_id="suffix",
            input_ids=[token_ids[2]] * 512 + [token_ids[3]],
            max_new_tokens=2,
            ignore_eos=True,
        )
        self._run_to_completion(scheduler, suffix_request)

        self.assertEqual(suffix_request.cache_hit_tokens, 512)
        self.assertEqual(suffix_request.status, RequestStatus.FINISHED)
        self.assertEqual(len(suffix_request.output_ids), 2)
        self.assertEqual(cache.root.ref_count, 0)

        cache.reset()
        self.assertEqual(pool.num_free, pool.num_usable)

    def test_full_compressed_cache_can_serve_a_shorter_branch(self) -> None:
        engine = Engine(
            str(MODEL_DIR),
            EngineConfig(mode="paged", mem_fraction_static=0.20,
                         radix_cache_enabled=False),
            SamplingConfig(temperature=0, top_p=1, top_k=0),
        )
        old_pool = engine.kv_pool
        pool = KVMemoryPool(
            num_pages=4, page_size=256,
            num_layers=old_pool.num_layers, num_kv_heads=old_pool.num_kv_heads,
            head_dim=old_pool.head_dim, dtype=old_pool.dtype, device=old_pool.device,
        )
        engine.kv_pool = pool
        engine.radix_cache = RadixCache(pool)
        pool.set_page_reclaimer(engine.radix_cache.evict)
        old_pool = None
        gc.collect()
        torch.cuda.empty_cache()
        scheduler = Scheduler(engine, SchedulerConfig(max_running=1))
        token = engine.tokenizer.encode(" shared", add_special_tokens=False)[0]
        suffix = engine.tokenizer.encode(" suffix", add_special_tokens=False)[0]
        prompt = [token] * 256 + [suffix]

        reference = Request("cold-reference", input_ids=prompt.copy(),
                            max_new_tokens=2, ignore_eos=True)
        self._run_to_completion(scheduler, reference)
        cache = engine.radix_cache
        cache.reset()
        seed = Request("fill-pool", input_ids=[token] * 768,
                       max_new_tokens=1, ignore_eos=True)
        self._run_to_completion(scheduler, seed)
        self.assertEqual(pool.num_free, 0)
        self.assertEqual(cache.num_cached_pages, 3)

        branch = Request("shorter-branch", input_ids=prompt.copy(),
                         max_new_tokens=2, ignore_eos=True)
        self._run_to_completion(scheduler, branch)
        self.assertEqual(branch.cache_hit_tokens, 256)
        self.assertEqual(branch.output_ids, reference.output_ids)
        self.assertEqual(cache.metrics.total_evicted_pages, 2)
        self.assertEqual(cache.root.ref_count, 0)
        cache.reset()
        self.assertEqual(pool.num_free, pool.num_usable)

    def test_cache_hit_works_with_compile_and_cuda_graph_decode(self) -> None:
        engine = Engine(
            str(MODEL_DIR),
            EngineConfig(
                mode="paged",
                dtype="bfloat16",
                device="cuda",
                page_size=256,
                mem_fraction_static=0.20,
                radix_cache_enabled=True,
                compile=CompileConfig(enabled=True),
                cuda_graph=CudaGraphConfig(enabled=True, batch_sizes=(1,)),
            ),
            SamplingConfig(temperature=0, top_p=1, top_k=0),
        )
        self.assertIsNotNone(engine.cuda_graph_runner)
        scheduler = Scheduler(engine, SchedulerConfig(max_running=1))
        base_id = engine.tokenizer.encode(
            " shared", add_special_tokens=False
        )[0]
        suffix_id = engine.tokenizer.encode(
            " suffix", add_special_tokens=False
        )[0]

        first = Request(
            request_id="compile-graph-first",
            input_ids=[base_id] * 512,
            max_new_tokens=2,
            ignore_eos=True,
        )
        self._run_to_completion(scheduler, first)

        second = Request(
            request_id="compile-graph-hit",
            input_ids=[base_id] * 512 + [suffix_id],
            max_new_tokens=2,
            ignore_eos=True,
        )
        self._run_to_completion(scheduler, second)

        self.assertEqual(second.cache_hit_tokens, 512)
        self.assertEqual(second.status, RequestStatus.FINISHED)
        self.assertEqual(len(second.output_ids), 2)
        self.assertEqual(engine.radix_cache.root.ref_count, 0)


if __name__ == "__main__":
    unittest.main()
