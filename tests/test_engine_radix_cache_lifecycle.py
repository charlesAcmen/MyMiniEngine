"""CPU-only request/cache ownership tests around the Engine boundary."""

from __future__ import annotations

import unittest

import torch

from miniengine.core import Request, RequestStatus
from miniengine.engine import Engine
from miniengine.kv_memory_pool import KVMemoryPool
from miniengine.radix_cache import RadixCache


class EngineRadixCacheLifecycleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pool = KVMemoryPool(
            num_pages=10,
            page_size=2,
            num_layers=1,
            num_kv_heads=1,
            head_dim=2,
            dtype=torch.float32,
            device="cpu",
        )
        self.cache = RadixCache(self.pool)
        self.pool.set_page_reclaimer(self.cache.evict)
        self.engine = Engine.__new__(Engine)
        self.engine.kv_pool = self.pool
        self.engine.radix_cache = self.cache

    def _completed_request(
        self,
        request_id: str,
        input_ids: list[int],
        output_ids: list[int] | None = None,
        kv_seq_len: int | None = None,
    ) -> Request:
        request = Request(
            request_id=request_id,
            input_ids=input_ids,
            output_ids=output_ids or [99],
        )
        request.kv_seq_len = kv_seq_len or len(input_ids)
        request.page_table = self.pool.allocate(
            self.pool.pages_needed(request.kv_seq_len)
        )
        return request

    def test_prefix_cache_stats_are_exposed_without_leaking_components(self) -> None:
        stats = self.engine.prefix_cache_stats()

        self.assertIsNotNone(stats)
        self.assertEqual(stats.cached_pages, 0)
        self.assertEqual(stats.free_pages, self.pool.num_free)
        self.assertEqual(stats.usable_pages, self.pool.num_usable)

    def test_finish_transfers_full_pages_and_releases_partial_tail(self) -> None:
        request = self._completed_request("first", [1, 2, 3, 4, 5])
        original_pages = request.page_table.copy()

        self.engine._finish_paged_request(request)

        self.assertEqual(self.cache.num_cached_pages, 2)
        self.assertEqual(
            self.cache.match_prefix([1, 2, 3, 4, 8]).matched_pages,
            original_pages[:2],
        )
        self.assertIn(original_pages[2], self.pool.free_page_indices)
        self.assertEqual(request.page_table, [])

    def test_full_prompt_pages_are_published_while_request_is_running(self) -> None:
        first = self._completed_request("active", [1, 2, 3, 4, 5, 6])
        first.status = RequestStatus.RUNNING
        original_pages = first.page_table.copy()

        self.engine.publish_prompt_prefix(first)

        self.assertEqual(first.status, RequestStatus.RUNNING)
        self.assertEqual(first.page_table, original_pages)
        self.assertEqual(first.cache_borrowed_pages, 3)
        self.assertIsNotNone(first.cache_node)
        self.assertEqual(self.cache.root.ref_count, 1)

        # A later request can borrow the active request's prompt before the
        # first request reaches the finish transition.
        second = Request(
            request_id="later",
            input_ids=[1, 2, 3, 4, 5, 6, 7],
        )
        suffix, match = self.engine.prepare_prefix_cache_match(second)
        self.assertEqual(match.matched_tokens, 6)
        self.assertEqual(match.matched_pages, original_pages)
        self.assertEqual((suffix.start, suffix.end), (6, 7))
        self.assertEqual(self.cache.root.ref_count, 2)

        self.engine.rollback_prefix_cache_match(second)
        self.engine._release_paged_request(first)
        self.assertEqual(self.cache.root.ref_count, 0)
        self.assertTrue(all(page not in self.pool.free_page_indices for page in original_pages))

    def test_early_publication_keeps_partial_tail_private(self) -> None:
        request = self._completed_request("partial", [1, 2, 3, 4, 5])
        original_pages = request.page_table.copy()

        self.engine.publish_prompt_prefix(request)

        self.assertEqual(request.cache_borrowed_pages, 2)
        self.assertEqual(
            self.cache.match_prefix(request.input_ids).matched_pages,
            original_pages[:2],
        )
        self.assertNotIn(original_pages[2], self.pool.free_page_indices)

        self.engine._release_paged_request(request)
        self.assertIn(original_pages[2], self.pool.free_page_indices)
        self.assertTrue(
            all(page not in self.pool.free_page_indices for page in original_pages[:2])
        )

    def test_incomplete_prefill_cannot_publish_pages(self) -> None:
        request = self._completed_request("incomplete", [1, 2, 3, 4])
        request.kv_seq_len = 3

        with self.assertRaisesRegex(ValueError, "fully committed prompt"):
            self.engine.publish_prompt_prefix(request)

        self.assertEqual(self.cache.num_cached_pages, 0)
        self.assertEqual(request.cache_borrowed_pages, 0)
        self.assertIsNone(request.cache_node)

    def test_finish_extends_an_early_published_prompt(self) -> None:
        request = self._completed_request(
            "turn",
            [1, 2, 3],
            output_ids=[10, 11],
            kv_seq_len=4,
        )
        # Recreate the state immediately after prompt prefill, publish its one
        # complete page, then restore the committed decode length.
        request.kv_seq_len = request.num_input_tokens
        self.engine.publish_prompt_prefix(request)
        self.assertEqual(request.cache_borrowed_pages, 1)
        request.kv_seq_len = 4

        self.engine._finish_paged_request(request)

        self.assertEqual(
            self.cache.match_prefix([1, 2, 3, 10, 99]).matched_tokens,
            4,
        )
        self.assertEqual(self.cache.root.ref_count, 0)
        self.assertEqual(request.page_table, [])

    def test_exact_page_prompt_keeps_one_query_page_for_logits(self) -> None:
        first = self._completed_request("first", [1, 2, 3, 4])
        self.engine._finish_paged_request(first)

        second = Request(request_id="second", input_ids=[1, 2, 3, 4])
        suffix, match = self.engine.prepare_prefix_cache_match(second)

        self.assertEqual(match.matched_tokens, 2)
        self.assertEqual((suffix.start, suffix.end), (2, 4))
        self.assertEqual(second.cache_borrowed_pages, 1)
        self.engine.rollback_prefix_cache_match(second)

    def test_shorter_prompt_publication_extends_borrowed_prefix_pin(
        self,
    ) -> None:
        longer = self._completed_request("longer", [1, 2, 3, 4, 5, 6])
        self.engine._finish_paged_request(longer)
        canonical_pages = self.cache.match_prefix(longer.input_ids).matched_pages
        self.assertEqual(len(self.cache._walk_nodes()), 1)

        shorter = Request(request_id="shorter", input_ids=[1, 2, 3, 4])
        _suffix, match = self.engine.prepare_prefix_cache_match(shorter)
        self.assertEqual(match.matched_tokens, 2)
        self.assertEqual(shorter.page_table, canonical_pages[:1])
        old_prefix_node = shorter.cache_node

        private_query_page = self.pool.allocate(1)[0]
        shorter.page_table.append(private_query_page)
        shorter.kv_seq_len = shorter.num_input_tokens
        self.engine.publish_prompt_prefix(shorter)

        self.assertEqual(shorter.page_table, canonical_pages[:2])
        self.assertIn(private_query_page, self.pool.free_page_indices)
        self.assertIsNot(shorter.cache_node, old_prefix_node)
        # Borrowing already split the edge after its first page. Publishing
        # the second page extends the pin below that existing shared prefix.
        self.assertIs(shorter.cache_node.parent, old_prefix_node)
        self.assertEqual(shorter.cache_node.ref_count, 1)
        self.assertEqual(old_prefix_node.ref_count, 1)
        self.assertEqual(self.cache.root.ref_count, 1)

        self.engine._release_paged_request(shorter)
        self.assertEqual(self.cache.root.ref_count, 0)
        self.assertEqual(self.cache.num_cached_pages, 3)

    def test_only_output_tokens_already_processed_into_kv_are_cached(self) -> None:
        request = self._completed_request(
            "turn",
            [1, 2, 3],
            output_ids=[10, 11],
            kv_seq_len=4,
        )
        self.engine._finish_paged_request(request)

        self.assertEqual(
            self.cache.match_prefix([1, 2, 3, 10, 77]).matched_tokens,
            4,
        )
        self.assertEqual(
            self.cache.match_prefix([1, 2, 3, 11, 77]).matched_tokens,
            2,
        )

    def test_failure_releases_private_suffix_but_not_borrowed_prefix(self) -> None:
        first = self._completed_request("first", [1, 2, 3, 4, 5])
        self.engine._finish_paged_request(first)
        cached_pages = self.cache.match_prefix([1, 2, 3, 4]).matched_pages

        request = Request(request_id="borrower", input_ids=[1, 2, 3, 4, 8])
        _suffix, _match = self.engine.prepare_prefix_cache_match(request)
        private_page = self.pool.allocate(1)[0]
        request.page_table.append(private_page)

        self.engine._release_paged_request(request)

        self.assertEqual(
            self.cache.match_prefix([1, 2, 3, 4]).matched_pages,
            cached_pages,
        )
        self.assertNotIn(cached_pages[0], self.pool.free_page_indices)
        self.assertIn(private_page, self.pool.free_page_indices)
        self.assertEqual(self.cache.root.ref_count, 0)

    def test_duplicate_completion_returns_redundant_pages(self) -> None:
        first = self._completed_request("first", [1, 2, 3, 4])
        self.engine._finish_paged_request(first)
        cached_before = self.cache.match_prefix([1, 2, 3, 4]).matched_pages
        free_before = self.pool.num_free

        duplicate = self._completed_request("duplicate", [1, 2, 3, 4])
        self.engine._finish_paged_request(duplicate)

        self.assertEqual(self.pool.num_free, free_before)
        self.assertEqual(
            self.cache.match_prefix([1, 2, 3, 4]).matched_pages,
            cached_before,
        )


if __name__ == "__main__":
    unittest.main()
