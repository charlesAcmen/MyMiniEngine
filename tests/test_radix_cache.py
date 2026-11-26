"""CPU-only ownership, pinning, and LRU tests for the M3 radix cache."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

from miniengine.kv_memory_pool import KVMemoryPool
from miniengine.radix_cache import RadixCache


class RadixCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pool = KVMemoryPool(
            num_pages=8,
            page_size=2,
            num_layers=1,
            num_kv_heads=1,
            head_dim=2,
            dtype=torch.float32,
            device="cpu",
        )
        self.cache = RadixCache(self.pool)
        self.pool.set_page_reclaimer(self.cache.evict)

    def _insert(self, tokens: list[int]) -> tuple[object, list[int]]:
        pages = self.pool.allocate(len(tokens) // self.pool.page_size)
        node, redundant = self.cache.insert_and_return(tokens, pages)
        self.pool.free(redundant)
        return node, pages

    def test_match_is_page_aligned_and_reports_metrics(self) -> None:
        _node, pages = self._insert([1, 2, 3, 4])

        partial = self.cache.match_prefix([1, 2, 3])
        self.assertEqual(partial.matched_tokens, 2)
        self.assertEqual(partial.matched_pages, pages[:1])

        capped = self.cache.match_prefix([1, 2, 3, 4, 5], max_match_tokens=2)
        self.assertEqual(capped.matched_tokens, 2)
        self.assertEqual(self.cache.metrics.total_query_tokens, 8)
        self.assertEqual(self.cache.metrics.total_hit_tokens, 4)

    def test_divergent_pages_branch_without_partial_page_sharing(self) -> None:
        _left, left_pages = self._insert([1, 2, 3, 4])
        _right, right_pages = self._insert([1, 2, 9, 10])

        left = self.cache.match_prefix([1, 2, 3, 4])
        right = self.cache.match_prefix([1, 2, 9, 10])
        self.assertEqual(left.matched_pages, left_pages)
        self.assertEqual(right.matched_pages, [left_pages[0], right_pages[1]])
        self.assertIn(right_pages[0], self.pool.free_page_indices)

    def test_duplicate_insert_returns_only_distinct_physical_pages(self) -> None:
        _node, original_pages = self._insert([1, 2, 3, 4])
        duplicates = self.pool.allocate(2)
        leaf, redundant = self.cache.insert_and_return([1, 2, 3, 4], duplicates)

        self.assertEqual(redundant, duplicates)
        self.pool.free(redundant)
        self.assertEqual(self.cache.num_cached_pages, 2)
        self.assertEqual(self.cache.match_prefix([1, 2, 3, 4]).matched_pages, original_pages)
        self.assertIsNotNone(leaf)

    def test_pinned_path_survives_pressure_then_becomes_evictable(self) -> None:
        leaf, pages = self._insert([1, 2, 3, 4])
        self.cache.inc_lock_ref(leaf)
        self.assertEqual(self.cache.num_evictable_pages(), 0)

        held = self.pool.allocate(self.pool.num_free)
        with self.assertRaisesRegex(RuntimeError, "KV pool exhausted"):
            self.pool.allocate(1)
        self.assertEqual(self.cache.match_prefix([1, 2, 3, 4]).matched_pages, pages)

        self.cache.dec_lock_ref(leaf)
        allocated = self.pool.allocate(1)
        self.assertEqual(len(allocated), 1)
        self.assertEqual(self.cache.num_cached_pages, 1)
        self.pool.free(held + allocated)

    def test_lru_evicts_oldest_leaf_and_preserves_recent_branch(self) -> None:
        with patch("miniengine.radix_cache.time.monotonic", side_effect=range(1, 20)):
            self._insert([1, 2, 3, 4])
            self._insert([5, 6])
            self.cache.match_prefix([1, 2, 3, 4])

        freed = self.cache.evict(1)
        self.assertEqual(freed, 1)
        self.assertEqual(self.cache.match_prefix([5, 6]).matched_tokens, 0)
        self.assertEqual(self.cache.match_prefix([1, 2, 3, 4]).matched_tokens, 4)

    def test_lock_underflow_and_pinned_reset_are_rejected(self) -> None:
        leaf, _pages = self._insert([1, 2])
        with self.assertRaisesRegex(RuntimeError, "underflow"):
            self.cache.dec_lock_ref(leaf)
        self.cache.inc_lock_ref(leaf)
        with self.assertRaisesRegex(RuntimeError, "pinned"):
            self.cache.reset()
        self.cache.dec_lock_ref(leaf)
        self.cache.reset()
        self.assertEqual(self.cache.num_cached_pages, 0)
        self.assertEqual(self.pool.num_free, self.pool.num_usable)

    def test_two_borrowers_keep_the_shared_path_pinned_until_both_leave(self) -> None:
        leaf, _pages = self._insert([1, 2, 3, 4])
        self.cache.inc_lock_ref(leaf)
        self.cache.inc_lock_ref(leaf)
        self.assertEqual(leaf.ref_count, 2)
        self.assertEqual(self.cache.root.ref_count, 2)

        self.cache.dec_lock_ref(leaf)
        self.assertEqual(self.cache.num_evictable_pages(), 0)
        self.cache.dec_lock_ref(leaf)
        self.assertEqual(self.cache.num_evictable_pages(), 2)


if __name__ == "__main__":
    unittest.main()
