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

    def _assert_structure_invariants(self) -> None:
        """Check compressed-edge ownership independently of lookup results."""
        nodes = self.cache._walk_nodes()
        owned_pages: set[int] = set()
        self.assertIsNone(self.cache.root.parent)
        self.assertEqual(self.cache.root.key, [])
        self.assertEqual(self.cache.root.pages, [])
        for node in nodes:
            self.assertIsNotNone(node.parent)
            self.assertGreaterEqual(len(node.key), self.pool.page_size)
            self.assertEqual(len(node.key) % self.pool.page_size, 0)
            self.assertEqual(
                len(node.pages),
                len(node.key) // self.pool.page_size,
            )
            edge_key = tuple(node.key[: self.pool.page_size])
            self.assertIs(node.parent.children.get(edge_key), node)
            self.assertTrue(owned_pages.isdisjoint(node.pages))
            self.assertTrue(
                all(page not in self.pool.free_page_indices for page in node.pages)
            )
            owned_pages.update(node.pages)
            self.assertGreaterEqual(
                node.ref_count,
                sum(child.ref_count for child in node.children.values()),
            )
            for child in node.children.values():
                self.assertIs(child.parent, node)
        self.assertEqual(len(owned_pages), self.cache.num_cached_pages)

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
        # The two-page unbranched path is one compressed leaf.  Reclaiming one
        # requested page deliberately evicts that whole cold edge and leaves
        # useful allocator headroom instead of immediately reclaiming again.
        self.assertEqual(self.cache.num_cached_pages, 0)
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

    def test_unbranched_pages_are_stored_in_one_compressed_edge(self) -> None:
        tokens = [1, 2, 3, 4, 5, 6]
        leaf, pages = self._insert(tokens)

        self.assertEqual(len(self.cache._walk_nodes()), 1)
        self.assertEqual(leaf.key, tokens)
        self.assertEqual(leaf.pages, pages)
        self.assertEqual(leaf.parent, self.cache.root)
        self.assertEqual(self.cache.metrics.total_inserted_pages, 3)

    def test_divergent_suffix_splits_a_compressed_edge_on_page_boundary(self) -> None:
        original_tokens = [1, 2, 3, 4, 5, 6]
        original_leaf, original_pages = self._insert(original_tokens)
        branch_pages = self.pool.allocate(3)

        branch_leaf, redundant = self.cache.insert_and_return(
            [1, 2, 3, 4, 9, 10],
            branch_pages,
        )
        self.pool.free(redundant)

        shared = original_leaf.parent
        self.assertIsNotNone(shared)
        self.assertIs(shared.parent, self.cache.root)
        self.assertEqual(shared.key, [1, 2, 3, 4])
        self.assertEqual(shared.pages, original_pages[:2])
        self.assertEqual(original_leaf.key, [5, 6])
        self.assertEqual(original_leaf.pages, original_pages[2:])
        self.assertEqual(branch_leaf.key, [9, 10])
        self.assertEqual(branch_leaf.pages, branch_pages[2:])
        self.assertEqual(redundant, branch_pages[:2])
        self.assertEqual(self.cache.metrics.total_inserted_pages, 4)
        self.assertEqual(
            self.cache.match_prefix(original_tokens).matched_pages,
            original_pages,
        )
        self.assertEqual(
            self.cache.match_prefix([1, 2, 3, 4, 9, 10]).matched_pages,
            original_pages[:2] + branch_pages[2:],
        )
        self._assert_structure_invariants()

    def test_inserting_existing_shorter_prefix_splits_without_new_cache_pages(
        self,
    ) -> None:
        original_leaf, original_pages = self._insert([1, 2, 3, 4, 5, 6])
        supplied = self.pool.allocate(2)
        inserted_before = self.cache.metrics.total_inserted_pages

        prefix, redundant = self.cache.insert_and_return(
            [1, 2, 3, 4],
            supplied,
        )

        self.assertEqual(redundant, supplied)
        self.pool.free(redundant)
        self.assertEqual(prefix.key, [1, 2, 3, 4])
        self.assertEqual(prefix.pages, original_pages[:2])
        self.assertIs(original_leaf.parent, prefix)
        self.assertEqual(original_leaf.key, [5, 6])
        self.assertEqual(self.cache.metrics.total_inserted_pages, inserted_before)
        self._assert_structure_invariants()

    def test_non_splitting_lookup_keeps_whole_edge_when_explicitly_pinned(
        self,
    ) -> None:
        leaf, pages = self._insert([1, 2, 3, 4, 5, 6])

        match = self.cache.match_prefix(
            [1, 2, 3, 4, 5, 6, 7],
            max_match_tokens=4,
        )

        self.assertEqual(match.matched_tokens, 4)
        self.assertEqual(match.matched_pages, pages[:2])
        self.assertIs(match.last_node, leaf)
        # Default diagnostic lookup does not split or lock. Explicitly pinning
        # its result still protects the whole edge; Engine borrowing instead
        # requests split_at_match=True to pin only the matched prefix.
        self.cache.inc_lock_ref(match.last_node)
        self.assertEqual(self.cache.evict(10), 0)
        self.cache.dec_lock_ref(match.last_node)

    def test_split_preserves_existing_request_lock_on_old_suffix(self) -> None:
        original_leaf, original_pages = self._insert([1, 2, 3, 4, 5, 6])
        self.cache.inc_lock_ref(original_leaf)
        branch_pages = self.pool.allocate(3)

        branch_leaf, redundant = self.cache.insert_and_return(
            [1, 2, 3, 4, 9, 10],
            branch_pages,
        )
        self.pool.free(redundant)

        shared = original_leaf.parent
        self.assertEqual(original_leaf.ref_count, 1)
        self.assertEqual(shared.ref_count, 1)
        self.assertEqual(branch_leaf.ref_count, 0)
        # Only the unlocked divergent leaf is reclaimable.  The shared prefix
        # inherits the old lock and therefore cannot be peeled after it.
        self.assertEqual(self.cache.evict(10), 1)
        self.assertEqual(
            self.cache.match_prefix([1, 2, 3, 4, 5, 6]).matched_pages,
            original_pages,
        )
        self.assertEqual(
            self.cache.match_prefix([1, 2, 3, 4, 9, 10]).matched_tokens,
            4,
        )
        self._assert_structure_invariants()
        self.cache.dec_lock_ref(original_leaf)

    def test_multi_page_leaf_eviction_may_exceed_requested_page_count(self) -> None:
        _leaf, pages = self._insert([1, 2, 3, 4, 5, 6])

        freed = self.cache.evict(1)

        self.assertEqual(freed, len(pages))
        self.assertEqual(self.cache.num_cached_pages, 0)
        self.assertTrue(all(page in self.pool.free_page_indices for page in pages))

    def test_heap_evicts_deep_tree_with_one_full_tree_scan(self) -> None:
        self._insert([1, 2, 3, 4])
        self._insert([1, 2, 5, 6])

        with patch.object(
            self.cache,
            "_walk_nodes",
            wraps=self.cache._walk_nodes,
        ) as walk:
            freed = self.cache.evict(3)

        # Both initial leaves are popped, then their newly exposed shared
        # parent is pushed into the same local heap without another tree walk.
        self.assertEqual(freed, 3)
        self.assertEqual(walk.call_count, 1)
        self.assertEqual(self.cache.num_cached_pages, 0)

    def test_zero_page_eviction_does_not_scan_or_mutate_tree(self) -> None:
        self._insert([1, 2, 3, 4])

        with patch.object(self.cache, "_walk_nodes") as walk:
            self.assertEqual(self.cache.evict(0), 0)

        walk.assert_not_called()
        self.assertEqual(self.cache.num_cached_pages, 2)

    def test_heap_uses_physical_page_to_break_equal_timestamp_ties(self) -> None:
        with patch("miniengine.radix_cache.time.monotonic", return_value=1.0):
            self._insert([1, 2])
            self._insert([3, 4])

        # Equal timestamps must never make heapq compare RadixNode objects.
        self.assertEqual(self.cache.evict(2), 2)
        self.assertEqual(self.cache.num_cached_pages, 0)


    def test_borrowing_split_evicts_only_unused_compressed_suffix(self) -> None:
        for query, limit in (([1, 2, 99], None), ([1, 2, 3, 4, 5, 6], 2)):
            with self.subTest(query=query, limit=limit):
                self.cache.reset()
                leaf, pages = self._insert([1, 2, 3, 4, 5, 6])
                match = self.cache.match_prefix(
                    query, max_match_tokens=limit,
                    record_metrics=False, split_at_match=True,
                )
                self.assertEqual(match.matched_pages, pages[:1])
                self.assertIs(match.last_node, leaf.parent)
                self.cache.inc_lock_ref(match.last_node)
                self.assertEqual(self.cache.evict(1), 2)
                self.assertNotIn(pages[0], self.pool.free_page_indices)
                self.assertTrue(set(pages[1:]) <= self.pool.free_page_indices)
                self._assert_structure_invariants()
                self.cache.dec_lock_ref(match.last_node)

    def test_borrowing_split_preserves_an_existing_full_edge_borrower(self) -> None:
        leaf, pages = self._insert([1, 2, 3, 4, 5, 6])
        self.cache.inc_lock_ref(leaf)
        short_match = self.cache.match_prefix(
            [1, 2, 99], record_metrics=False, split_at_match=True,
        )
        self.cache.inc_lock_ref(short_match.last_node)
        self.assertEqual(self.cache.root.ref_count, 2)
        self.assertEqual(leaf.ref_count, 1)
        self.assertEqual(short_match.last_node.ref_count, 2)
        self.assertEqual(self.cache.evict(3), 0)
        self.cache.dec_lock_ref(leaf)
        self.assertEqual(self.cache.evict(1), 2)
        self.assertEqual(self.cache.match_prefix([1, 2]).matched_pages, pages[:1])
        self._assert_structure_invariants()
        self.cache.dec_lock_ref(short_match.last_node)
        self.cache.reset()
        self.assertEqual(self.pool.num_free, self.pool.num_usable)


if __name__ == "__main__":
    unittest.main()
