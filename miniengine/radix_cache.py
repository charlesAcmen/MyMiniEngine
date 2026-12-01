"""Radix-tree prefix cache — Milestone 3, Part B.

Stores already-computed KV pages keyed by token prefix so a new request whose
prompt starts with a cached prefix can reuse those pages instead of
recomputing them. The implementation compresses each unbranched run of complete
token pages into one radix edge. Divergence inside a page therefore creates two
page-key children rather than unsafe partial-page sharing or page-internal
copy-on-write.

The data structure is a radix tree whose nodes own KV pages from the
``KVMemoryPool``.  Pages held by the cache are *not* in the pool's free list;
they return there only when the cache evicts them (LRU) or when an in-flight
insert chooses to free a redundant duplicate.

Performance counters are snapshotted by Engine for the ``/cache_stats`` endpoint
and per-prefill INFO logs. Update them inside your implementation so those
observability hooks light up.
"""

from __future__ import annotations

import heapq
import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from miniengine.kv_memory_pool import KVMemoryPool

logger = logging.getLogger(__name__)


@dataclass
class CacheMetrics:
    """Aggregate cache statistics — surfaced via ``/cache_stats``."""

    # Number of admitted prompt-prefix lookups recorded by the cache.
    total_lookups: int = 0
    # Total prompt tokens presented as lookup queries; "query" here means the
    # token sequence being searched, not the attention Q tensor or GQA heads.
    total_query_tokens: int = 0
    # Number of query tokens served by page-aligned cached KV prefixes.
    total_hit_tokens: int = 0
    # Number of physical KV pages newly adopted by the radix tree.
    total_inserted_pages: int = 0
    # Number of cached physical KV pages returned to the pool by LRU eviction.
    total_evicted_pages: int = 0

    @property
    def hit_rate(self) -> float:
        if self.total_query_tokens == 0:
            return 0.0
        return self.total_hit_tokens / self.total_query_tokens


class RadixNode:
    """A radix-tree node.  Design hints — adjust to fit your implementation:

    * ``parent`` / ``children`` form the tree.
    * ``key`` carries the token IDs on the edge from the parent.
    * ``pages`` are the KV pages corresponding to those tokens; for safety
      against partial-page sharing, keep ``len(key)`` a multiple of
      ``page_size`` and ``len(pages) == len(key) // page_size``.
    * ``ref_count`` should reflect "number of locked leaves in this
      subtree" so eviction can check a single field.  Manipulated by
      ``inc_lock_ref`` / ``dec_lock_ref``.
    * ``last_access`` drives LRU.
    """

    __slots__ = ("parent", "children", "key", "pages", "ref_count", "last_access")

    def __init__(self) -> None:
        self.parent: RadixNode | None = None
        self.children: dict = {}
        self.key: list[int] = []
        self.pages: list[int] = []
        self.ref_count: int = 0
        self.last_access: float = time.monotonic()


@dataclass
class MatchResult:
    """Result of a prefix lookup.

    ``matched_tokens`` is page-aligned (multiple of ``page_size``);
    ``matched_pages`` carries the KV pages for those tokens.
    ``last_node`` identifies the final node reached; lookup itself acquires
    no lock. With ``split_at_match=True``, a partial compressed edge is split
    so this node ends exactly at the matched prefix. Engine uses that mode
    before ``inc_lock_ref``: the new borrower pins only its matched path,
    leaving the unused suffix evictable unless another borrower pins it.

    The default ``split_at_match=False`` leaves the tree unchanged. Its
    ``last_node`` can extend beyond the returned pages; explicitly locking
    that node would also pin the unmatched remainder of its compressed edge.
    """

    matched_pages: list[int] = field(default_factory=list)
    matched_tokens: int = 0
    last_node: RadixNode | None = None


class RadixCache:
    """Token-prefix → KV-pages cache backed by a radix tree.

    Required behaviours (see milestone 3 doc):
      * page-aligned matching — never return a partial-page result
      * LRU eviction of unlocked subtrees
      * eviction-on-allocate: Engine wires cache eviction into the pool's
        generic page-reclaimer hook
      * ``inc_lock_ref`` / ``dec_lock_ref`` protect in-flight requests
        (same names as sglang's radix cache).
    """

    def __init__(self, pool: "KVMemoryPool") -> None:
        self.pool = pool
        self.page_size = pool.page_size
        self.root = RadixNode()
        self.metrics = CacheMetrics()

    @property
    def num_cached_pages(self) -> int:
        """Total pages currently held by the tree."""
        return sum(len(node.pages) for node in self._walk_nodes())

    def num_evictable_pages(self) -> int:
        """Pages that an LRU sweep could free right now."""
        return sum(
            len(node.pages)
            for node in self._walk_nodes()
            if node.ref_count == 0
        )

    # ── Lookup ─────────────────────────────────────────────────────────

    def match_prefix(
        self,
        tokens: list[int],
        max_match_tokens: int | None = None,
        *,
        #pass by name
        #update LRU and metrics by default
        record_metrics: bool = True,
        split_at_match: bool = False,
    ) -> MatchResult:
        """Find the longest page-aligned prefix of ``tokens`` in the tree.

        Update ``metrics.total_lookups`` / ``total_query_tokens`` /
        ``total_hit_tokens`` so the perf counters are accurate. Borrowers set
        ``split_at_match`` to end the returned node exactly at the match;
        locking that node then leaves the unused suffix evictable. Ordinary
        diagnostic lookups retain the original non-splitting behavior.
        """
        aligned_tokens = len(tokens) - len(tokens) % self.page_size
        if max_match_tokens is not None:
            if max_match_tokens < 0:
                raise ValueError("max_match_tokens must be non-negative")
            aligned_limit = max_match_tokens - max_match_tokens % self.page_size
            aligned_tokens = min(aligned_tokens, aligned_limit)

        node = self.root
        last_node: RadixNode | None = None
        matched_pages: list[int] = []
        matched_tokens = 0
        while matched_tokens < aligned_tokens:
            page_key = self._edge_key(tokens[matched_tokens:aligned_tokens])
            child = node.children.get(page_key)
            if child is None:
                #cache miss
                break

            # A compressed edge may be longer than the remaining lookup limit
            # or may diverge after several whole pages.  Never return a page
            # whose complete token key was not compared successfully.
            shared_tokens = self._common_prefix_tokens(
                child.key,
                tokens[matched_tokens:aligned_tokens],
            )
            if shared_tokens == 0:
                # parent.children key is not same as child.key, which is a bug in the tree structure
                raise RuntimeError("radix child index does not match its edge key")
            shared_pages = shared_tokens // self.page_size
            matched_pages.extend(child.pages[:shared_pages])
            matched_tokens += shared_tokens
            last_node = child
            if shared_tokens < len(child.key):
                #divergence inside edge
                if split_at_match:
                    #borrowing request wants to pin only the matched prefix, so split the edge
                    # Keep the suffix object (and any existing borrowers' pins)
                    # intact. The new prefix inherits its old lock references.
                    last_node = self._split_node(
                        child, shared_tokens, child.last_access
                    )
                break
            node = child

        result = MatchResult(
            matched_pages=matched_pages,
            matched_tokens=matched_tokens,
            last_node=last_node,
        )
        if record_metrics:
            self.record_match(len(tokens), result)
        return result

    def record_match(self, query_tokens: int, result: MatchResult) -> None:
        """Publish one admitted lookup and refresh its matched path's LRU."""
        self.metrics.total_lookups += 1
        self.metrics.total_query_tokens += query_tokens
        self.metrics.total_hit_tokens += result.matched_tokens
        now = time.monotonic()
        node = result.last_node
        while node is not None:
            # Refresh the LRU timestamp for every node on the path to root
            node.last_access = now
            node = node.parent

    # ── Lock ref counting (sglang-style) ───────────────────────────────

    def inc_lock_ref(self, node: RadixNode | None) -> None:
        """Lock ``node`` (and the path to root) against eviction."""
        while node is not None:
            node.ref_count += 1
            node = node.parent

    def dec_lock_ref(self, node: RadixNode | None) -> None:
        """Release a lock.  Refresh ``last_access`` while walking."""
        now = time.monotonic()
        while node is not None:
            if node.ref_count <= 0:
                raise RuntimeError("radix-cache lock reference underflow")
            node.ref_count -= 1
            node.last_access = now
            node = node.parent

    # ── Insertion ──────────────────────────────────────────────────────

    def insert_and_return(
        self, tokens: list[int], pages: list[int]
    ) -> tuple[RadixNode, list[int]]:
        """Insert (tokens, pages) into the tree.

        Returns ``(leaf_node, redundant_pages)``: ``redundant_pages`` are
        pages the caller handed in that were duplicates of pages already
        cached at the same prefix — the caller should return them to the
        pool.  Update ``metrics.total_inserted_pages`` to reflect what
        actually got added.
        """
        if len(tokens) % self.page_size:
            #guarantee avoiding partial-page sharing, the caller must only insert complete pages
            raise ValueError("radix-cache insertion must be page-aligned")
        expected_pages = len(tokens) // self.page_size
        if len(pages) != expected_pages:
            raise ValueError(
                f"{len(tokens)} tokens require {expected_pages} pages, "
                f"got {len(pages)}"
            )

        if not tokens:
            return self.root, []

        node = self.root
        redundant_pages: list[int] = []
        #avoid set now in while loop
        now = time.monotonic()
        token_offset = 0
        page_offset = 0
        while token_offset < len(tokens):
            remaining_tokens = tokens[token_offset:]
            remaining_pages = pages[page_offset:]
            #take the first page of the remaining tokens to find the child node
            page_key = self._edge_key(remaining_tokens)
            child = node.children.get(page_key)
            if child is None:
                # No branch exists for the first remaining page, so the whole
                # unbranched suffix can be represented by one compressed edge.
                leaf = self._new_child(
                    node,
                    remaining_tokens,
                    remaining_pages,
                    now,
                )
                self.metrics.total_inserted_pages += len(remaining_pages)
                return leaf, redundant_pages
            #common prefix in a level of complete pages
            shared_tokens = self._common_prefix_tokens(child.key, remaining_tokens)
            if shared_tokens == 0:
                #parent.children key is not same as child.key, which is a bug in the tree structure
                raise RuntimeError("radix child index does not match its edge key")
            shared_pages = shared_tokens // self.page_size

            # The existing physical pages are canonical.  The caller continues
            # to own only the different physical pages it supplied for the same
            # logical token pages, and must return those redundant copies.
            for canonical_page, supplied_page in zip(
                child.pages[:shared_pages],
                remaining_pages[:shared_pages],
            ):
            # child.pages               = [10, 11, 12]
            # remaining_pages           = [20, 21, 22]
            # shared_pages              = 2

            # compare:
            # canonical=10, supplied=20
            # canonical=11, supplied=21
                if canonical_page != supplied_page:
                    redundant_pages.append(supplied_page)

            token_offset += shared_tokens
            page_offset += shared_pages
            if shared_tokens < len(child.key):
                # Keep the old node object as the old suffix.  Active requests
                # may still hold it in request.cache_node, so replacing that
                # object would silently detach their lock reference.
                prefix = self._split_node(child, shared_tokens, now)
                #for example:
                #cache:[1,2,3,4,5,6] → [10,11,12]
                #now insert [1,2,3,4] → [20,21]
                #redundant_pages is [20,21]
                if token_offset == len(tokens):
                    return prefix, redundant_pages
                #for example:
                #cache:[1,2,3,4,5,6] → [10,11,12]
                #now insert [1,2,3,4,5,6] → [20,21,22]
                #redundant_pages is [20,21]
                #      ├── [5,6]  → [12]
                #       └── [9,10] → [22]
                leaf = self._new_child(
                    prefix,
                    tokens[token_offset:],
                    pages[page_offset:],
                    now,
                )
                self.metrics.total_inserted_pages += len(pages) - page_offset
                return leaf, redundant_pages
            #shared_tokens == len(child.key)
            #update the last_access timestamp for the child node since it was just accessed
            child.last_access = now
            node = child
        return node, redundant_pages

    # ── Eviction ───────────────────────────────────────────────────────

    def evict(self, n_pages_needed: int) -> int:
        """LRU-evict at least ``n_pages_needed`` pages (best effort).

        Return the number actually freed.  Bump
        ``metrics.total_evicted_pages``.  Never touch a locked node.
        """
        if n_pages_needed < 0:
            raise ValueError("n_pages_needed must be non-negative")
        if n_pages_needed == 0:
            return 0
        # Build the local heap from one tree scan.  A physical page index is a
        # stable unique tie-breaker between equal monotonic timestamps, so this
        # CPU-only scheduler path needs no extra sequence number or node field.
        candidates = [
            #time, first page, node
            (node.last_access, node.pages[0], node)
            for node in self._walk_nodes()
            #leaf nodes only, and not locked
            if not node.children and node.ref_count == 0
        ]
        #min-heap by last_access, then by first page index
        heapq.heapify(candidates)

        freed = 0
        while freed < n_pages_needed and candidates:
            _last_access, _tie_break_page, victim = heapq.heappop(candidates)
            parent = victim.parent
            if parent is None:
                raise RuntimeError("radix root cannot be an eviction victim")
            page_key = self._edge_key(victim.key)
            if parent.children.get(page_key) is not victim:
                raise RuntimeError("radix-cache parent/child metadata is inconsistent")
            #delete metadata first ,then pages,avoiding pages being allocated during tree modification
            del parent.children[page_key]
            self.pool.free(victim.pages)
            freed += len(victim.pages)

            # Removing the final child exposes its parent as a new leaf.  Push
            # it into the same heap so a deep path can be peeled without ever
            # rescanning the full tree.  One compressed victim may intentionally
            # free more pages than requested; evict() promises "at least" and
            # the extra headroom avoids immediate allocator pressure.
            if (
                #root cannot be evicted
                parent is not self.root
                #leaf node only
                and not parent.children
                #not locked
                and parent.ref_count == 0
            ):
                heapq.heappush(
                    candidates,
                    (parent.last_access, parent.pages[0], parent),
                )

        self.metrics.total_evicted_pages += freed
        return freed

    # ── Maintenance ────────────────────────────────────────────────────

    def reset(self) -> None:
        """Drop the whole tree, return every page to the pool."""
        #check against root is good to go
        if self.root.ref_count:
            raise RuntimeError("cannot reset radix cache while pages are pinned")
        pages = [
            page
            for node in self._walk_nodes()
            for page in node.pages
        ]
        self.pool.free(pages)
        self.root = RadixNode()

    #tuple:hashable, list:mutable
    def _edge_key(self, tokens: list[int]) -> tuple[int, ...]:
        """Return the first complete token page used to index a radix edge."""
        if len(tokens) < self.page_size:
            raise ValueError("a radix edge must contain at least one complete page")
        return tuple(tokens[: self.page_size])

    def _common_prefix_tokens(self, left: list[int], right: list[int]) -> int:
        """Return the common prefix length, rounded down to whole KV pages."""
        matched = 0
        limit = min(len(left), len(right))
        while matched + self.page_size <= limit:
            end = matched + self.page_size
            if left[matched:end] != right[matched:end]:
                break
            matched = end
        return matched

    def _new_child(
        self,
        parent: RadixNode,
        tokens: list[int],
        pages: list[int],
        now: float,
    ) -> RadixNode:
        """Attach one compressed, page-aligned suffix below ``parent``."""
        if not tokens or len(tokens) % self.page_size:
            raise ValueError("compressed radix edges must contain complete pages")
        if len(pages) != len(tokens) // self.page_size:
            raise ValueError("compressed radix edge token/page lengths disagree")
        child = RadixNode()
        child.parent = parent
        child.key = list(tokens)
        child.pages = list(pages)
        #important
        child.last_access = now
        page_key = self._edge_key(child.key)
        if page_key in parent.children:
            raise RuntimeError("cannot overwrite an existing radix child")
        parent.children[page_key] = child
        return child

    def _split_node(
        self,
        node: RadixNode,
        prefix_tokens: int,
        now: float,
    ) -> RadixNode:
        """Split ``node`` at a whole-page boundary and return its new prefix.

        The existing object becomes the suffix so external ``cache_node``
        references remain valid.  Every lock that reached the old node also
        traverses the new prefix, hence the prefix inherits ``ref_count``.
        """
        if (
            prefix_tokens <= 0
            or prefix_tokens >= len(node.key)
            or prefix_tokens % self.page_size
        ):
            raise ValueError("radix split must be inside a page-aligned edge")
        parent = node.parent
        if parent is None:
            raise RuntimeError("radix root cannot be split")
        old_page_key = self._edge_key(node.key)
        if parent.children.get(old_page_key) is not node:
            raise RuntimeError("radix-cache parent/child metadata is inconsistent")

        #new prefix
        prefix_page_count = prefix_tokens // self.page_size
        prefix = RadixNode()
        prefix.parent = parent
        prefix.key = node.key[:prefix_tokens]
        prefix.pages = node.pages[:prefix_page_count]
        #inherit the reference count
        prefix.ref_count = node.ref_count
        prefix.last_access = now

        #old node becomes the suffix
        node.key = node.key[prefix_tokens:]
        node.pages = node.pages[prefix_page_count:]
        node.parent = prefix
        #do not update last_access or ref_count; the suffix is still in use by any active requests
        #prefix → node
        prefix.children[self._edge_key(node.key)] = node
        # parent
        #   └── prefix
        #       └── node/suffix
        parent.children[old_page_key] = prefix
        return prefix

    def _walk_nodes(self) -> list[RadixNode]:
        """Return all non-root nodes without exposing traversal to callers."""
        nodes: list[RadixNode] = []
        stack = list(self.root.children.values())
        while stack:
            node = stack.pop()
            nodes.append(node)
            stack.extend(node.children.values())
        return nodes
