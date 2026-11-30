"""Pre-allocated paged KV cache memory pool — Milestone 2, Part A.

The pool owns a fixed amount of GPU memory, divided into equal-size
**pages**.  Each page holds the KV state for `page_size` tokens for one
layer.  Requests acquire pages as their KV grows and return them when
they finish; the cache itself never reallocates.

Storage layout
--------------
Per layer we keep two tensors

    K, V  :  (num_pages, page_size, num_kv_heads, head_dim)

i.e. page-major.  This shape was chosen because:

* `flash_attn_varlen_func` (and `flash_attn_with_kvcache`) accepts a
  *block table* whose entries are page indices into a tensor with this
  exact layout (`(num_pages, page_size, num_kv_heads, head_dim)`),
  so no reshape/transpose at the kernel boundary.
* `view(-1, num_kv_heads, head_dim)` flattens the first two dims into a
  global slot space, so a per-token `slot_mapping` (`page_idx * page_size
  + offset`) writes directly into the right cell with `index_copy_`.

Page 0 is reserved as a graph-padding scratch sink.  Under-full
CUDA-graph batches address this page at distinct offsets so their
throwaway K/V writes never clobber a real request's KV.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable

import torch

from miniengine.core import KVPoolExhaustedError

logger = logging.getLogger(__name__)


class KVMemoryPool:
    """Pre-allocated paged KV cache pool.

    Args:
        num_pages:    Total pages in the pool (capacity).  Page 0 is
                      reserved as a CUDA-graph scratch sink, so the
                      number of pages actually handed out is
                      ``num_pages - 1``.
        page_size:    Tokens per page.  Tunable knob — exposed as
                      ``--page-size`` on the CLI.
        num_layers:   Number of transformer layers.
        num_kv_heads: KV heads per layer (GQA).
        head_dim:     Per-head dimension.
        dtype:        KV dtype (typically bfloat16).
        device:       e.g. ``"cuda"``.
    """

    SCRATCH_PAGE = 0  # never handed out — graph padding writes here

    def __init__(
        self,
        num_pages: int,
        page_size: int,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: str,
    ) -> None:
        if num_pages < 2:
            raise ValueError(
                f"KV pool needs at least 2 pages (1 scratch + 1 usable), got {num_pages}"
            )

        self.num_pages = num_pages
        self.page_size = page_size
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = device

        shape = (num_pages, page_size, num_kv_heads, head_dim)
        self.k_caches = [
            torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)
        ]
        self.v_caches = [
            torch.zeros(shape, dtype=dtype, device=device) for _ in range(num_layers)
        ]

        # Free list: every page except the reserved scratch page.
        self._free: list[int] = list(range(1, num_pages))
        #o(1) to check if a page is free or not
        self._free_set: set[int] = set(self._free)
        # Allocation may ask an owner-provided policy to reclaim cached pages.
        # The pool deliberately knows nothing about radix trees or other cache
        # implementations; it only owns physical-page accounting.
        self._reclaim_pages: Callable[[int], int] | None = None
        #def reclaim(n_pages_needed: int) -> int:
        # ...
        # return actual_freed_pages

        elem = torch.tensor([], dtype=dtype).element_size()
        bytes_total = (
            2 * num_layers * num_pages * page_size * num_kv_heads * head_dim * elem
        )
        logger.info(
            "KVMemoryPool: %d pages × %d tokens (%.2f GB total, %d usable pages)",
            num_pages,
            page_size,
            bytes_total / 1e9,
            len(self._free),
        )

    # ── Allocation API ─────────────────────────────────────────────────

    def allocate(self, num_pages: int) -> list[int]:
        """Reserve ``num_pages`` pages and return their indices.

        Raises ``RuntimeError`` if the pool cannot satisfy the request.
        """
        if num_pages < 0:
            raise ValueError(f"num_pages must be non-negative, got {num_pages}")
        if num_pages == 0:
            return []
        if len(self._free) < num_pages and self._reclaim_pages is not None:
            #cache.evict(num_pages - len(self._free)) is called
            self._reclaim_pages(num_pages - len(self._free))
            #returned value is deliberately ignored here
            #cause self.pool.free(victim.pages) is called inside
            #where _free is updated already
        if len(self._free) < num_pages:
            raise KVPoolExhaustedError(
                f"KV pool exhausted: requested {num_pages}, "
                f"have {len(self._free)} free pages"
            )
        out = self._free[:num_pages]
        self._free = self._free[num_pages:]
        self._free_set.difference_update(out)
        return out

    def set_page_reclaimer(self, reclaim: Callable[[int], int]) -> None:
        """Install the single owner policy used to reclaim cached pages."""
        if self._reclaim_pages is not None and self._reclaim_pages != reclaim:
            raise RuntimeError("KV pool already has a different page reclaimer")
        self._reclaim_pages = reclaim

    def free(self, page_indices: list[int]) -> None:
        """Return the listed pages to the free pool."""
        if not page_indices:
            return
        #free pages as a transaction: either all succeed or none do
        if len(set(page_indices)) != len(page_indices):
            #duplicate page indices in the free request
            raise ValueError("cannot free duplicate KV page indices")
        for page_index in page_indices:
            if (
                isinstance(page_index, bool)
                #isinstance(True, int) == True
                # True == 1
                # False == 0
                or not isinstance(page_index, int)
                or not 1 <= page_index < self.num_pages
            ):
                raise ValueError(
                    f"KV page index must be in [1, {self.num_pages}), "
                    f"got {page_index!r}"
                )
            if page_index in self._free_set:
                raise ValueError(
                    f"KV page {page_index} is already free or was never allocated"
                )
        self._free.extend(page_indices)
        self._free_set.update(page_indices)

    def pages_needed(self, seq_len: int) -> int:
        """How many pages are required to store ``seq_len`` tokens."""
        if seq_len <= 0:
            return 0
        return math.ceil(seq_len / self.page_size)

    # ── Introspection ──────────────────────────────────────────────────

    @property
    def num_free(self) -> int:
        """Pages currently available for allocation (excludes scratch)."""
        return len(self._free)

    @property
    def free_page_indices(self) -> frozenset[int]:
        """Read-only allocator snapshot for diagnostics and ownership tests."""
        return frozenset(self._free_set)

    @property
    def num_usable(self) -> int:
        """Maximum allocatable pages, excluding reserved implementation pages."""
        return self.num_pages - 1

    @property
    def kv_caches(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Per-layer ``(K, V)`` cache tensors.

        The attention path holds references to these and indexes into
        them via per-request page tables.  The shape is stable for the
        whole lifetime of the pool: no reallocation, no resizing, no
        swapping the tensors out after construction.
        """
        return list(zip(self.k_caches, self.v_caches))

    # ── Construction helpers ───────────────────────────────────────────

    @classmethod
    def from_budget(
        cls,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        dtype: torch.dtype,
        device: str,
        bytes_budget: int,
    ) -> "KVMemoryPool":
        """Convenience: derive ``num_pages`` from a memory budget.

        Picks the largest ``num_pages`` whose total K+V allocation fits
        in ``bytes_budget``.  A floor of 16 pages is enforced so the
        pool is always usable; if the budget is below that the caller
        should bump it (or surface an OOM later).
        """
        elem = torch.tensor([], dtype=dtype).element_size()
        bytes_per_page = (
            2 * num_layers * num_kv_heads * page_size * head_dim * elem
        )
        num_pages = max(16, bytes_budget // bytes_per_page)
        return cls(
            num_pages=int(num_pages),
            page_size=page_size,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device,
        )
