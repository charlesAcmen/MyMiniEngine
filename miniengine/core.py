"""
Core data structures for the serving engine.

These structures flow through the entire system:
  Client request → Server → Scheduler → Engine → Scheduler → Server → Client response

Key types:
  - Request: tracks the full lifecycle of a single generation request
  - TokenOutput: a single streamed token delivered to the client
"""

import queue
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any


KV_CAPACITY_EXHAUSTED = "KV_CAPACITY_EXHAUSTED"
REQUEST_TOO_LARGE = "REQUEST_TOO_LARGE"


class KVPoolExhaustedError(RuntimeError):
    """Paged KV capacity cannot satisfy an otherwise valid allocation."""


class RequestTooLargeError(ValueError):
    """A prompt can never fit in one empty paged-KV pool."""

    def __init__(self, required_pages: int, usable_pages: int) -> None:
        self.required_pages = required_pages
        self.usable_pages = usable_pages
        super().__init__(
            f"prompt requires {required_pages} KV pages, "
            f"but this worker has {usable_pages} usable pages"
        )


class RequestStatus(Enum):
    """Lifecycle states for a generation request."""

    WAITING = auto()  # Queued, not yet scheduled
    RUNNING = auto()  # Actively being prefilled or decoded
    FINISHED = auto()  # Generation complete
    FAILED = auto()  # Terminal engine or scheduler failure
    CANCELLED = auto()  # Client disconnected before generation completed


@dataclass
class Request:
    """
    A single generation request flowing through the engine.

    The scheduler moves requests through WAITING → RUNNING → FINISHED/FAILED.
    During RUNNING, the engine fills output_ids one token at a time and
    pushes TokenOutput objects into token_queue for streaming.
    """

    request_id: str
    input_ids: list[int] = field(default_factory=list)
    output_ids: list[int] = field(default_factory=list)
    max_new_tokens: int = 256
    # Benchmark-only: continue to the length limit even after an EOS token.
    ignore_eos: bool = False
    # Stable client-visible prompt accounting. Retraction extends input_ids
    # with already-streamed output to rebuild KV, but must not inflate usage.
    prompt_token_count: int = field(init=False)
    status: RequestStatus = RequestStatus.WAITING
    arrival_time: float = field(default_factory=time.time)

    # Number of output_ids already folded into input_ids by recomputation.
    recomputed_output_tokens: int = 0
    retraction_count: int = 0

    # Per-request KV cache (set by Engine during prefill, updated on each decode)
    kv_cache: Any = None

    # M2 paged-KV ownership. ``page_table`` maps logical pages for this
    # request to physical KVMemoryPool page indices; ``kv_seq_len`` counts
    # committed token slots in those pages.
    page_table: list[int] = field(default_factory=list)
    kv_seq_len: int = 0

    # M3 prefix-cache borrowing. The prefix pages remain cache-owned while
    # this request pins ``cache_node``; only pages after this count are private.
    cache_hit_tokens: int = 0
    cache_borrowed_pages: int = 0
    cache_node: Any = None

    # Streaming output channel — scheduler pushes, server consumes
    token_queue: queue.Queue = field(default_factory=queue.Queue)

    def __post_init__(self) -> None:
        self.prompt_token_count = len(self.input_ids)

    # ── Derived properties ─────────────────────────────────────────────

    @property
    def num_input_tokens(self) -> int:
        return len(self.input_ids)

    @property
    def num_output_tokens(self) -> int:
        return len(self.output_ids)

    @property
    def num_prompt_tokens(self) -> int:
        return self.prompt_token_count

    @property
    def is_finished(self) -> bool:
        return self.num_output_tokens >= self.max_new_tokens


@dataclass
class TokenOutput:
    """One token id or terminal failure sent to the HTTP layer.

    Text decoding belongs to the HTTP consumer because one Unicode character
    may span multiple model tokens. The scheduler therefore never publishes a
    per-token text fragment.
    """

    token_id: int
    finished: bool
    error: str | None = None
    error_code: str | None = None
