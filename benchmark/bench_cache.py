"""
Cache effectiveness benchmark with two workloads.

Workloads
---------
``shared``     K independent groups, each with a long synthetic
               shared prefix and N short unique tails.  Tunable knobs:
               ``--num-groups``, ``--questions-per-group``,
               ``--shared-prefix-len`` (per-group prefix tokens),
               ``--question-len`` (per-request unique-tail tokens).
               Same K-groups topology that subject-grouped 5-shot
               MMLU exercises in production — we use filler-based
               synthetic content so the bench has no dataset
               dependency and the prefix/tail lengths are knobs you
               can sweep.

``multiturn``  N independent sessions; each session has M sequential
               turns of a back-and-forth conversation.  Turn k's prompt
               embeds the prior turns' user messages *and* assistant
               responses, so the cumulative prefix grows turn by turn
               and subsequent turns hit on it.  Inspired by SGLang's
               benchmark/hicache/bench_multiturn.py, deliberately
               simplified — single fixed-length question per turn, no
               session arrival rate, no synthetic dataset.

Usage
-----
    # Run against a server.  Cache hit rate is parsed from each
    # response's ``usage.cache_hit_tokens``.
    python -m benchmark.bench_cache --workload shared    --num-requests 100
    python -m benchmark.bench_cache --workload multiturn --num-sessions 16 --turns-per-session 5

Validation pattern: run twice — once against ``--base-url`` of a server
launched with ``--disable-radix-cache``, once against one with the
cache on — and compare the "Wall time / Throughput / TTFT / Hit rate"
lines.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import random
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import aiohttp

from benchmark.diagnostic_samples import (
    DiagnosticSample,
    evenly_spaced_indices,
    print_diagnostic_samples,
)
from miniengine.cli import non_negative_int, positive_int


# ── Sample bookkeeping ─────────────────────────────────────────────────


@dataclass
class Sample:
    workload: str
    turn: int            # 0 for shared; 0..M-1 for multiturn
    session_id: int      # request index for shared; session index for multiturn
    prompt_tokens: int
    cache_hit_tokens: int
    completion_tokens: int
    start_time: float
    first_token_time: float | None
    end_time: float
    prompt_preview: str = ""
    output_text: str = ""
    finish_reason: str | None = None
    expected_output_text: str | None = None

    @property
    def ttft(self) -> float:
        return (self.first_token_time or self.end_time) - self.start_time

    @property
    def latency(self) -> float:
        return self.end_time - self.start_time

    @property
    def hit_rate(self) -> float:
        return self.cache_hit_tokens / max(1, self.prompt_tokens)

    @property
    def matches_fixture(self) -> bool | None:
        if self.expected_output_text is None:
            return None
        return self.output_text == self.expected_output_text


# ── HTTP helper (streaming so we can measure TTFT) ─────────────────────


async def stream_chat(
    session: aiohttp.ClientSession,
    base_url: str,
    messages: list[dict],
    max_tokens: int,
) -> tuple[str, dict, float, float, float, str | None]:
    """POST /v1/chat/completions with stream=true.

    Returns (full_text, usage, t_start, t_first_token, t_end, finish_reason).
    """
    payload = {
        "model": "default",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
    }
    parts: list[str] = []
    usage: dict = {}
    t_first: float | None = None
    finish_reason: str | None = None
    t_start = time.perf_counter()
    async with session.post(
        f"{base_url}/v1/chat/completions", json=payload
    ) as resp:
        if resp.status != 200:
            body = " ".join((await resp.text()).split())
            detail = f": {body[:500]}" if body else ""
            raise RuntimeError(
                f"cache benchmark request failed: HTTP {resp.status}{detail}"
            )

        async for line in resp.content:
            s = line.decode().strip()
            if not s.startswith("data: "):
                continue
            body = s[6:]
            if body == "[DONE]":
                break
            try:
                data = json.loads(body)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    "cache benchmark request failed: "
                    f"Malformed SSE JSON: {exc.msg}"
                ) from exc
            if "error" in data:
                error = data["error"]
                if isinstance(error, dict):
                    message = error.get("message")
                    if message is None:
                        message = json.dumps(
                            error, ensure_ascii=False, sort_keys=True
                        )
                    metadata = " ".join(
                        f"{field}={error[field]!r}"
                        for field in ("code", "type", "request_id")
                        if error.get(field) is not None
                    )
                else:
                    message = error
                    metadata = ""
                metadata_suffix = f" ({metadata})" if metadata else ""
                raise RuntimeError(
                    "cache benchmark request failed: "
                    f"SSE server error: {message}{metadata_suffix}"
                )
            if "usage" in data:
                usage = data["usage"]
            try:
                choice = data["choices"][0]
            except (KeyError, IndexError, TypeError) as exc:
                raise RuntimeError(
                    "cache benchmark request failed: "
                    "Malformed SSE payload: missing choices[0]"
                ) from exc
            if choice.get("finish_reason") is not None:
                finish_reason = str(choice["finish_reason"])
            delta = choice.get("delta", {})
            content = delta.get("content")
            if content:
                if t_first is None:
                    t_first = time.perf_counter()
                parts.append(content)
    t_end = time.perf_counter()
    return (
        "".join(parts), usage, t_start, (t_first or t_end), t_end,
        finish_reason,
    )


# ── Workload: shared prefix ────────────────────────────────────────────

# A neutral filler sentence; repeating it hits a target token count
# without producing nonsense.  All workload prompts ultimately route
# through Qwen3's chat template, so the leading tokens vary only in
# repetition count.
FILLER_LINE = (
    "The fox is a small omnivorous mammal belonging to several genera. "
)


@dataclass
class PromptSpec:
    """One built prompt waiting to be fired at the server."""

    group_id: int      # integer index, used as the cache-breakdown key
    group_label: str   # display string for the per-group breakdown
    prompt: str        # the full user-message content


def make_synthetic_prefix(group_id: int, target_tokens: int) -> str:
    """Build a per-group synthetic prefix of roughly ``target_tokens``.

    The leading bytes encode ``group_id`` so two groups have distinct
    first pages — the radix cache then treats them as separate root
    children and there's no cross-group pollution.  Filler repeats of
    ``FILLER_LINE`` (~15 tokens each on Qwen3) bring the prefix up to
    the requested length; we err on the high side so the prefix is
    safely page-aligned at small ``--page-size``.
    """
    header = f"Group {group_id} context: "
    repeats = max(1, target_tokens // 13 + 1)
    return header + (FILLER_LINE * repeats)


def make_synthetic_question(question_id: int, target_tokens: int) -> str:
    """Build a synthetic question that's *unique per* ``question_id``.

    The leading bytes encode ``question_id`` so every request's unique
    tail starts with a different token sequence — the radix cache can
    never spuriously match one request's tail against another's.
    ``target_tokens`` controls how much filler trails the unique
    header; 0 (or ≤ 10) gives just the bare ID-encoded question
    (~10 tokens), larger values append filler.
    """
    base = f"Question {question_id}: please answer briefly."
    if target_tokens <= 10:
        return base
    needed = target_tokens - 10  # rough length of base in tokens
    repeats = max(0, needed // 15)
    if repeats == 0:
        return base
    return base + " " + (FILLER_LINE * repeats)


def build_synthetic_prompts(
    num_groups: int,
    questions_per_group: int,
    shared_prefix_len: int,
    question_len: int,
) -> list[PromptSpec]:
    out: list[PromptSpec] = []
    for g in range(num_groups):
        prefix = make_synthetic_prefix(g, shared_prefix_len)
        for i in range(questions_per_group):
            # Globally unique question id — guarantees every request's
            # unique tail differs from every other's, so the cache
            # only hits via the shared group prefix.
            q_id = g * questions_per_group + i
            question = make_synthetic_question(q_id, question_len)
            out.append(
                PromptSpec(
                    group_id=g,
                    group_label=f"group_{g}",
                    prompt=prefix + "\n\n" + question,
                )
            )
    return out


async def workload_shared(
    base_url: str,
    prompts: list[PromptSpec],
    concurrency: int,
    max_tokens: int,
) -> list[Sample]:
    """Run a list of pre-built prompt specs against the server.

    Worker-pool dispatches in FIFO order; ``prompts`` is expected to
    be ordered group-by-group so a group's cache primes before the
    next one begins (under serial dispatch).
    """
    queue: asyncio.Queue = asyncio.Queue()
    for i, spec in enumerate(prompts):
        queue.put_nowait((i, spec))
    samples: list[Sample] = []

    async def worker(session):
        while True:
            try:
                i, spec = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            messages = [{"role": "user", "content": spec.prompt}]
            text, usage, t_start, t_first, t_end, finish_reason = await stream_chat(
                session, base_url, messages, max_tokens
            )
            samples.append(
                Sample(
                    workload="shared",
                    # Repurpose ``turn`` as group id so the report's
                    # per-group breakdown code path works unchanged.
                    turn=spec.group_id,
                    session_id=i,
                    prompt_tokens=usage.get("prompt_tokens", 0),
                    cache_hit_tokens=usage.get("cache_hit_tokens", 0),
                    completion_tokens=usage.get("completion_tokens", 0),
                    start_time=t_start,
                    first_token_time=t_first,
                    end_time=t_end,
                    prompt_preview=spec.prompt,
                    output_text=text,
                    finish_reason=finish_reason,
                )
            )

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=300),
    ) as session:
        workers = [asyncio.create_task(worker(session)) for _ in range(concurrency)]
        await asyncio.gather(*workers)
    return samples


# ── Workload: multi-turn ───────────────────────────────────────────────

# Sample user-turn texts — short and varied so each one tokenizes
# differently, but cheap to generate.
USER_TURNS = [
    "Tell me a fun fact about the moon.",
    "Roughly how big is it?",
    "What is it made of?",
    "Has anyone landed on it?",
    "What is the dark side like?",
    "How long does it take to orbit Earth?",
    "Why do we see phases?",
    "What is the tidal effect?",
    "Could humans live there?",
    "Does it have a magnetic field?",
]


def session_system_prompt(session_id: int, repeats: int = 12) -> str:
    """A per-session system prompt that's long enough to fill a page.

    Includes the session id so each session has a unique prefix and
    won't cross-contaminate cache hits between sessions.
    """
    return (
        f"You are a helpful encyclopedic assistant.  Session {session_id}. "
        f"Be concise.  Answer the user's question directly and stop. "
    ) * repeats


def build_multiturn_question_matrix(
    num_sessions: int,
    turns_per_session: int,
    seed: int,
) -> list[list[str]]:
    """Choose every question before async scheduling starts.

    Worker completion order must never consume or advance benchmark randomness.
    The nested list is indexed only by ``[session_id][turn]`` and is therefore
    identical at concurrency 1, 4, or 16 for one seed.
    """
    rng = random.Random(seed)
    return [
        [
            USER_TURNS[(rng.randrange(len(USER_TURNS)) + turn) % len(USER_TURNS)]
            for turn in range(turns_per_session)
        ]
        for _session_id in range(num_sessions)
    ]


def common_prefix_length(left: list[int], right: list[int]) -> int:
    """Return the exact token prefix shared by two sequences."""
    for index, (left_id, right_id) in enumerate(zip(left, right)):
        if left_id != right_id:
            return index
    return min(len(left), len(right))


def validate_committed_history_prefix(
    previous_prompt_ids: list[int],
    previous_output_ids: list[int],
    previous_kv_seq_len: int,
    next_prompt_ids: list[int],
) -> None:
    """Require the next turn to preserve every token committed into KV.

    The final sampled output token is commonly not committed yet, so derive the
    reusable output count from ``kv_seq_len`` instead of assuming all generated
    tokens belong to the cached key.
    """
    processed_outputs = previous_kv_seq_len - len(previous_prompt_ids)
    if not 0 <= processed_outputs <= len(previous_output_ids):
        raise ValueError(
            "kv_seq_len implies an invalid number of committed output tokens: "
            f"{processed_outputs}"
        )
    expected = previous_prompt_ids + previous_output_ids[:processed_outputs]
    shared = common_prefix_length(expected, next_prompt_ids)
    if shared != len(expected):
        expected_id = expected[shared]
        actual_id = (
            next_prompt_ids[shared] if shared < len(next_prompt_ids) else None
        )
        start = max(0, shared - 4)
        end = shared + 5
        raise AssertionError(
            "multiturn token history diverged at index "
            f"{shared}: expected token {expected_id}, got {actual_id}; "
            f"expected context={expected[start:end]}, "
            f"actual context={next_prompt_ids[start:end]}"
        )


def build_multiturn_fixture(
    samples: list[Sample],
    question_matrix: list[list[str]],
    seed: int,
    system_prompt_repeats: int,
) -> dict:
    """Serialize one canonical conversation history for later A/B replay."""
    by_key = {(sample.session_id, sample.turn): sample for sample in samples}
    sessions = []
    for session_id, questions in enumerate(question_matrix):
        turns = []
        for turn, question in enumerate(questions):
            sample = by_key[(session_id, turn)]
            turns.append(
                {
                    "user": question,
                    "assistant": sample.output_text,
                    "finish_reason": sample.finish_reason,
                }
            )
        sessions.append({"session_id": session_id, "turns": turns})
    return {
        "schema_version": 1,
        "seed": seed,
        "system_prompt_repeats": system_prompt_repeats,
        "num_sessions": len(question_matrix),
        "turns_per_session": len(question_matrix[0]) if question_matrix else 0,
        "sessions": sessions,
    }


def parse_multiturn_fixture(
    payload: dict,
    num_sessions: int,
    turns_per_session: int,
    system_prompt_repeats: int,
) -> tuple[list[list[str]], list[list[str]]]:
    """Validate a fixture and return its question and assistant matrices."""
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported multiturn fixture schema")
    expected = (num_sessions, turns_per_session, system_prompt_repeats)
    actual = (
        payload.get("num_sessions"),
        payload.get("turns_per_session"),
        payload.get("system_prompt_repeats"),
    )
    if actual != expected:
        raise ValueError(
            "multiturn fixture shape/config mismatch: "
            f"expected {expected}, got {actual}"
        )
    sessions = payload.get("sessions")
    if not isinstance(sessions, list) or len(sessions) != num_sessions:
        raise ValueError("multiturn fixture has invalid sessions")

    questions: list[list[str]] = []
    assistants: list[list[str]] = []
    for session_id, session in enumerate(sessions):
        if session.get("session_id") != session_id:
            raise ValueError("multiturn fixture session ids must be contiguous")
        turns = session.get("turns")
        if not isinstance(turns, list) or len(turns) != turns_per_session:
            raise ValueError("multiturn fixture has invalid turn count")
        session_questions: list[str] = []
        session_assistants: list[str] = []
        for turn in turns:
            user = turn.get("user")
            assistant = turn.get("assistant")
            if not isinstance(user, str) or not isinstance(assistant, str):
                raise ValueError("fixture user/assistant content must be strings")
            session_questions.append(user)
            session_assistants.append(assistant)
        questions.append(session_questions)
        assistants.append(session_assistants)
    return questions, assistants


def write_multiturn_fixture(path: Path, payload: dict) -> None:
    """Write one complete fixture atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


async def workload_multiturn(
    base_url: str,
    num_sessions: int,
    turns_per_session: int,
    concurrency: int,
    max_tokens: int,
    question_matrix: list[list[str]],
    system_prompt_repeats: int = 12,
    assistant_history: list[list[str]] | None = None,
) -> list[Sample]:
    """N sessions of M turns each.  Sessions run concurrently; turns
    within a session are sequential because turn k's prompt embeds the
    assistant response from turn k-1.
    """
    queue: asyncio.Queue = asyncio.Queue()
    for sid in range(num_sessions):
        queue.put_nowait(sid)
    samples: list[Sample] = []
    async def session_runner(session):
        while True:
            try:
                sid = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            messages: list[dict] = [
                {
                    "role": "system",
                    "content": session_system_prompt(sid, system_prompt_repeats),
                }
            ]
            for turn in range(turns_per_session):
                user_msg = question_matrix[sid][turn]
                messages.append({"role": "user", "content": user_msg})
                text, usage, t_start, t_first, t_end, finish_reason = await stream_chat(
                    session, base_url, messages, max_tokens
                )
                samples.append(
                    Sample(
                        workload="multiturn",
                        turn=turn,
                        session_id=sid,
                        prompt_tokens=usage.get("prompt_tokens", 0),
                        cache_hit_tokens=usage.get("cache_hit_tokens", 0),
                        completion_tokens=usage.get("completion_tokens", 0),
                        start_time=t_start,
                        first_token_time=t_first,
                        end_time=t_end,
                        prompt_preview=user_msg,
                        output_text=text,
                        finish_reason=finish_reason,
                        expected_output_text=(
                            assistant_history[sid][turn]
                            if assistant_history is not None
                            else None
                        ),
                    )
                )
                # A/B replay uses the canonical fixture answer even when this
                # run's diagnostic output differs, keeping later prompts equal.
                history_text = (
                    assistant_history[sid][turn]
                    if assistant_history is not None
                    else text
                )
                messages.append({"role": "assistant", "content": history_text})

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=300),
    ) as session:
        workers = [
            asyncio.create_task(session_runner(session)) for _ in range(concurrency)
        ]
        await asyncio.gather(*workers)
    return samples


# ── Reporting ──────────────────────────────────────────────────────────


def percentile(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(int(p * len(xs)), len(xs) - 1)]


def build_json_report(
    samples: list[Sample],
    workload: str,
    wall_time: float,
    parameters: dict,
) -> dict:
    """Serialize one cache trial for repeated-run aggregation."""
    total_prompt = sum(sample.prompt_tokens for sample in samples)
    total_hit = sum(sample.cache_hit_tokens for sample in samples)
    total_generated = sum(sample.completion_tokens for sample in samples)
    ttfts = [sample.ttft for sample in samples]
    latencies = [sample.latency for sample in samples]
    fixture_samples = [
        sample for sample in samples if sample.matches_fixture is not None
    ]

    per_turn = {}
    if workload == "multiturn":
        for turn in sorted({sample.turn for sample in samples}):
            turn_samples = [sample for sample in samples if sample.turn == turn]
            prompt_tokens = sum(sample.prompt_tokens for sample in turn_samples)
            hit_tokens = sum(sample.cache_hit_tokens for sample in turn_samples)
            per_turn[str(turn)] = {
                "requests": len(turn_samples),
                "prompt_tokens": prompt_tokens,
                "cache_hit_tokens": hit_tokens,
                "cache_hit_rate": hit_tokens / max(1, prompt_tokens),
                "ttft_p50_ms": statistics.median(
                    [sample.ttft for sample in turn_samples]
                ) * 1000,
            }

    return {
        "schema_version": 1,
        "benchmark": "cache",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "parameters": parameters,
        "summary": {
            "requests": len(samples),
            "wall_time_seconds": wall_time,
            "throughput_requests_per_second": len(samples) / wall_time,
            "generation_tokens_per_second": total_generated / wall_time,
            "ttft_p50_ms": statistics.median(ttfts) * 1000,
            "ttft_p99_ms": percentile(ttfts, 0.99) * 1000,
            "latency_p50_ms": statistics.median(latencies) * 1000,
            "latency_p99_ms": percentile(latencies, 0.99) * 1000,
            "prompt_tokens": total_prompt,
            "cache_hit_tokens": total_hit,
            "cache_hit_rate": total_hit / max(1, total_prompt),
            "fixture_output_differences": sum(
                sample.matches_fixture is False for sample in fixture_samples
            ),
        },
        "per_turn": per_turn,
    }


def write_json_report(path: Path, report_payload: dict) -> None:
    """Write a complete trial artifact atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(report_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def report(
    samples: list[Sample],
    workload: str,
    wall_time: float,
    group_labels: dict[int, str] | None = None,
    show_samples: int = 3,
) -> None:
    if not samples:
        print("No samples!")
        return
    total_prompt = sum(s.prompt_tokens for s in samples)
    total_hit = sum(s.cache_hit_tokens for s in samples)
    total_gen = sum(s.completion_tokens for s in samples)
    hit_rate = total_hit / max(1, total_prompt)
    ttfts = [s.ttft for s in samples]
    lats = [s.latency for s in samples]

    print(f"\n{'=' * 64}")
    print(f"  Workload          : {workload}")
    print(f"  Requests          : {len(samples)}")
    print(f"  Wall time         : {wall_time:.2f} s")
    print(f"  Throughput        : {len(samples) / wall_time:6.2f} req/s")
    print(f"  Gen tok/s         : {total_gen / wall_time:6.0f}")
    print(f"  TTFT p50 / p99    : {statistics.median(ttfts)*1000:5.0f} ms / "
          f"{percentile(ttfts, 0.99)*1000:5.0f} ms")
    print(f"  Latency p50 / p99 : {statistics.median(lats)*1000:5.0f} ms / "
          f"{percentile(lats, 0.99)*1000:5.0f} ms")
    print(f"  Prompt tokens     : {total_prompt}")
    print(f"  Cache-hit tokens  : {total_hit}")
    print(f"  Cache hit rate    : {hit_rate * 100:.1f}%")
    print(f"{'=' * 64}")

    if workload == "multiturn":
        # Show per-turn cache-hit rate so we can see the curve climb.
        by_turn: dict[int, list[Sample]] = {}
        for s in samples:
            by_turn.setdefault(s.turn, []).append(s)
        print("\n  Per-turn breakdown:")
        print("    turn   N   prompt_tok    hit_tok   hit_rate   TTFT_p50")
        for turn in sorted(by_turn):
            ss = by_turn[turn]
            tp = sum(s.prompt_tokens for s in ss)
            th = sum(s.cache_hit_tokens for s in ss)
            mid_ttft = statistics.median([s.ttft for s in ss])
            print(
                f"    {turn:>4}  {len(ss):>3}  {tp:>10}  {th:>9}  "
                f"{100 * th / max(1, tp):>7.1f}%  {mid_ttft*1000:>7.0f} ms"
            )
        fixture_samples = [
            sample for sample in samples if sample.matches_fixture is not None
        ]
        if fixture_samples:
            mismatches = sum(
                sample.matches_fixture is False for sample in fixture_samples
            )
            print(
                f"\n  Fixture output differences: {mismatches}/"
                f"{len(fixture_samples)} (diagnostic only)"
            )

    if workload == "shared":
        by_grp: dict[int, list[Sample]] = {}
        for s in samples:
            by_grp.setdefault(s.turn, []).append(s)
        # Recover the group label (from PromptSpec) — passed via the
        # group_labels mapping if any; otherwise the integer id is fine.
        labels = group_labels or {}
        if len(by_grp) > 1:
            print("\n  Per-group breakdown:")
            print(
                "     grp  label                          N   prompt_tok    "
                "hit_tok   hit_rate   TTFT_p50"
            )
            for g in sorted(by_grp):
                ss = sorted(by_grp[g], key=lambda s: s.session_id)
                tp = sum(s.prompt_tokens for s in ss)
                th = sum(s.cache_hit_tokens for s in ss)
                mid_ttft = statistics.median([s.ttft for s in ss])
                label = labels.get(g, f"group_{g}")
                print(
                    f"    {g:>4}  {label[:28]:<28}  {len(ss):>3}  {tp:>10}  "
                    f"{th:>9}  {100 * th / max(1, tp):>7.1f}%  "
                    f"{mid_ttft*1000:>7.0f} ms"
                )

    selected: list[Sample] = []
    if show_samples > 0 and workload == "multiturn":
        #session with smallest id
        session_id = min(sample.session_id for sample in samples)
        conversation = sorted(
            (sample for sample in samples if sample.session_id == session_id),
            key=lambda sample: sample.turn,
        )
        selected = [
            #select evenly in conversation turns
            conversation[index]
            for index in evenly_spaced_indices(len(conversation), show_samples)
        ]
    elif show_samples > 0:
        #sample.turn is group id for shared workload; pick the first group and show its samples
        first_group = min(sample.turn for sample in samples)
        group = sorted(
            (sample for sample in samples if sample.turn == first_group),
            #sort by cache hit tokens first, then session id to break ties
            # A → (500, 3)
            # B → (0,   2)
            # C → (500, 1)
            # B: hit=0,   session=2
            # C: hit=500, session=1
            # A: hit=500, session=3
            key=lambda sample: (sample.cache_hit_tokens, sample.session_id),
        )
        selected = [
            group[index]
            for index in evenly_spaced_indices(len(group), show_samples)
        ]

    # Example terminal output (shared uses "group=0 request=0" as the label):
    #   Cache diagnostic samples (3):
    #
    #   [1] session=0 turn=0
    #       hit=0/128 completion_tokens=16
    #       finish_reason='stop'
    #       Prompt: The first user message ...
    #       Output: The model response ...
    #
    # Later samples show other turns or requests selected from the same session/group.
    print_diagnostic_samples(
        [
            DiagnosticSample(
                label=(
                    f"session={sample.session_id} turn={sample.turn}"
                    if workload == "multiturn"
                    else f"group={sample.turn} request={sample.session_id}"
                ),
                prompt=sample.prompt_preview,
                output=sample.output_text,
                details=(
                    f"hit={sample.cache_hit_tokens}/{sample.prompt_tokens} "
                    f"completion_tokens={sample.completion_tokens}",
                    f"finish_reason={sample.finish_reason!r}",
                ),
            )
            for sample in selected
        ],
        title="Cache diagnostic samples",
    )


# ── Main ───────────────────────────────────────────────────────────────


def main() -> None:
    p = argparse.ArgumentParser(
        description="Cache effectiveness benchmark (shared prefix / multi-turn)",
    )
    p.add_argument("--base-url", default="http://localhost:8001")
    p.add_argument(
        "--workload",
        choices=["shared", "multiturn"],
        required=True,
        help="shared: K groups, each with a synthetic shared prefix "
        "and N unique tails.  multiturn: many sessions, each with a "
        "growing conversation.",
    )
    p.add_argument("--concurrency", type=positive_int, default=8)
    p.add_argument(
        "--max-tokens",
        type=positive_int,
        default=64,
        help="Max generation length per request.  Lower values shift "
        "the bench toward prefill-dominated (where cache wins are "
        "biggest).",
    )
    # shared-specific
    p.add_argument(
        "--num-groups",
        type=positive_int,
        default=10,
        help="shared workload: number of independent groups (each "
        "with its own shared prefix).",
    )
    p.add_argument(
        "--questions-per-group",
        type=positive_int,
        default=10,
        help="shared workload: questions per group, all sharing that "
        "group's prefix.",
    )
    p.add_argument(
        "--shared-prefix-len",
        type=positive_int,
        default=500,
        help="shared workload: target tokens in each group's prefix.",
    )
    p.add_argument(
        "--question-len",
        type=non_negative_int,
        default=0,
        help="shared workload: target tokens per unique question tail "
        "(0 = use the bare canned question, ~5–10 tokens).",
    )
    # multiturn-specific
    p.add_argument("--num-sessions", type=positive_int, default=16)
    p.add_argument("--turns-per-session", type=positive_int, default=5)
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed used before dispatch to precompute every session/turn question.",
    )
    p.add_argument(
        "--multiturn-system-prompt-repeats",
        type=positive_int,
        default=12,
        help="Repeat count for the per-session system prompt (12 is >256 "
        "tokens with the local Qwen3 tokenizer).",
    )
    fixture_group = p.add_mutually_exclusive_group()
    fixture_group.add_argument(
        "--multiturn-fixture-in",
        type=Path,
        help="Replay fixed user/assistant histories from this JSON fixture.",
    )
    fixture_group.add_argument(
        "--multiturn-fixture-out",
        type=Path,
        help="Write this run's completed histories as a canonical JSON fixture.",
    )
    p.add_argument(
        "--output-json",
        type=Path,
        help="Optional structured result path for repeated-trial aggregation.",
    )
    p.add_argument(
        "--show-samples",
        type=non_negative_int,
        default=3,
        help="Number of diagnostic prompt/output samples to print (0 disables them).",
    )
    args = p.parse_args()

    print(f"  Server      : {args.base_url}")
    print(f"  Workload    : {args.workload}")
    if args.workload == "shared":
        print(f"  Groups      : {args.num_groups}")
        print(f"  Qs/group    : {args.questions_per_group}")
        print(f"  Prefix len  : ~{args.shared_prefix_len} tokens")
        print(f"  Question len: ~{args.question_len or '<bare>'} tokens")
    else:  # multiturn
        print(f"  Sessions    : {args.num_sessions}")
        print(f"  Turns       : {args.turns_per_session}")
        print(f"  Seed        : {args.seed}")
        print(f"  Sys repeats : {args.multiturn_system_prompt_repeats}")
    print(f"  Concurrency : {args.concurrency}")
    print(f"  Max tokens  : {args.max_tokens}")

    t0 = time.perf_counter()
    if args.workload == "shared":
        prompts = build_synthetic_prompts(
            args.num_groups,
            args.questions_per_group,
            args.shared_prefix_len,
            args.question_len,
        )
        group_labels = {p.group_id: p.group_label for p in prompts}
        samples = asyncio.run(
            workload_shared(
                args.base_url,
                prompts,
                args.concurrency,
                args.max_tokens,
            )
        )
    else:  # multiturn
        group_labels = None
        assistant_history = None
        if args.multiturn_fixture_in is not None:
            fixture_payload = json.loads(
                args.multiturn_fixture_in.read_text(encoding="utf-8")
            )
            question_matrix, assistant_history = parse_multiturn_fixture(
                fixture_payload,
                args.num_sessions,
                args.turns_per_session,
                args.multiturn_system_prompt_repeats,
            )
        else:
            question_matrix = build_multiturn_question_matrix(
                args.num_sessions,
                args.turns_per_session,
                args.seed,
            )
        samples = asyncio.run(
            workload_multiturn(
                args.base_url,
                args.num_sessions,
                args.turns_per_session,
                args.concurrency,
                args.max_tokens,
                question_matrix,
                args.multiturn_system_prompt_repeats,
                assistant_history,
            )
        )
        if args.multiturn_fixture_out is not None:
            write_multiturn_fixture(
                args.multiturn_fixture_out,
                build_multiturn_fixture(
                    samples,
                    question_matrix,
                    args.seed,
                    args.multiturn_system_prompt_repeats,
                ),
            )
    wall_time = time.perf_counter() - t0
    report(samples, args.workload, wall_time, group_labels, args.show_samples)
    if args.output_json is not None:
        parameters = {
            "base_url": args.base_url,
            "workload": args.workload,
            "concurrency": args.concurrency,
            "max_tokens": args.max_tokens,
            "num_groups": args.num_groups,
            "questions_per_group": args.questions_per_group,
            "shared_prefix_len": args.shared_prefix_len,
            "question_len": args.question_len,
            "num_sessions": args.num_sessions,
            "turns_per_session": args.turns_per_session,
            "seed": args.seed,
            "multiturn_system_prompt_repeats": (
                args.multiturn_system_prompt_repeats
            ),
            "multiturn_fixture_in": (
                str(args.multiturn_fixture_in)
                if args.multiturn_fixture_in is not None
                else None
            ),
        }
        write_json_report(
            args.output_json,
            build_json_report(samples, args.workload, wall_time, parameters),
        )


if __name__ == "__main__":
    main()
