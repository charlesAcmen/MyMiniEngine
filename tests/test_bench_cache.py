"""Determinism and token-prefix helpers for the cache benchmark."""

from __future__ import annotations

import asyncio
import unittest
from unittest.mock import patch

from benchmark.bench_cache import (
    USER_TURNS,
    build_multiturn_fixture,
    build_multiturn_question_matrix,
    parse_multiturn_fixture,
    stream_chat,
    validate_committed_history_prefix,
    workload_multiturn,
)


class _FakeResponse:
    def __init__(
        self,
        *,
        status: int = 200,
        body: str = "",
        lines: list[bytes] | None = None,
    ) -> None:
        self.status = status
        self._body = body
        self.content = self._iter_lines(lines or [])

    @staticmethod
    async def _iter_lines(lines: list[bytes]):
        for line in lines:
            yield line

    async def text(self) -> str:
        return self._body

    async def __aenter__(self):
        return self

    async def __aexit__(self, _exc_type, _exc, _traceback) -> None:
        return None


class _FakeSession:
    def __init__(self, response: _FakeResponse) -> None:
        self.response = response

    def post(self, _url: str, *, json: dict) -> _FakeResponse:
        return self.response


class CacheBenchmarkHTTPTests(unittest.TestCase):
    _messages = [{"role": "user", "content": "hello"}]

    def _run(self, response: _FakeResponse):
        return asyncio.run(
            stream_chat(
                _FakeSession(response),
                "http://unused",
                self._messages,
                8,
            )
        )

    def test_non_200_http_response_is_reported_with_bounded_body(self) -> None:
        body = (
            '{"detail":{"code":"REQUEST_TOO_LARGE",'
            '"message":"prompt does not fit"}}'
        )

        with self.assertRaisesRegex(
            RuntimeError,
            r"HTTP 422: .*REQUEST_TOO_LARGE.*prompt does not fit",
        ):
            self._run(_FakeResponse(status=422, body=body))

    def test_sse_error_preserves_structured_diagnostics(self) -> None:
        event = (
            b'data: {"error":{"message":"KV pool exhausted",'
            b'"code":"KV_CAPACITY_EXHAUSTED","type":"server_error",'
            b'"request_id":"req-7"}}\n\n'
        )

        with self.assertRaises(RuntimeError) as raised:
            self._run(_FakeResponse(lines=[event]))

        message = str(raised.exception)
        self.assertIn("KV pool exhausted", message)
        self.assertIn("code='KV_CAPACITY_EXHAUSTED'", message)
        self.assertIn("type='server_error'", message)
        self.assertIn("request_id='req-7'", message)

    def test_malformed_sse_json_is_reported(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "Malformed SSE JSON"):
            self._run(_FakeResponse(lines=[b"data: {not-json}\n\n"]))

    def test_missing_sse_choice_is_reported(self) -> None:
        with self.assertRaisesRegex(
            RuntimeError,
            r"Malformed SSE payload: missing choices\[0\]",
        ):
            self._run(_FakeResponse(lines=[b'data: {"usage": {}}\n\n']))


class CacheBenchmarkDeterminismTests(unittest.TestCase):
    def test_same_seed_rebuilds_identical_matrix(self) -> None:
        first = build_multiturn_question_matrix(16, 7, 42)
        second = build_multiturn_question_matrix(16, 7, 42)

        self.assertEqual(first, second)
        self.assertEqual(len(first), 16)
        self.assertTrue(all(len(session) == 7 for session in first))
        self.assertTrue(
            all(question in USER_TURNS for session in first for question in session)
        )

    def test_different_seed_changes_matrix(self) -> None:
        self.assertNotEqual(
            build_multiturn_question_matrix(16, 7, 42),
            build_multiturn_question_matrix(16, 7, 43),
        )

    def test_worker_concurrency_does_not_change_question_assignment(self) -> None:
        matrix = build_multiturn_question_matrix(8, 4, 42)

        async def fake_stream_chat(_session, _base_url, messages, _max_tokens):
            user_text = messages[-1]["content"]
            # Vary completion order without consulting or mutating randomness.
            await asyncio.sleep((len(user_text) % 3) * 0.0001)
            now = asyncio.get_running_loop().time()
            return "fixed answer", {}, now, now, now, "stop"

        async def run(concurrency: int):
            return await workload_multiturn(
                "http://unused",
                8,
                4,
                concurrency,
                1,
                matrix,
                12,
            )

        with patch("benchmark.bench_cache.stream_chat", new=fake_stream_chat):
            serial = asyncio.run(run(1))
            parallel = asyncio.run(run(4))

        assignment = lambda samples: sorted(
            (sample.session_id, sample.turn, sample.prompt_preview)
            for sample in samples
        )
        self.assertEqual(assignment(serial), assignment(parallel))
        self.assertEqual(
            assignment(serial),
            [
                (session_id, turn, matrix[session_id][turn])
                for session_id in range(8)
                for turn in range(4)
            ],
        )

    def test_committed_history_accepts_only_processed_output_prefix(self) -> None:
        validate_committed_history_prefix(
            [1, 2, 3],
            [4, 5],
            previous_kv_seq_len=4,
            next_prompt_ids=[1, 2, 3, 4, 99],
        )

    def test_committed_history_reports_first_token_divergence(self) -> None:
        with self.assertRaisesRegex(
            AssertionError,
            r"index 3: expected token 4, got 8",
        ):
            validate_committed_history_prefix(
                [1, 2, 3],
                [4, 5],
                previous_kv_seq_len=5,
                next_prompt_ids=[1, 2, 3, 8, 5],
            )

    def test_fixture_round_trip_preserves_every_session_turn(self) -> None:
        matrix = build_multiturn_question_matrix(2, 2, 42)
        from benchmark.bench_cache import Sample

        samples = [
            Sample(
                workload="multiturn",
                turn=turn,
                session_id=session_id,
                prompt_tokens=1,
                cache_hit_tokens=0,
                completion_tokens=1,
                start_time=0,
                first_token_time=0,
                end_time=1,
                output_text=f"answer-{session_id}-{turn}",
                finish_reason="stop",
            )
            for session_id in range(2)
            for turn in range(2)
        ]
        payload = build_multiturn_fixture(samples, matrix, 42, 12)

        questions, assistants = parse_multiturn_fixture(payload, 2, 2, 12)

        self.assertEqual(questions, matrix)
        self.assertEqual(
            assistants,
            [["answer-0-0", "answer-0-1"], ["answer-1-0", "answer-1-1"]],
        )

    def test_fixture_history_is_used_even_when_live_output_differs(self) -> None:
        matrix = [["question zero", "question one"]]
        fixture_answers = [["canonical zero", "canonical one"]]
        observed_messages: list[list[dict]] = []

        async def fake_stream_chat(_session, _base_url, messages, _max_tokens):
            observed_messages.append([dict(message) for message in messages])
            now = asyncio.get_running_loop().time()
            return "different live output", {}, now, now, now, "stop"

        with patch("benchmark.bench_cache.stream_chat", new=fake_stream_chat):
            samples = asyncio.run(
                workload_multiturn(
                    "http://unused",
                    1,
                    2,
                    1,
                    1,
                    matrix,
                    12,
                    fixture_answers,
                )
            )

        self.assertEqual(
            observed_messages[1][-2],
            {"role": "assistant", "content": "canonical zero"},
        )
        self.assertTrue(all(sample.matches_fixture is False for sample in samples))


if __name__ == "__main__":
    unittest.main()
