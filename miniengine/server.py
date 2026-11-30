"""
OpenAI-compatible HTTP server.

Endpoints:
  POST /v1/chat/completions   — chat completion (streaming & non-streaming)
  GET  /v1/models             — list available models
  GET  /health                — liveness check

The server is intentionally thin — it only translates HTTP ↔ internal
Request objects.  All scheduling and model logic lives elsewhere.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass
from typing import AsyncGenerator, Callable, Protocol

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from miniengine.config import SamplingConfig, validate_runtime_configs
from miniengine.core import (
    KV_CAPACITY_EXHAUSTED,
    REQUEST_TOO_LARGE,
    Request,
    RequestTooLargeError,
    TokenOutput,
)
from miniengine.engine import Engine
from miniengine.scheduler import Scheduler

logger = logging.getLogger(__name__)

class IncrementalTextDecoder(Protocol):
    def step(self, token_id: int) -> str | None: ...


class ResponseEngine(Protocol):
    def create_incremental_decoder(self) -> IncrementalTextDecoder: ...
    def decode_tokens(self, token_ids: list[int]) -> str: ...


@dataclass(frozen=True)
class Runtime:
    """One fully wired serving instance owned by the FastAPI application."""

    engine: Engine
    scheduler: Scheduler
    model_id: str


def _runtime_or_none(target_app: FastAPI) -> Runtime | None:
    """Read Starlette's public state container without masking bad values."""
    try:
        runtime = target_app.state.runtime
    except AttributeError:
        return None
    if runtime is not None and not isinstance(runtime, Runtime):
        raise TypeError("app.state.runtime must be a Runtime instance")
    return runtime



def install_runtime(runtime: Runtime) -> None:
    """Install the process runtime before the ASGI lifespan starts."""
    validate_runtime_configs(
        runtime.engine.config, runtime.scheduler.config
    )
    app.state.runtime = runtime


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Tie the scheduler thread to the HTTP application's lifetime."""
    runtime = _runtime_or_none(app)
    if runtime is None:
        yield
        return
    runtime.scheduler.start()
    try:
        yield
    finally:
        runtime.scheduler.stop()


# ── FastAPI app ─────────────────────────────────────────────────────────

app = FastAPI(title="MiniEngine", version="0.1.0", lifespan=lifespan)


def _require_runtime(target_app: FastAPI = app) -> Runtime:
    """Return the initialized serving runtime or reject premature traffic."""
    runtime = _runtime_or_none(target_app)
    if runtime is None:
        raise HTTPException(status_code=503, detail="service is not initialized")
    return runtime

# ── Request / Response schemas (OpenAI-compatible subset) ───────────────


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = ""
    messages: list[ChatMessage]
    #ge: greater than or equal to, gt: greater than, le: less than or equal to
    max_tokens: int | None = Field(default=256, ge=1)
    temperature: float | None = Field(default=None, ge=0)
    top_p: float | None = Field(default=None, gt=0, le=1)
    top_k: int | None = Field(default=None, ge=0)
    repetition_penalty: float | None = Field(default=None, gt=0)
    # Kept false for normal chat.  The serving benchmark enables it to make
    # every request execute an exactly controlled number of decode steps.
    ignore_eos: bool = False
    stream: bool = False


# ── Endpoints ───────────────────────────────────────────────────────────


def validate_sampling_overrides(
    raw: ChatCompletionRequest, config: SamplingConfig
) -> None:
    """Reject request-level sampling changes without silently ignoring them."""
    for field in ("temperature", "top_p", "top_k", "repetition_penalty"):
        requested = getattr(raw, field)
        configured = getattr(config, field)
        if requested is not None and requested != configured:
            raise HTTPException(
                status_code=422,
                detail=f"{field} is fixed by this service at {configured}",
            )


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/v1/models")
async def list_models():
    runtime = _require_runtime()
    return {
        "object": "list",
        "data": [
            {
                "id": runtime.model_id,
                "object": "model",
                "owned_by": "miniengine",
                "sampling_config": asdict(runtime.engine.sampling_config),
                "engine_config": asdict(runtime.engine.config),
                "scheduler_config": asdict(runtime.scheduler.config),
            }
        ],
    }


@app.get("/cache_stats")
async def cache_stats():
    """Expose server-wide prefix-cache ownership and effectiveness counters."""
    runtime = _require_runtime()
    stats = runtime.engine.prefix_cache_stats()
    if stats is None:
        return {"enabled": False}
    return {"enabled": True, **asdict(stats)}


@app.post("/v1/chat/completions")
async def chat_completions(raw: ChatCompletionRequest):
    runtime = _require_runtime()
    validate_sampling_overrides(raw, runtime.engine.sampling_config)

    # Tokenize the conversation using the model's chat template
    messages = [{"role": m.role, "content": m.content} for m in raw.messages]
    input_ids = runtime.engine.tokenize_messages(messages)

    req = Request(
        request_id=str(uuid.uuid4()),
        input_ids=input_ids,
        max_new_tokens=raw.max_tokens if raw.max_tokens is not None else 256,
        ignore_eos=raw.ignore_eos,
    )
    try:
        runtime.scheduler.add_request(req)
    except RequestTooLargeError as exc:
        raise HTTPException(
            #422： Unprocessable Entity
            status_code=422,
            detail={
                "code": REQUEST_TOO_LARGE,
                "message": str(exc),
                "required_pages": exc.required_pages,
                "usable_pages": exc.usable_pages,
                "request_id": req.request_id,
            },
        ) from exc

    if raw.stream:
        return StreamingResponse(
            _stream_response(
                req,
                raw.model or runtime.model_id,
                runtime.engine,
                runtime.scheduler.cancel_request,
            ),
            media_type="text/event-stream",
        )

    # Non-streaming: collect full response
    full_text = await _collect_full_response(
        req, runtime.engine, runtime.scheduler.cancel_request
    )
    return _make_completion_response(
        req, raw.model or runtime.model_id, full_text
    )


# ── Streaming helpers ───────────────────────────────────────────────────


async def _stream_response(
    req: Request,
    model: str,
    response_engine: ResponseEngine,
    cancel_request: Callable[[str], bool] | None = None,
) -> AsyncGenerator[str, None]:
    """Yield SSE chunks as tokens arrive from the scheduler."""
    loop = asyncio.get_event_loop()
    decoder = None
    terminal = False
    try:
        while True:
            output: TokenOutput = await loop.run_in_executor(
                None, req.token_queue.get
            )
            if output.error is not None:
                terminal = True
                error = {
                    "error": {
                        "message": output.error,
                        "type": "server_error",
                        "request_id": req.request_id,
                    }
                }
                if output.error_code is not None:
                    error["error"]["code"] = output.error_code
                yield f"data: {json.dumps(error)}\n\n"
                yield "data: [DONE]\n\n"
                return
            if output.finished:
                terminal = True
                chunk = _make_stream_chunk(
                    req.request_id,
                    model,
                    content="",
                    finish_reason="length" if req.is_finished else "stop",
                    usage=_usage_for(req),
                )
                yield f"data: {json.dumps(chunk)}\n\n"
                yield "data: [DONE]\n\n"
                return
            if decoder is None:
                decoder = response_engine.create_incremental_decoder()
            text = decoder.step(output.token_id)
            if text is None:
                continue
            chunk = _make_stream_chunk(req.request_id, model, content=text)
            yield f"data: {json.dumps(chunk)}\n\n"
    finally:
        if not terminal and cancel_request is not None:
            cancel_request(req.request_id)


async def _collect_full_response(
    req: Request,
    response_engine: ResponseEngine,
    cancel_request: Callable[[str], bool] | None = None,
) -> str:
    """Block until the request finishes and return the full text."""
    loop = asyncio.get_event_loop()
    terminal = False
    try:
        while True:
            output: TokenOutput = await loop.run_in_executor(
                None, req.token_queue.get
            )
            if output.error is not None:
                terminal = True
                if output.error_code == KV_CAPACITY_EXHAUSTED:
                    raise HTTPException(
                        status_code=503,
                        detail={
                            "code": output.error_code,
                            "message": output.error,
                            "request_id": req.request_id,
                        },
                    )
                raise HTTPException(status_code=500, detail=output.error)
            if output.finished:
                terminal = True
                break
    finally:
        if not terminal and cancel_request is not None:
            cancel_request(req.request_id)
    return response_engine.decode_tokens(req.output_ids)


# ── Response builders ───────────────────────────────────────────────────


def _make_stream_chunk(
    request_id: str,
    model: str,
    content: str,
    finish_reason: str | None = None,
    usage: dict[str, int] | None = None,
) -> dict:
    chunk = {
        "id": f"chatcmpl-{request_id}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": {"content": content} if content else {},
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        chunk["usage"] = usage
    return chunk


def _usage_for(req: Request) -> dict[str, int]:
    return {
        "prompt_tokens": req.num_prompt_tokens,
        "completion_tokens": req.num_output_tokens,
        "total_tokens": req.num_prompt_tokens + req.num_output_tokens,
        "cache_hit_tokens": req.cache_hit_tokens,
    }


def _make_completion_response(req: Request, model: str, text: str) -> dict:
    return {
        "id": f"chatcmpl-{req.request_id}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "length" if req.is_finished else "stop",
            }
        ],
        "usage": _usage_for(req),
    }
