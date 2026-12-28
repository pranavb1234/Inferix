"""Serves the chat API, streaming, cancellation, metrics, and playground."""

import asyncio
import json
import time
import uuid
from concurrent.futures import Future
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from inferix import __version__
from inferix.backends.cuda_decode import require_cuda
from inferix.config import ModelConfig, ServerConfig
from inferix.engine.batching import BatchedRuntime, QueueFull
from inferix.engine.runtime import ChatMessage, GenerationRequest, GenerationResult, QwenRuntime
from inferix.server.lifecycle import RequestRecord, RequestRegistry, RequestStatus
from inferix.server.metrics import MetricsRecorder

PLAYGROUND = Path(__file__).with_name("playground")


class BatchedStreamResponse(StreamingResponse):
    """Signal the worker even if the socket closes before the first yield."""

    def __init__(self, content, registry: RequestRegistry, record: RequestRecord) -> None:
        super().__init__(
            content,
            media_type="text/event-stream",
            headers={
                "X-Request-ID": record.request_id,
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )
        self.registry = registry
        self.record = record

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.registry.cancel(self.record.request_id)



class ChatMessageInput(BaseModel):
    """OpenAI-compatible, text-only input message."""

    role: str
    content: str


class ChatCompletionInput(BaseModel):
    """Subset of the OpenAI chat completion request supported by this milestone."""

    model: Optional[str] = None
    messages: list[ChatMessageInput]
    max_tokens: int = Field(default=128, ge=1, le=4096)
    temperature: float = Field(default=0.7, ge=0)
    top_p: float = Field(default=0.9, gt=0, le=1)
    stream: bool = False


def create_app(config: Optional[ServerConfig] = None, runtime: Optional[Any] = None) -> FastAPI:
    """Create an Inferix API application with immutable runtime configuration."""
    active_config = config or ServerConfig()
    model_config = ModelConfig(
        model_id=active_config.model_id,
        device=active_config.device,
        dtype=active_config.dtype,
        model_impl=active_config.model_impl,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if active_config.kv_attention == "metal-direct" and active_config.batch_size < 2:
            raise ValueError("Direct attention requires a batch size of at least 2")
        if active_config.model_impl == "native" and active_config.batch_size < 2:
            raise ValueError("Native Qwen3 requires a batch size of at least 2")
        if active_config.cuda_graphs:
            if active_config.batch_size < 2:
                raise ValueError("CUDA Graph decode requires a batch size of at least 2")
            require_cuda(active_config.device)
        if runtime is None and active_config.batch_size > 1:
            batched = BatchedRuntime(
                model_config,
                active_config.batch_size,
                active_config.queue_size,
                paged=active_config.kv_cache == "paged",
                indexed_gather=active_config.kv_gather == "indexed",
                direct_attention=(
                    None if active_config.kv_attention == "auto"
                    else active_config.kv_attention == "metal-direct"
                ),
                speculate=active_config.speculate,
                cuda_graphs=active_config.cuda_graphs,
                prefix_cache_pages=active_config.prefix_cache_pages,
                prefill_chunk_size=active_config.prefill_chunk_size,
                mixed_prefill=active_config.mixed_prefill,
                kv_capacity_pages=active_config.kv_capacity_pages,
            )
            app.state.runtime = batched
            try:
                yield
            finally:
                await run_in_threadpool(batched.close)
        else:
            yield

    app = FastAPI(title="Inferix", version=__version__, lifespan=lifespan)
    app.state.config = active_config
    app.state.requests = RequestRegistry()
    app.state.metrics = MetricsRecorder(active_config.metrics_path)
    app.state.runtime = runtime if runtime is not None else QwenRuntime(model_config)

    app.mount("/playground/assets", StaticFiles(directory=PLAYGROUND), name="playground-assets")

    @app.get("/", include_in_schema=False)
    async def playground() -> FileResponse:
        return FileResponse(PLAYGROUND / "index.html")

    @app.get("/playground/config", include_in_schema=False)
    async def playground_config() -> dict[str, object]:
        batched = isinstance(app.state.runtime, BatchedRuntime)
        return {
            "model": active_config.model_id,
            "device": active_config.device,
            "backend": (
                "Native batched decode" if batched and active_config.model_impl == "native"
                else "Batched decode" if batched else "Reference decode"
            ),
            "streaming": True,
        }

    @app.get("/health", tags=["system"])
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "inferix", "version": __version__}

    @app.get("/v1/models", tags=["models"])
    async def list_models() -> dict[str, object]:
        return {
            "object": "list",
            "data": [
                {
                    "id": active_config.model_id,
                    "object": "model",
                    "owned_by": "inferix",
                }
            ],
        }

    @app.post("/v1/chat/completions", tags=["chat"])
    async def create_chat_completion(request: ChatCompletionInput, response: Response) -> Any:
        backend = app.state.runtime
        if request.model is not None and request.model != active_config.model_id:
            raise HTTPException(status_code=404, detail=f"Model not loaded: {request.model}")
        try:
            generation_request = GenerationRequest(
                messages=tuple(
                    ChatMessage(role=message.role, content=message.content)
                    for message in request.messages
                ),
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
            )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

        completion_id = f"chatcmpl-{uuid.uuid4().hex}"
        created_at = int(time.time())
        record = app.state.requests.create(cancellable=request.stream)
        response.headers["X-Request-ID"] = record.request_id
        if request.stream and isinstance(backend, BatchedRuntime):
            return _open_batched_stream(
                backend, generation_request, app.state.requests, app.state.metrics, record,
                completion_id, created_at, active_config.model_id,
            )
        if request.stream:
            return StreamingResponse(
                _stream_chat_completion(
                    app.state.runtime,
                    generation_request,
                    completion_id,
                    created_at,
                    active_config.model_id,
                    app.state.requests,
                    app.state.metrics,
                    record.request_id,
                ),
                media_type="text/event-stream",
                headers={"X-Request-ID": record.request_id},
            )

        try:
            if isinstance(backend, BatchedRuntime):
                future = backend.submit(
                    generation_request, lambda: app.state.requests.start(record.request_id)
                )
                result = await asyncio.wrap_future(future)
            else:
                app.state.requests.start(record.request_id)
                result = await run_in_threadpool(backend.generate, generation_request)
        except (Exception, asyncio.CancelledError) as error:
            completed = app.state.requests.finish(record.request_id, failed=True)
            app.state.metrics.record(completed)
            if isinstance(error, QueueFull):
                raise HTTPException(status_code=503, detail=str(error)) from error
            if isinstance(error, ValueError):
                raise HTTPException(status_code=422, detail=str(error)) from error
            raise
        completed = app.state.requests.finish(
            record.request_id,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.generated_tokens,
        )
        app.state.metrics.record(completed)
        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created_at,
            "model": active_config.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result.text},
                    "finish_reason": result.finish_reason,
                }
            ],
            "usage": _usage(result),
        }

    @app.post("/v1/requests/{request_id}/cancel", tags=["requests"])
    async def cancel_request(request_id: str) -> dict[str, str]:
        record = app.state.requests.cancel(request_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Request is not cancellable")
        return {"id": record.request_id, "status": record.status.value}

    @app.get("/v1/metrics", tags=["system"])
    async def request_metrics() -> dict[str, dict[str, int]]:
        metrics = {"requests": app.state.requests.summary()}
        backend = app.state.runtime
        if isinstance(backend, BatchedRuntime):
            if backend.page_pool is not None:
                metrics["kv_cache"] = backend.page_pool.stats()
            if backend.kv_capacity_pages:
                metrics["kv_pressure"] = backend.kv_pressure_stats.copy()
            if backend.cuda_decode is not None:
                metrics["cuda_graphs"] = backend.cuda_decode.stats()
            if backend.speculate:
                metrics["speculation"] = backend.speculation_stats.copy()
            if backend.prefix_cache is not None:
                metrics["prefix_cache"] = backend.prefix_cache.stats()
            if backend.prefill_chunk_size:
                metrics["chunked_prefill"] = backend.prefill_stats.copy()
        return metrics

    return app


def _usage(result: GenerationResult) -> dict[str, object]:
    usage: dict[str, object] = {
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.generated_tokens,
        "total_tokens": result.prompt_tokens + result.generated_tokens,
    }
    if result.cached_prompt_tokens:
        usage["prompt_tokens_details"] = {"cached_tokens": result.cached_prompt_tokens}
    return usage


def _open_batched_stream(
    runtime: BatchedRuntime,
    request: GenerationRequest,
    registry: RequestRegistry,
    recorder: MetricsRecorder,
    record: RequestRecord,
    completion_id: str,
    created_at: int,
    model_id: str,
) -> StreamingResponse:
    loop = asyncio.get_running_loop()
    events: asyncio.Queue = asyncio.Queue()

    def on_text(text: str) -> None:
        if not record.cancel_event.is_set() and not loop.is_closed():
            registry.first_token(record.request_id)
            loop.call_soon_threadsafe(events.put_nowait, text)

    def completed(future: Future) -> None:
        error = future.exception()
        result = None if error else future.result()
        finished = registry.finish(
            record.request_id,
            prompt_tokens=result.prompt_tokens if result else None,
            completion_tokens=result.generated_tokens if result else None,
            failed=bool(error),
        )
        try:
            recorder.record(finished)
        finally:
            if not loop.is_closed():
                loop.call_soon_threadsafe(events.put_nowait, future)

    try:
        future = runtime.submit(
            request, lambda: registry.start(record.request_id),
            cancel_event=record.cancel_event, on_text=on_text,
        )
    except QueueFull as error:
        recorder.record(registry.finish(record.request_id, failed=True))
        raise HTTPException(status_code=503, detail=str(error)) from error
    future.add_done_callback(completed)

    async def stream():
        base = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created_at,
            "model": model_id,
        }
        while True:
            try:
                event = await asyncio.wait_for(events.get(), timeout=1.0)
            except asyncio.TimeoutError:
                # Also lets ASGI servers detect a dead socket while queued.
                yield ": keep-alive\n\n"
                continue
            if isinstance(event, str):
                if not record.cancel_event.is_set():
                    payload = {**base, "choices": [
                        {"index": 0, "delta": {"content": event}, "finish_reason": None}
                    ]}
                    yield f"data: {json.dumps(payload)}\n\n"
                continue
            if event.exception():
                error = event.exception()
                message = str(error) if isinstance(error, ValueError) else "Generation failed."
                yield f"data: {json.dumps({'error': {'message': message}})}\n\n"
            else:
                result = event.result()
                reason = (
                    "cancelled"
                    if record.status is RequestStatus.CANCELLED
                    else result.finish_reason
                )
                payload = {
                    **base,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": reason}],
                    "usage": _usage(result),
                }
                yield f"data: {json.dumps(payload)}\n\n"
            yield "data: [DONE]\n\n"
            return

    return BatchedStreamResponse(stream(), registry, record)


def _stream_chat_completion(
    runtime: Any,
    request: GenerationRequest,
    completion_id: str,
    created_at: int,
    model_id: str,
    registry: RequestRegistry,
    recorder: MetricsRecorder,
    request_id: str,
) -> Any:
    record = registry.start(request_id)
    try:
        chunks = () if record.cancel_event.is_set() else runtime.stream(
            request, record.cancel_event.is_set
        )
        for text in chunks:
            if text:
                registry.first_token(request_id)
            payload = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created_at,
                "model": model_id,
                "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(payload)}\n\n"
        finish_reason = "cancelled" if record.cancel_event.is_set() else "stop"
        finish = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created_at,
            "model": model_id,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        }
        yield f"data: {json.dumps(finish)}\n\n"
        yield "data: [DONE]\n\n"
    except Exception:
        completed = registry.finish(request_id, failed=True)
        recorder.record(completed)
        raise
    except GeneratorExit:
        registry.cancel(request_id)
        completed = registry.finish(request_id)
        recorder.record(completed)
        raise
    else:
        completed = registry.finish(request_id)
        recorder.record(completed)


app = create_app()
