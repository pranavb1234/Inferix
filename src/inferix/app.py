"""HTTP application factory for Inferix."""

import asyncio
import json
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from inferix import __version__
from inferix.batching import BatchedRuntime, QueueFull
from inferix.config import ModelConfig, ServerConfig
from inferix.cuda_decode import require_cuda
from inferix.lifecycle import RequestRegistry
from inferix.metrics import MetricsRecorder
from inferix.runtime import ChatMessage, GenerationRequest, QwenRuntime

PLAYGROUND = Path(__file__).with_name("playground")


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
        model_id=active_config.model_id, device=active_config.device, dtype=active_config.dtype
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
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
                speculate=active_config.speculate,
                cuda_graphs=active_config.cuda_graphs,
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
            "backend": "Batched decode" if batched else "Reference decode",
            "streaming": not batched,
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
        if request.stream and isinstance(backend, BatchedRuntime):
            raise HTTPException(
                status_code=400, detail="Batched chat currently requires stream=false"
            )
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
            "usage": {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.generated_tokens,
                "total_tokens": result.prompt_tokens + result.generated_tokens,
            },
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
            if backend.cuda_decode is not None:
                metrics["cuda_graphs"] = backend.cuda_decode.stats()
            if backend.speculate:
                metrics["speculation"] = backend.speculation_stats.copy()
        return metrics

    return app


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
