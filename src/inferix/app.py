"""HTTP application factory for Inferix."""

import json
import time
import uuid
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from inferix import __version__
from inferix.config import ModelConfig, ServerConfig
from inferix.runtime import ChatMessage, GenerationRequest, QwenRuntime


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
    app = FastAPI(title="Inferix", version=__version__)
    app.state.config = active_config
    app.state.runtime = runtime or QwenRuntime(
        ModelConfig(
            model_id=active_config.model_id,
            device=active_config.device,
            dtype=active_config.dtype,
        )
    )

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
    async def create_chat_completion(request: ChatCompletionInput) -> Any:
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
        if request.stream:
            return StreamingResponse(
                _stream_chat_completion(
                    app.state.runtime,
                    generation_request,
                    completion_id,
                    created_at,
                    active_config.model_id,
                ),
                media_type="text/event-stream",
            )

        result = await run_in_threadpool(app.state.runtime.generate, generation_request)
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

    return app


def _stream_chat_completion(
    runtime: Any,
    request: GenerationRequest,
    completion_id: str,
    created_at: int,
    model_id: str,
) -> Any:
    for text in runtime.stream(request):
        payload = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created_at,
            "model": model_id,
            "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(payload)}\n\n"
    finish = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created_at,
        "model": model_id,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    yield f"data: {json.dumps(finish)}\n\n"
    yield "data: [DONE]\n\n"


app = create_app()
