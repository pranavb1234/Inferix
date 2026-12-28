"""Defines the shared model and server configuration dataclasses."""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ServerConfig:
    """Runtime configuration supplied to the HTTP server."""

    model_id: str = "Qwen/Qwen3-0.6B"
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "info"
    device: str = "auto"
    dtype: str = "auto"
    metrics_path: Optional[str] = None
    batch_size: int = 1
    queue_size: int = 32
    kv_cache: str = "dense"
    kv_gather: str = "copy"
    kv_attention: str = "auto"
    speculate: int = 0
    cuda_graphs: bool = False
    model_impl: str = "transformers"
    prefix_cache_pages: int = 0
    prefill_chunk_size: int = 0
    mixed_prefill: bool = False
    kv_capacity_pages: int = 0


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for loading a text-only Qwen checkpoint through PyTorch."""

    model_id: str = "Qwen/Qwen3-0.6B"
    device: str = "auto"
    dtype: str = "auto"
    trust_remote_code: bool = False
    model_impl: str = "transformers"

