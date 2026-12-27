"""Configuration objects for the Inferix server."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ServerConfig:
    """Runtime configuration supplied to the HTTP server."""

    model_id: str = "Qwen/Qwen3.5-2B"
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "info"


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for loading a Qwen checkpoint through PyTorch."""

    model_id: str = "Qwen/Qwen3.5-2B"
    device: str = "auto"
    dtype: str = "auto"
    trust_remote_code: bool = False

