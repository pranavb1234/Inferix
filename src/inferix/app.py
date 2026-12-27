"""HTTP application factory for Inferix."""

from typing import Optional

from fastapi import FastAPI

from inferix import __version__
from inferix.config import ServerConfig


def create_app(config: Optional[ServerConfig] = None) -> FastAPI:
    """Create an Inferix API application with immutable runtime configuration."""
    active_config = config or ServerConfig()
    app = FastAPI(title="Inferix", version=__version__)
    app.state.config = active_config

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

    return app


app = create_app()

