from fastapi.testclient import TestClient

from inferix.app import create_app
from inferix.config import ServerConfig


def test_health_reports_ready_service() -> None:
    client = TestClient(create_app())

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["service"] == "inferix"


def test_models_uses_configured_model_id() -> None:
    client = TestClient(create_app(ServerConfig(model_id="local/qwen-2b")))

    response = client.get("/v1/models")

    assert response.status_code == 200
    assert response.json()["object"] == "list"
    assert response.json()["data"][0]["id"] == "local/qwen-2b"

