from fastapi.testclient import TestClient

from inferix.config import ServerConfig
from inferix.engine.runtime import GenerationResult
from inferix.server.app import create_app


class FakeRuntime:
    def generate(self, request: object) -> GenerationResult:
        return GenerationResult("hello", prompt_tokens=4, generated_tokens=1, finish_reason="stop")

    def stream(self, request: object, is_cancelled: object):
        yield "hel"
        yield "lo"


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


def test_playground_serves_assets_and_detects_streaming_mode() -> None:
    client = TestClient(create_app(runtime=FakeRuntime()))
    page = client.get("/")
    assert page.status_code == 200
    assert "text/html" in page.headers["content-type"]
    for asset in ("playground.css", "playground.js"):
        path = f"/playground/assets/{asset}"
        assert path in page.text
        assert client.get(path).status_code == 200
    assert client.get("/playground/config").json()["streaming"] is True

    config = ServerConfig(batch_size=2, device="mps")
    with TestClient(create_app(config)) as client:
        assert client.get("/playground/config").json() == {
            "model": config.model_id,
            "device": "mps",
            "backend": "Batched decode",
            "streaming": True,
        }


def test_chat_completion_returns_openai_style_response() -> None:
    client = TestClient(create_app(runtime=FakeRuntime()))

    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Say hello"}]},
    )

    body = response.json()
    assert response.status_code == 200
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"] == "hello"
    assert body["usage"] == {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5}


def test_streaming_chat_completion_uses_server_sent_events() -> None:
    client = TestClient(create_app(runtime=FakeRuntime()))

    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Say hello"}], "stream": True},
    )

    assert response.status_code == 200
    assert "data: [DONE]" in response.text
    assert '"content": "hel"' in response.text


def test_chat_completion_rejects_a_different_model() -> None:
    client = TestClient(create_app(runtime=FakeRuntime()))

    response = client.post(
        "/v1/chat/completions",
        json={"model": "not-loaded", "messages": [{"role": "user", "content": "Hello"}]},
    )

    assert response.status_code == 404


def test_metrics_counts_finished_requests() -> None:
    client = TestClient(create_app(runtime=FakeRuntime()))

    client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Say hello"}]},
    )

    assert client.get("/v1/metrics").json()["requests"]["finished"] == 1


def test_non_streaming_request_records_metrics(tmp_path) -> None:
    import json

    path = tmp_path / "metrics.jsonl"
    client = TestClient(
        create_app(ServerConfig(metrics_path=str(path)), runtime=FakeRuntime())
    )
    response = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Say hello"}]},
    )
    metrics = json.loads(path.read_text())
    assert metrics["request_id"] == response.headers["x-request-id"]
    assert metrics["completion_tokens"] == 1
    assert metrics["status"] == "finished"
