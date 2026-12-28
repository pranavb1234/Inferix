import json
from concurrent.futures import Future
from threading import Event
from types import SimpleNamespace

from fastapi.testclient import TestClient

from inferix.config import ModelConfig
from inferix.engine.batching import BatchedRuntime
from inferix.engine.runtime import GenerationRequest, GenerationResult
from inferix.server.app import create_app


def test_batched_sse_delivers_text_finish_reason_and_usage():
    class Backend(BatchedRuntime):
        def __init__(self):
            pass

        def submit(self, request, on_start, *, cancel_event, on_text):
            assert not cancel_event.is_set()
            on_start()
            on_text("hello ")
            on_text("world")
            done = Future()
            done.set_result(GenerationResult("hello world", 5, 2, "length"))
            return done

    client = TestClient(create_app(runtime=Backend()))
    response = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "Say hello"}], "stream": True,
    })
    assert response.status_code == 200
    assert response.headers["x-request-id"].startswith("req-")
    events = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(event) for event in events[:-1]]
    assert [chunk["choices"][0]["delta"]["content"] for chunk in chunks[:2]] == ["hello ", "world"]
    assert chunks[2]["choices"][0]["finish_reason"] == "length"
    assert chunks[2]["usage"]["total_tokens"] == 7


def test_worker_cancels_queued_and_active_sequences_without_stopping_survivor():
    entered_decode = Event()
    continue_decode = Event()

    class Backend(BatchedRuntime):
        def load(self):
            self._model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=None))
            self._tokenizer = SimpleNamespace(decode=lambda ids, **_: " ".join(map(str, ids)))

        def _prefill(self, sequence):
            sequence.prompt_tokens = 5
            return self._accept_token(sequence, 1)

        def _decode(self, active):
            entered_decode.set()
            assert continue_decode.wait(5)
            return [item for item in active if self._accept_token(item, 2)]

    backend = Backend(ModelConfig(), batch_size=2, queue_size=3)
    cancel_active, cancel_queued, started_queued = Event(), Event(), Event()
    try:
        active = backend.submit(
            GenerationRequest("active", max_new_tokens=8), lambda: None, cancel_event=cancel_active
        )
        assert entered_decode.wait(5)
        queued = backend.submit(
            GenerationRequest("queued"), started_queued.set, cancel_event=cancel_queued
        )
        survivor = backend.submit(GenerationRequest("survivor", max_new_tokens=3), lambda: None)
        cancel_active.set()
        cancel_queued.set()
        continue_decode.set()
        assert active.result(5).finish_reason == "cancelled"
        assert active.result().generated_tokens == 1
        assert queued.result(5).finish_reason == "cancelled"
        assert not started_queued.is_set()
        assert survivor.result(5).text == "1 2 2"
    finally:
        continue_decode.set()
        backend.close()


def test_cancelled_entry_frees_queue_capacity_without_waiting_for_running_request():
    decoding = Event()
    decode_next = Event()

    class Backend(BatchedRuntime):
        def load(self):
            pass

        def _prefill(self, sequence):
            return True

        def _decode(self, active):
            decoding.set()
            assert decode_next.wait(5)
            return active

    backend = Backend(ModelConfig(), batch_size=1, queue_size=1)
    cancel_active, cancel_queued = Event(), Event()
    try:
        active = backend.submit(
            GenerationRequest("active"), lambda: None, cancel_event=cancel_active
        )
        assert decoding.wait(5)
        queued = backend.submit(
            GenerationRequest("queued"), lambda: None, cancel_event=cancel_queued
        )
        cancel_queued.set()
        decode_next.set()
        assert queued.result(5).finish_reason == "cancelled"
        assert not active.done()
    finally:
        cancel_active.set()
        decode_next.set()
        backend.close()
