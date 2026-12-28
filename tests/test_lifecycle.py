from inferix.server.lifecycle import RequestRegistry, RequestStatus


def test_registry_tracks_completion_metrics() -> None:
    registry = RequestRegistry()
    record = registry.create()

    registry.start(record.request_id)
    registry.first_token(record.request_id)
    completed = registry.finish(record.request_id, prompt_tokens=3, completion_tokens=2)

    assert completed.status is RequestStatus.FINISHED
    assert completed.metrics()["prompt_tokens"] == 3
    assert "end_to_end_ms" in completed.metrics()


def test_registry_cancels_active_request() -> None:
    registry = RequestRegistry()
    record = registry.create()
    registry.start(record.request_id)

    cancelled = registry.cancel(record.request_id)

    assert cancelled is not None
    assert cancelled.status is RequestStatus.CANCELLED
    assert cancelled.cancel_event.is_set()


def test_cancel_before_start_stays_cancelled() -> None:
    registry = RequestRegistry()
    record = registry.create()
    registry.cancel(record.request_id)
    registry.start(record.request_id)
    assert registry.finish(record.request_id).status is RequestStatus.CANCELLED


def test_non_streaming_request_is_not_falsely_cancelled() -> None:
    registry = RequestRegistry()
    record = registry.create(cancellable=False)
    assert registry.cancel(record.request_id) is None
