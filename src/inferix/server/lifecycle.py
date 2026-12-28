"""Tracks request state and cancellation across the server and worker."""

from dataclasses import dataclass, field
from enum import Enum
from threading import Event, Lock
from time import time
from typing import Optional
from uuid import uuid4


class RequestStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    FINISHED = "finished"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass
class RequestRecord:
    request_id: str
    created_at: float
    started_at: Optional[float] = None
    first_token_at: Optional[float] = None
    finished_at: Optional[float] = None
    status: RequestStatus = RequestStatus.QUEUED
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    cancellable: bool = True
    cancel_event: Event = field(default_factory=Event)

    def metrics(self) -> dict[str, object]:
        data: dict[str, object] = {
            "request_id": self.request_id,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "first_token_at": self.first_token_at,
            "finished_at": self.finished_at,
            "status": self.status.value,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }
        if self.finished_at is not None:
            data["end_to_end_ms"] = round((self.finished_at - self.created_at) * 1000, 3)
        if self.started_at is not None and self.finished_at is not None:
            data["queue_ms"] = round((self.started_at - self.created_at) * 1000, 3)
            data["generation_ms"] = round((self.finished_at - self.started_at) * 1000, 3)
        if self.first_token_at is not None:
            data["time_to_first_text_chunk_ms"] = round(
                (self.first_token_at - self.created_at) * 1000, 3
            )
        has_generation_timing = self.started_at is not None and self.finished_at is not None
        if self.completion_tokens and has_generation_timing:
            generation_seconds = self.finished_at - self.started_at
            if generation_seconds > 0:
                data["output_tokens_per_second"] = round(
                    self.completion_tokens / generation_seconds, 3
                )
        return data


class RequestRegistry:
    """Owns request states and cooperative cancellation signals."""

    def __init__(self) -> None:
        self._records: dict[str, RequestRecord] = {}
        self._lock = Lock()

    def create(self, cancellable: bool = True) -> RequestRecord:
        record = RequestRecord(
            request_id=f"req-{uuid4().hex}", created_at=time(), cancellable=cancellable
        )
        with self._lock:
            self._records[record.request_id] = record
        return record

    def start(self, request_id: str) -> RequestRecord:
        with self._lock:
            record = self._require(request_id)
            if record.status is not RequestStatus.CANCELLED:
                record.status = RequestStatus.RUNNING
            record.started_at = time()
            return record

    def first_token(self, request_id: str) -> None:
        with self._lock:
            record = self._require(request_id)
            if record.first_token_at is None:
                record.first_token_at = time()

    def cancel(self, request_id: str) -> Optional[RequestRecord]:
        with self._lock:
            record = self._records.get(request_id)
            if record is None or not record.cancellable or record.status in {
                RequestStatus.FINISHED,
                RequestStatus.CANCELLED,
                RequestStatus.FAILED,
            }:
                return None
            record.cancel_event.set()
            record.status = RequestStatus.CANCELLED
            return record

    def finish(
        self,
        request_id: str,
        prompt_tokens: Optional[int] = None,
        completion_tokens: Optional[int] = None,
        failed: bool = False,
    ) -> RequestRecord:
        with self._lock:
            record = self._require(request_id)
            record.finished_at = time()
            record.prompt_tokens = prompt_tokens
            record.completion_tokens = completion_tokens
            if failed:
                record.status = RequestStatus.FAILED
            elif record.status is not RequestStatus.CANCELLED:
                record.status = RequestStatus.FINISHED
            return record

    def get(self, request_id: str) -> Optional[RequestRecord]:
        with self._lock:
            return self._records.get(request_id)

    def summary(self) -> dict[str, int]:
        with self._lock:
            summary = {status.value: 0 for status in RequestStatus}
            for record in self._records.values():
                summary[record.status.value] += 1
            return summary

    def _require(self, request_id: str) -> RequestRecord:
        record = self._records.get(request_id)
        if record is None:
            raise KeyError(request_id)
        return record
