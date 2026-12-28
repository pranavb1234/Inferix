"""Writes finalized request metrics to a JSONL file."""

import json
from pathlib import Path
from threading import Lock
from typing import Optional

from inferix.server.lifecycle import RequestRecord


class MetricsRecorder:
    """Appends finalized request metrics as JSON Lines when a path is configured."""

    def __init__(self, path: Optional[str] = None) -> None:
        self._path = Path(path) if path else None
        self._lock = Lock()

    def record(self, request: RequestRecord) -> None:
        if self._path is None:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self._path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(request.metrics(), sort_keys=True) + "\n")
