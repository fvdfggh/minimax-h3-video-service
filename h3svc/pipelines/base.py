from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

from ..bus import EventLog
from ..config import ServiceConfig
from ..store import JobStore
from ..util import monotonic, utcnow

log = logging.getLogger(__name__)


class JobCancelled(Exception):
    """Raised by pipelines when the caller asked to stop."""


class PipelineUnavailable(RuntimeError):
    """No implementation for this job kind in the current build."""


class JobContext:
    def __init__(
        self,
        job: dict[str, Any],
        config: ServiceConfig,
        bus: EventLog,
        store: JobStore,
        cancel_event: threading.Event,
        app_runtime: Any = None,
        manager: Any = None,
        replica_index: int = 0,
    ) -> None:
        self.job = job
        self.config = config
        self.bus = bus
        self.store = store
        self.cancel_event = cancel_event
        self.app_runtime = app_runtime
        self.manager = manager
        self.replica_index = int(replica_index)
        self._last_persist = 0.0
        self._last_stage = ""
        self.job_dir = config.output_dir / job["id"]
        self.collect_dir = config.cache_dir / job["id"]

    def emit(self, event_type: str, **fields: Any) -> dict[str, Any]:
        return self.bus.append(self.job["id"], event_type, **fields)

    def log_line(self, message: str, level: str = "info") -> None:
        log.log(getattr(logging, level.upper(), logging.INFO), "[%s] %s", self.job["id"], message)
        self.emit("log", level=level, message=message)

    def progress(
        self,
        percent: float,
        stage: str,
        message: str | None = None,
        **detail: Any,
    ) -> None:
        """Emit one progress tick.

        ``detail`` carries the counters a consumer needs to show *where* the
        percent came from (``segment`` / ``segment_total`` / ``phase`` /
        ``stage_percent`` / ``step`` / ``step_total``); they are copied onto
        the event and the stored job progress as-is.
        """
        percent = max(0.0, min(100.0, float(percent)))
        payload: dict[str, Any] = {
            "percent": round(percent, 2),
            "stage": stage,
            "message": message,
        }
        for key, value in detail.items():
            if value is not None:
                payload[key] = value
        self.emit("progress", **payload)
        now = monotonic()
        if stage != self._last_stage or now - self._last_persist >= 1.0:
            self._last_stage = stage
            self._last_persist = now
            self.store.update(self.job["id"], progress=payload)

    def check_cancelled(self) -> None:
        if self.cancel_event.is_set():
            raise JobCancelled("cancelled by request")

    def sleep(self, seconds: float, step: float = 0.05) -> None:
        """Interruptible sleep for pipelines that poll between stages."""
        deadline = monotonic() + seconds
        while monotonic() < deadline:
            self.check_cancelled()
            time.sleep(min(step, max(0.0, deadline - monotonic())))

    @property
    def output_dir(self) -> Path:
        self.job_dir.mkdir(parents=True, exist_ok=True)
        return self.job_dir

    def record_start(self) -> None:
        self.store.update(
            self.job["id"],
            status="running",
            started_at=utcnow(),
            progress={"percent": 0.0, "stage": "starting", "message": None},
        )
        self.emit("status", status="running", started_at=utcnow())

    def record_success(self, result: dict[str, Any]) -> None:
        self.store.update(
            self.job["id"],
            status="succeeded",
            finished_at=utcnow(),
            progress={"percent": 100.0, "stage": "done", "message": None},
            result=result,
            error=None,
        )
        self.emit("result", result=result)
        self.emit("status", status="succeeded", finished_at=utcnow())

    def record_failure(self, message: str, detail: str | None = None) -> None:
        self.store.update(
            self.job["id"],
            status="failed",
            finished_at=utcnow(),
            error=message,
            error_detail=detail,
        )
        self.emit("error", message=message, detail=detail)
        self.emit("status", status="failed", finished_at=utcnow())

    def record_cancelled(self) -> None:
        self.store.update(
            self.job["id"],
            status="cancelled",
            finished_at=utcnow(),
            error="cancelled by request",
        )
        self.emit("status", status="cancelled", finished_at=utcnow())
