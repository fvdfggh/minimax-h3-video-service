from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Iterable

from .util import atomic_write_json, read_json, utcnow

log = logging.getLogger(__name__)

QUEUED = "queued"
RUNNING = "running"
SUCCEEDED = "succeeded"
FAILED = "failed"
CANCELLED = "cancelled"
INTERRUPTED = "interrupted"

TERMINAL = frozenset({SUCCEEDED, FAILED, CANCELLED, INTERRUPTED})


class JobStore:
    """Thread-safe job records persisted as one JSON file per job."""

    def __init__(self, jobs_dir: Path) -> None:
        self._dir = jobs_dir
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._dir.mkdir(parents=True, exist_ok=True)

    def load(self) -> None:
        with self._lock:
            self._jobs.clear()
            for path in self._dir.glob("*.json"):
                data = read_json(path)
                if isinstance(data, dict) and data.get("id"):
                    self._jobs[data["id"]] = data

    def mark_orphans(self) -> list[str]:
        """In-memory queue is gone on restart, so neither status can resume."""
        with self._lock:
            touched = []
            for job in self._jobs.values():
                status = job.get("status")
                if status == RUNNING:
                    job.update(
                        status=INTERRUPTED,
                        finished_at=utcnow(),
                        error="service restarted while the job was running",
                    )
                elif status == QUEUED:
                    job.update(
                        status=INTERRUPTED,
                        finished_at=utcnow(),
                        error="service restarted before the job started",
                    )
                else:
                    continue
                self._write(job)
                touched.append(job["id"])
            return touched

    def create(self, job: dict[str, Any]) -> None:
        with self._lock:
            self._jobs[job["id"]] = job
            self._write(job)

    def update(self, job_id: str, **fields: Any) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            job.update(fields)
            self._write(job)
            return job

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job is not None else None

    def list(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            jobs = list(self._jobs.values())
        if status:
            jobs = [job for job in jobs if job.get("status") == status]
        jobs.sort(key=lambda job: job.get("created_at") or "", reverse=True)
        return [dict(job) for job in jobs[: max(0, limit)]]

    def counts(self) -> dict[str, int]:
        with self._lock:
            counts: dict[str, int] = {}
            for job in self._jobs.values():
                status = job.get("status", "unknown")
                counts[status] = counts.get(status, 0) + 1
            return counts

    def prune(self, keep: int) -> list[str]:
        if keep <= 0:
            return []
        with self._lock:
            finished = [job for job in self._jobs.values() if job.get("status") in TERMINAL]
            finished.sort(key=lambda job: job.get("finished_at") or job.get("created_at") or "", reverse=True)
            removed = []
            for job in finished[keep:]:
                job_id = job["id"]
                self._jobs.pop(job_id, None)
                try:
                    (self._dir / f"{job_id}.json").unlink()
                except OSError:
                    pass
                removed.append(job_id)
            return removed

    def iter_ids(self) -> Iterable[str]:
        with self._lock:
            return list(self._jobs.keys())

    def _write(self, job: dict[str, Any]) -> None:
        try:
            atomic_write_json(self._dir / f"{job['id']}.json", job)
        except OSError:
            log.exception("failed to persist job %s", job.get("id"))
