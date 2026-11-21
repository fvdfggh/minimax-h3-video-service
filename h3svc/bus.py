from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

from .util import utcnow

log = logging.getLogger(__name__)


class EventLog:
    """Append-only JSONL event log per job, replayable by sequence number.

    Written by the worker thread, read by the event loop; everything goes
    through one lock so the SSE poller never sees a half-written line.
    """

    def __init__(self, events_dir: Path) -> None:
        self._dir = events_dir
        self._lock = threading.RLock()
        self._last: dict[str, int] = {}
        self._dir.mkdir(parents=True, exist_ok=True)

    def append(self, job_id: str, event_type: str, **fields: Any) -> dict[str, Any]:
        with self._lock:
            seq = self._last.get(job_id)
            if seq is None:
                seq = self._scan_last_seq(job_id)
            seq += 1
            event = {"seq": seq, "ts": utcnow(), "type": event_type}
            event.update(fields)
            path = self._path(job_id)
            try:
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(event, ensure_ascii=False) + "\n")
            except OSError:
                log.exception("failed to append event for job %s", job_id)
            self._last[job_id] = seq
            return event

    def read_since(self, job_id: str, since: int, limit: int = 2000) -> list[dict[str, Any]]:
        with self._lock:
            path = self._path(job_id)
            if not path.exists():
                return []
            out: list[dict[str, Any]] = []
            try:
                with path.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            event = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if int(event.get("seq", 0)) > since:
                            out.append(event)
                            if len(out) >= limit:
                                break
            except OSError:
                log.exception("failed to read events for job %s", job_id)
            return out

    def last_seq(self, job_id: str) -> int:
        with self._lock:
            seq = self._last.get(job_id)
            if seq is None:
                seq = self._scan_last_seq(job_id)
                self._last[job_id] = seq
            return seq

    def clear(self, job_id: str) -> None:
        with self._lock:
            self._last.pop(job_id, None)
            try:
                self._path(job_id).unlink()
            except OSError:
                pass

    def _path(self, job_id: str) -> Path:
        return self._dir / f"{job_id}.jsonl"

    def _scan_last_seq(self, job_id: str) -> int:
        path = self._path(job_id)
        last = 0
        try:
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        last = max(last, int(json.loads(line).get("seq", 0)))
                    except (json.JSONDecodeError, TypeError, ValueError):
                        continue
        except FileNotFoundError:
            return 0
        except OSError:
            log.exception("failed to scan events for job %s", job_id)
        return last
