"""Bounded disk caches with ComfyUI's lifecycle.

ComfyUI keeps node results in RAM, bounds them by RAM pressure or LRU counts,
disables them with ``--cache-none``, and wipes its temp directory at startup.
The service's content-addressed results, segment latents and the per-stage
latents (pass 1 feeds 仅二采, pass 2 feeds a future third pass) are worth
keeping across restarts, so instead of wiping them they share one byte budget
and are evicted least-recently-used; abandoned temp files are swept at startup.
``--cache-max-gb 0`` mirrors ``--cache-none`` and turns every kind off.
"""

from __future__ import annotations

import logging
import os
import shutil
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

log = logging.getLogger(__name__)

#: ``bases`` is the pre-``latents`` pass-1 layout; keeping it listed lets the
#: same budget drain any entry an older build left behind.
KINDS = ("results", "segments", "latents", "slots", "ref_latents", "bases")
META_NAME = "meta.json"
#: a publish only needs to re-check the budget now and then, not per job
SWEEP_INTERVAL_S = 60.0

_LEASES: dict[str, int] = {}
_LEASE_LOCK = threading.Lock()
_STATE_LOCK = threading.Lock()
_LAST_SWEEP: dict[str, float] = {}


def _key(path: Path) -> str:
    try:
        return str(path.resolve())
    except OSError:
        return str(path)


@contextmanager
def lease(path: Path) -> Iterator[Path]:
    """Protect an entry from eviction while a job is reading or writing it."""
    key = _key(path)
    with _LEASE_LOCK:
        _LEASES[key] = _LEASES.get(key, 0) + 1
    try:
        yield path
    finally:
        with _LEASE_LOCK:
            left = _LEASES.get(key, 1) - 1
            if left > 0:
                _LEASES[key] = left
            else:
                _LEASES.pop(key, None)


def _leased(key: str) -> bool:
    with _LEASE_LOCK:
        return key in _LEASES


def entry_bytes(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                pass
    return total


def _entry_stamp(path: Path) -> float:
    try:
        return (path / META_NAME).stat().st_mtime
    except OSError:
        one = path / "final.pt"
        try:
            return one.stat().st_mtime
        except OSError:
            pass
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def touch(entry: Path) -> None:
    """Record a cache hit so LRU eviction sees the newest use."""
    meta = entry / META_NAME
    try:
        os.utime(meta if meta.is_file() else entry, None)
    except OSError:
        pass


def cleanup_temp(cache_dir: Path, *, max_age_s: float = 3600.0) -> int:
    """Drop abandoned ``.tmp`` files and the empty entry directories they leave."""
    removed = 0
    cutoff = time.time() - max_age_s
    for kind in KINDS:
        root = cache_dir / kind
        if not root.is_dir():
            continue
        for current, _dirs, files in os.walk(root, topdown=False):
            for name in files:
                if not (name.startswith(".") and name.endswith(".tmp")):
                    continue
                path = Path(current) / name
                try:
                    if path.stat().st_mtime <= cutoff:
                        path.unlink()
                        removed += 1
                except OSError:
                    pass
            if Path(current) != root:
                try:
                    if not any(Path(current).iterdir()):
                        Path(current).rmdir()
                except OSError:
                    pass
    return removed


def sweep(
    cache_dir: Path,
    max_bytes: int,
    *,
    keep: Iterable[Path] = (),
    force: bool = False,
) -> dict[str, Any]:
    """Evict least-recently-used entries until the budget is met."""
    if max_bytes <= 0:
        return {"disabled": True}
    root_key = _key(cache_dir)
    with _STATE_LOCK:
        now = time.monotonic()
        if not force and now - _LAST_SWEEP.get(root_key, 0.0) < SWEEP_INTERVAL_S:
            return {"skipped": True}
        _LAST_SWEEP[root_key] = now

    keep_keys = {_key(Path(path)) for path in keep}
    entries: list[tuple[float, int, Path]] = []
    total = 0
    for kind in KINDS:
        root = cache_dir / kind
        if not root.is_dir():
            continue
        for child in root.iterdir():
            if not child.is_dir() or child.name.startswith("."):
                continue
            key = _key(child)
            if key in keep_keys or _leased(key):
                continue
            size = entry_bytes(child)
            entries.append((_entry_stamp(child), size, child))
            total += size

    before = total
    evicted: list[str] = []
    if total > max_bytes:
        entries.sort(key=lambda row: row[0])
        for _stamp, size, child in entries:
            if total <= max_bytes:
                break
            key = _key(child)
            if key in keep_keys or _leased(key):
                continue
            shutil.rmtree(child, ignore_errors=True)
            if not child.exists():
                total -= size
                evicted.append(f"{child.parent.name}/{child.name[:16]}")
    if evicted:
        log.info(
            "disk cache sweep: %d entries evicted, %.2f -> %.2f GB",
            len(evicted), before / (1 << 30), total / (1 << 30),
        )
    return {"bytes": total, "evicted": len(evicted), "names": evicted[:10]}


#: What a plain ``clear`` removes: the legacy layout an older build left behind.
#: Results/segments/latents are durable and only go with ``everything``.
TRANSIENT_KINDS = ("bases",)


def clear(
    cache_dir: Path,
    *,
    everything: bool = False,
    keep: Iterable[Path] = (),
) -> dict[str, Any]:
    """Erase cache entries; entries leased by a running job are never touched.

    Durable results survive by default so a cleared cache does not throw away
    renders or segment latents a future pass still needs; ``everything`` drops
    them too. Uploads live outside ``cache_dir`` and are never involved.
    """
    keep_keys = {_key(Path(path)) for path in keep}
    kinds = list(KINDS) if everything else list(TRANSIENT_KINDS)
    names: list[str] = []
    freed = 0
    for kind in kinds:
        root = cache_dir / kind
        if not root.is_dir():
            continue
        for child in root.iterdir():
            if not child.is_dir() or child.name.startswith("."):
                continue
            key = _key(child)
            if key in keep_keys or _leased(key):
                continue
            size = entry_bytes(child)
            shutil.rmtree(child, ignore_errors=True)
            if child.exists():
                continue
            freed += size
            names.append(f"{kind}/{child.name[:16]}")
    temps = cleanup_temp(cache_dir, max_age_s=0.0)
    log.info(
        "disk cache clear: %d entries (%s), %d temp files, %.2f GB freed",
        len(names), "all" if everything else "transient",
        temps, freed / (1 << 30),
    )
    return {
        "kinds": kinds,
        "entries": len(names),
        "temp_files": temps,
        "bytes": freed,
        "names": names[:20],
    }
