from __future__ import annotations

import json
import os
import re
import secrets
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_SAFE_NAME_RE = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def monotonic() -> float:
    return time.monotonic()


def new_job_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"job_{stamp}_{secrets.token_hex(3)}"


def valid_job_id(value: str) -> bool:
    return bool(_JOB_ID_RE.match(value or ""))


def safe_filename(name: str, fallback: str = "file") -> str:
    name = Path(name or "").name
    cleaned = _SAFE_NAME_RE.sub("_", name).strip(" .")
    return cleaned or fallback


def safe_subfolder(value: str) -> str:
    """A relative upload subfolder, nested directories allowed.

    ``safe_filename`` flattens to the last component, which used to turn
    ``asset_groups/seg01`` into ``seg01`` on upload while ``resolve_upload``
    kept looking under ``asset_groups/seg01`` — the pack's nested folders must
    survive verbatim.  Every segment is sanitised and ``..`` is rejected.
    """
    parts: list[str] = []
    for part in str(value or "").replace("\\", "/").split("/"):
        part = part.strip()
        if part in {"", "."}:
            continue
        if part == "..":
            raise ValueError("invalid subfolder")
        cleaned = _SAFE_NAME_RE.sub("_", part).strip(" .")
        if cleaned:
            parts.append(cleaned)
    return "/".join(parts)


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=1)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def read_json(path: Path, default: Any = None) -> Any:
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return default


def within(root: Path, candidate: Path) -> bool:
    try:
        candidate.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def human_age(seconds: float | None) -> str | None:
    if seconds is None:
        return None
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"
