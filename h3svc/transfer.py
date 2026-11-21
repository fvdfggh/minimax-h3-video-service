"""h3svc 的本地文件传输：Range 分段读 + 原子上传。

服务端只有两件事：把磁盘上的成片分段发给客户端、把客户端传上来的素材落盘。
两处以前各写一遍 1 MiB 的循环 —— 回环上 1 MiB 太小，系统调用占掉可观比例；
上传更是直接写目标文件，中途断开就在上传目录里留下半截素材，下一跑会把它
当成「素材已在」，直到采样的那一刻才报读取失败。

这里的约定：

* 读写一律 :data:`CHUNK`（4 MiB）；
* 上传先写 ``.part``，完整收完才 ``os.replace``；失败连半截都不留。
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
from pathlib import Path
from typing import Any

from aiohttp import web

#: 读写分块。回环 4 MiB；再大就会和采样进程抢页缓存。
CHUNK = 4 << 20

_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


class RangeError(ValueError):
    """Range 头不合法 / 区间不存在（调用方回 416）。"""


def parse_range(header: str | None, total: int) -> tuple[int, int, bool]:
    """把 Range 头解析成 ``(start, end, partial)``。

    没有 Range → 整份（``partial=False``）；区间越界 → :class:`RangeError`。
    """
    if not header:
        return 0, max(total - 1, 0), False
    match = _RANGE_RE.match(header.strip())
    if not match:
        raise RangeError("unsupported Range header")
    raw_start, raw_end = match.groups()
    start, end = 0, total - 1
    if raw_start:
        start = int(raw_start)
        end = int(raw_end) if raw_end else total - 1
    elif raw_end:
        # `bytes=-N`：最后 N 字节
        start = max(0, total - int(raw_end))
        end = total - 1
    if start > end or start >= total:
        raise RangeError("range not satisfiable")
    end = min(end, total - 1)
    return start, end, True


def _error(message: str, status: int) -> web.Response:
    return web.json_response(
        {"ok": False, "error": message},
        status=status,
        dumps=lambda obj: json.dumps(obj, ensure_ascii=False),
    )


async def serve_path(
    request: web.Request, path: Path, content_type: str | None = None
) -> web.StreamResponse:
    """把磁盘上的文件流式发出去，支持 Range / HEAD。

    文件多大都不占内存：一次只读一个 :data:`CHUNK`。
    """
    if not path.is_file():
        return _error("file not found", 404)
    total = path.stat().st_size
    try:
        start, end, partial = parse_range(request.headers.get("Range"), total)
    except RangeError as exc:
        return _error(str(exc), 416)
    length = end - start + 1
    headers = {
        "Content-Type": content_type
        or mimetypes.guess_type(path.name)[0]
        or "application/octet-stream",
        "Content-Length": str(length),
        "Accept-Ranges": "bytes",
        "Cache-Control": "no-cache",
    }
    if partial:
        headers["Content-Range"] = f"bytes {start}-{end}/{total}"
    response = web.StreamResponse(status=206 if partial else 200, headers=headers)
    if request.method == "HEAD":
        return response
    await response.prepare(request)
    with path.open("rb") as handle:
        handle.seek(start)
        remaining = length
        while remaining > 0:
            chunk = handle.read(min(CHUNK, remaining))
            if not chunk:
                break
            await response.write(chunk)
            remaining -= len(chunk)
    return response


async def save_part(part: Any, dest: Path, *, chunk: int = CHUNK) -> int:
    """把一个 multipart part 原子落到 ``dest``，返回字节数。

    上传中断留下的半截文件如果直接占着目标名，下一跑会把它当成「素材已在」，
    直到采样那一刻才报读取失败。所以先写 ``.part``，收完才改名；失败什么都不留，
    同名旧文件也原样不动。
    """
    tmp = dest.with_name(dest.name + ".part")
    size = 0
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tmp.open("wb", buffering=chunk) as handle:
            while True:
                data = await part.read_chunk(chunk)
                if not data:
                    break
                size += len(data)
                handle.write(data)
        os.replace(tmp, dest)
        return size
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
