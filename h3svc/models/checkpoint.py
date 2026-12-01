"""Read safetensors tensors through one mmap this module owns.

``safe_open(...).get_tensor`` hands back views into a mapping whose lifetime
safetensors manages.  Under the allocation churn of the LoRA merge that mapping
was released while a view was still being read and the loader died with an
access violation inside ``get_tensor`` (the faulting storage was exactly one
tensor long and its region was ``MEM_FREE``).  The format is an 8-byte header
length, the JSON header, then one contiguous data section, so the loaders can
own the mapping for the whole read instead.

``tensor()`` returns a **view**: copy it (``clone``/``to``) before ``close()``.
"""

from __future__ import annotations

import json
import mmap
import struct
from pathlib import Path
from typing import Any

import torch

DTYPE_NAMES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U64": torch.uint64,
    "U32": torch.uint32,
    "U16": torch.uint16,
    "U8": torch.uint8,
    "BOOL": torch.bool,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "F8_E4M3FNUZ": torch.float8_e4m3fnuz,
    "F8_E5M2FNUZ": torch.float8_e5m2fnuz,
}


class CheckpointReader:
    """One safetensors file, mapped once for the duration of the load."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._file = open(self.path, "rb")
        try:
            self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        except Exception:
            self._file.close()
            raise
        (header_len,) = struct.unpack("<Q", self._mm[:8])
        header = json.loads(bytes(self._mm[8:8 + header_len]))
        self.metadata: dict[str, str] = dict(header.pop("__metadata__", None) or {})
        self._meta: dict[str, dict[str, Any]] = header
        self.data_start = 8 + header_len

    def keys(self) -> list[str]:
        return list(self._meta)

    def __contains__(self, key: str) -> bool:
        return key in self._meta

    def shape(self, key: str) -> tuple[int, ...]:
        return tuple(self._meta[key]["shape"])

    def dtype_name(self, key: str) -> str:
        return str(self._meta[key]["dtype"])

    def nbytes(self, key: str) -> int:
        begin, end = self._meta[key]["data_offsets"]
        return int(end) - int(begin)

    def _span(self, key: str) -> tuple[int, int]:
        begin, end = self._meta[key]["data_offsets"]
        return self.data_start + int(begin), self.data_start + int(end)

    def raw(self, key: str) -> torch.Tensor:
        """The tensor's bytes as a ``uint8`` view of the mapping."""
        begin, end = self._span(key)
        return torch.frombuffer(self._mm, dtype=torch.uint8, count=end - begin, offset=begin)

    def tensor(self, key: str) -> torch.Tensor:
        """The tensor, zero-copy, in its stored dtype and shape."""
        name = self.dtype_name(key)
        dtype = DTYPE_NAMES.get(name)
        if dtype is None:
            raise TypeError(f"{self.path.name}:{key}: unsupported dtype {name}")
        shape = self.shape(key)
        view = self.raw(key).view(dtype)
        if shape != (view.numel(),):
            view = view.reshape(shape)
        return view

    def json(self, key: str) -> dict[str, Any] | None:
        """Parse a U8 blob (``*.comfy_quant``) as JSON."""
        try:
            body = bytes(self.raw(key).numpy()).rstrip(b"\x00")
            value = json.loads(body.decode("utf-8"))
        except Exception:
            return None
        return value if isinstance(value, dict) else None

    def close(self) -> None:
        mm, self._mm = self._mm, None
        try:
            mm.close()
        except BufferError:
            # a live tensor still views the mapping; the GC closes it later
            pass
        self._file.close()

    def __enter__(self) -> "CheckpointReader":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        mm = getattr(self, "_mm", None)
        if mm is not None:
            try:
                self.close()
            except Exception:
                pass
