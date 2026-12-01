"""Header-only tensor index for safetensors checkpoints.

Reading the JSON header is cheap even for a 27 GB file; materializing tensors is
not. Everything here works on metadata only so the mapping stage can run before
any weight is loaded.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

QUANT_SUFFIX = ".comfy_quant"
INDEX_VERSION = 2


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    dtype: str
    quant: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        body = {"shape": list(self.shape), "dtype": self.dtype}
        if self.quant:
            body["quant"] = self.quant
        return body


@dataclass
class CheckpointIndex:
    path: Path
    metadata: dict[str, str] = field(default_factory=dict)
    tensors: dict[str, TensorInfo] = field(default_factory=dict)
    bytes: int = 0

    @property
    def keys(self) -> list[str]:
        return list(self.tensors)

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "bytes": self.bytes,
            "metadata": self.metadata,
            "tensors": {name: info.as_dict() for name, info in self.tensors.items()},
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CheckpointIndex":
        tensors = {
            name: TensorInfo(
                name=name,
                shape=tuple(body.get("shape") or ()),
                dtype=str(body.get("dtype") or "?"),
                quant=body.get("quant"),
            )
            for name, body in (raw.get("tensors") or {}).items()
        }
        return cls(
            path=Path(raw["path"]),
            metadata=dict(raw.get("metadata") or {}),
            tensors=tensors,
            bytes=int(raw.get("bytes") or 0),
        )


def _cache_key(path: Path) -> str:
    stat = path.stat()
    raw = f"v{INDEX_VERSION}|{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def read_index(path: Path, cache_dir: Path | None = None) -> CheckpointIndex:
    """Parse the safetensors header, optionally caching the result on disk."""
    cache_path = None
    if cache_dir is not None:
        cache_path = cache_dir / "index" / f"{_cache_key(path)}.json"
        if cache_path.exists():
            try:
                return CheckpointIndex.from_dict(json.loads(cache_path.read_text(encoding="utf-8")))
            except Exception:
                pass

    from .checkpoint import CheckpointReader

    tensors: dict[str, TensorInfo] = {}
    quant_specs: dict[str, dict[str, Any]] = {}
    with CheckpointReader(path) as reader:
        keys = reader.keys()
        dtypes = {key: reader.dtype_name(key) for key in keys}
        for key in keys:
            if key.endswith(QUANT_SUFFIX):
                spec = reader.json(key)
                if spec is not None:
                    base = key[: -len(QUANT_SUFFIX)]
                    # comfy_quant sits next to the module's weight, i.e. "<module>.comfy_quant"
                    # describes "<module>.weight".
                    target = f"{base}.weight" if f"{base}.weight" in dtypes else base
                    quant_specs[target] = spec
        for key in keys:
            if key.endswith(QUANT_SUFFIX):
                continue
            tensors[key] = TensorInfo(key, reader.shape(key), dtypes[key], quant_specs.get(key))
        metadata = dict(reader.metadata)

    index = CheckpointIndex(path=path, metadata=metadata, tensors=tensors, bytes=path.stat().st_size)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(index.as_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(cache_path)
    return index
