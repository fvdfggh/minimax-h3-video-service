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


def _read_quant(fh, key: str) -> dict[str, Any] | None:
    try:
        raw = bytes(fh.get_tensor(key).tobytes()).rstrip(b"\x00")
        spec = json.loads(raw.decode("utf-8"))
    except Exception:
        return None
    return spec if isinstance(spec, dict) else None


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

    from safetensors import safe_open

    tensors: dict[str, TensorInfo] = {}
    quant_specs: dict[str, dict[str, Any]] = {}
    with safe_open(str(path), framework="numpy", device="cpu") as fh:
        keys = list(fh.keys())
        shapes: dict[str, tuple[int, ...]] = {}
        dtypes: dict[str, str] = {}
        for key in keys:
            try:
                slice_ = fh.get_slice(key)
                shapes[key] = tuple(slice_.get_shape())
                dtypes[key] = str(slice_.get_dtype())
            except Exception:
                shapes[key] = ()
                dtypes[key] = "?"
        for key in keys:
            if key.endswith(QUANT_SUFFIX):
                spec = _read_quant(fh, key)
                if spec is not None:
                    base = key[: -len(QUANT_SUFFIX)]
                    # comfy_quant sits next to the module's weight, i.e. "<module>.comfy_quant"
                    # describes "<module>.weight".
                    target = f"{base}.weight" if f"{base}.weight" in dtypes else base
                    quant_specs[target] = spec
        for key in keys:
            if key.endswith(QUANT_SUFFIX):
                continue
            tensors[key] = TensorInfo(key, shapes[key], dtypes[key], quant_specs.get(key))
        metadata = dict(fh.metadata() or {})

    index = CheckpointIndex(path=path, metadata=metadata, tensors=tensors, bytes=path.stat().st_size)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(index.as_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(cache_path)
    return index
