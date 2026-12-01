"""Per-stage tensor fingerprints for the bit-exactness runs.

``H3SVC_STAGE_HASH=1`` makes every stage that hands a tensor to the next one
log ``sha256(shape, dtype, bytes)``.  Two runs of the same job must print the
same lines; the first differing line names the stage that diverged, which is
the only reliable way to tell "the sampler changed" from "the guidance source
changed" without eyeballing pixels.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any, Callable

import torch

ENV = "H3SVC_STAGE_HASH"


def enabled() -> bool:
    raw = str(os.environ.get(ENV, "") or "").strip().lower()
    return raw not in ("", "0", "false", "off", "no", "关")


def digest(tensor: Any) -> str:
    if tensor is None:
        return "none"
    if not isinstance(tensor, torch.Tensor):
        return hashlib.sha256(repr(tensor).encode()).hexdigest()[:16]
    x = tensor.detach()
    if x.is_cuda:
        x = x.to("cpu")
    if x.dtype == torch.bfloat16:
        x = x.view(torch.int16)
    elif x.dtype == torch.bool:
        x = x.to(torch.uint8)
    x = x.contiguous()
    h = hashlib.sha256()
    h.update(repr(tuple(x.shape)).encode())
    h.update(str(x.dtype).encode())
    h.update(x.numpy().tobytes())
    return h.hexdigest()


def mark(log: Callable[[str], None] | None, stage: str, tag: str = "", **tensors: Any) -> None:
    """Log ``[hash] stage seg=... name=digest`` when the switch is on."""
    if log is None or not enabled():
        return
    parts = [f"[hash] {stage}"]
    if tag:
        parts.append(f"seg={tag}")
    for name, value in tensors.items():
        if value is None:
            continue
        if isinstance(value, torch.Tensor):
            parts.append(f"{name}={digest(value)[:16]}")
            parts.append(f"{name}.dtype={value.dtype}")
            parts.append(f"{name}.shape={'x'.join(str(n) for n in tuple(value.shape))}")
        else:
            parts.append(f"{name}={value}")
    log(" ".join(parts))
