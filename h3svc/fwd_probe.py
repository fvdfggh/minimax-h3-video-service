"""Per-forward fingerprint probe, the h3svc mirror of the director's h3mg/fwd_probe.

``H3SVC_FWD_PROBE=1`` prints one ``[fwd_probe] ...`` line per DiT forward with
exactly the stats the director prints (shape/dtype/sum/absmax/mean/std) plus a
16-hex sha over the float32 bytes, so both stacks' logs align line by line and
the sha can be checked against the director's ``H3MG_FWD_PROBE_DUMP`` tensors.

Default off; a no-op when off.
"""

from __future__ import annotations

import hashlib
import logging
import os

import torch

ENV = "H3SVC_FWD_PROBE"
_OFF = ("", "0", "off", "false", "no", "关", "disable", "disabled")

log = logging.getLogger("h3svc.fwd_probe")


def enabled() -> bool:
    return str(os.environ.get(ENV, "") or "").strip().lower() not in _OFF


def digest(x) -> str:
    t = x.detach()
    if t.is_cuda:
        t = t.to("cpu")
    t = t.to(torch.float32).contiguous()
    h = hashlib.sha256()
    h.update(repr(tuple(t.shape)).encode())
    h.update(str(t.dtype).encode())
    h.update(t.numpy().tobytes())
    return h.hexdigest()[:16]


def fp(name, x) -> str:
    if isinstance(x, (list, tuple)):
        return "(%s)" % " ".join(fp("%s[%d]" % (name, i), v) for i, v in enumerate(x))
    if not torch.is_tensor(x):
        return "%s=<%s>" % (name, type(x).__name__)
    if not x.is_floating_point():
        return "%s shape=%s dtype=%s (非浮点) sha=%s" % (
            name, tuple(x.shape), x.dtype, digest(x))
    t = x.detach().float()
    s = float(torch.sum(t, dtype=torch.float64))
    return ("%s shape=%s dtype=%s dev=%s sum=%.6f absmax=%.6f mean=%.6f std=%.6f sha=%s"
            % (name, tuple(x.shape), x.dtype, x.device, s,
               float(t.abs().max()), float(t.mean()), float(t.std()), digest(x)))


def mark(stage: str, msg: str) -> None:
    if enabled():
        log.warning("[fwd_probe] %s %s", stage, msg)
