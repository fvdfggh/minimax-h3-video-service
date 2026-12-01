"""Checkpoint tensor assignment helpers shared by the loaders."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


def get_module(root: nn.Module, dotted: str) -> nn.Module:
    module: Any = root
    for part in dotted.split("."):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module


def assign_param(owner: nn.Module, param: str, value: torch.Tensor) -> None:
    current = getattr(owner, param)
    if isinstance(current, nn.Parameter):
        if current.device.type == "meta":
            # a meta Parameter cannot take new data; replace it outright
            setattr(owner, param, nn.Parameter(value, requires_grad=False))
        else:
            current.data = value
    elif current.device.type == "meta":
        setattr(owner, param, value)
    else:
        with torch.no_grad():
            current.copy_(value)


def materialize(tensor: torch.Tensor, device: str | torch.device, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Detach a checkpoint tensor from the reader's mmap.

    ``CheckpointReader.tensor`` hands out views into the mapping; a same-device /
    same-dtype ``to()`` is a no-op and would dangle once the reader closes.
    """
    target = torch.device(device)
    if target.type == "cpu" and (dtype is None or tensor.dtype == dtype):
        return tensor.clone()
    if dtype is not None:
        return tensor.to(device=target, dtype=dtype)
    return tensor.to(device=target)
