"""Plato's Key: project a donor text encoder into the native MiniMax-H3 space.

A calibrated key is a single ``.safetensors`` whose core is the closed-form
affine solved upstream (ridge / orthogonal Procrustes):

    y = ((concat_tap_layers(x) - donor_mean) @ R) * scale + target_mean

``x`` is the donor's hidden state; the target space is MiniMax-H3's native
Qwen3-VL-32B conditioning (5120-dim, layer 49). Text tokens route through
``R`` / ``donor_mean`` / ``target_mean``; reference-image tokens through the
separate ``vision_R`` / ``vision_donor_mean`` / ``vision_target_mean``.

The key also bundles two LoRAs for the donor forward to apply on the fly (they
are not merged into the donor weights): ``te_lora.*`` on the donor LM and
``vis_lora.*`` on its vision tower, plus a token-0 attention sink that lives in
a sibling file. This module only loads and applies them; running the donor is
the caller's job.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from .checkpoint import CheckpointReader

TARGET_DIM = 5120


def _lora_pairs(reader: CheckpointReader, prefix: str) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """``<prefix>.<module>.lora_{A,B}`` -> ``{module: (A[rank,in], B[out,rank])}``."""
    keys = set(reader.keys())
    head = prefix + "."
    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for key in keys:
        if not (key.startswith(head) and key.endswith(".lora_A")):
            continue
        module = key[len(head):-len(".lora_A")]
        b_key = f"{head}{module}.lora_B"
        if b_key in keys:
            pairs[module] = (reader.tensor(key).clone(), reader.tensor(b_key).clone())
    return pairs


@dataclass
class PlatosKey:
    R: torch.Tensor
    scale: torch.Tensor  # [1]
    donor_mean: torch.Tensor
    target_mean: torch.Tensor
    vision: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    te_lora: dict[str, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    te_lora_scale: float = 1.0
    vis_lora: dict[str, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    vis_lora_scale: float = 1.0
    donor_layers: tuple[int, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    path: Path | None = None

    @property
    def donor_dim(self) -> int:
        return int(self.R.shape[0])

    @property
    def target_dim(self) -> int:
        return int(self.R.shape[1])

    @classmethod
    def load(cls, path: str | Path) -> "PlatosKey":
        path = Path(path)
        with CheckpointReader(path) as reader:
            keys = set(reader.keys())
            for required in ("R", "scale", "donor_mean", "target_mean"):
                if required not in keys:
                    raise ValueError(f"invalid Plato's Key {path.name}: missing {required!r}")
            metadata = dict(reader.metadata)
            R = reader.tensor("R").clone()
            scale = reader.tensor("scale").reshape(1).clone()
            donor_mean = reader.tensor("donor_mean").clone()
            target_mean = reader.tensor("target_mean").clone()
            vision = None
            if {"vision_R", "vision_donor_mean", "vision_target_mean"} <= keys:
                vision = (
                    reader.tensor("vision_R").clone(),
                    reader.tensor("vision_donor_mean").clone(),
                    reader.tensor("vision_target_mean").clone(),
                )
            te_lora = _lora_pairs(reader, "te_lora")
            vis_lora = _lora_pairs(reader, "vis_lora")

        rank = int(te_lora[next(iter(te_lora))][0].shape[0]) if te_lora else 1
        te_alpha = float(metadata.get("lora_alpha", rank))
        vis_rank = int(vis_lora[next(iter(vis_lora))][0].shape[0]) if vis_lora else 1
        vis_alpha = float(metadata.get("vis_lora_alpha", vis_rank))
        layers: tuple[int, ...] = ()
        if metadata.get("donor_layers"):
            import json
            layers = tuple(int(v) for v in json.loads(metadata["donor_layers"]))
        return cls(
            R=R, scale=scale, donor_mean=donor_mean, target_mean=target_mean,
            vision=vision,
            te_lora=te_lora, te_lora_scale=te_alpha / rank,
            vis_lora=vis_lora, vis_lora_scale=vis_alpha / vis_rank,
            donor_layers=layers, metadata=metadata, path=path,
        )

    def apply(self, x: torch.Tensor, *, vision: bool = False, strength: float = 1.0) -> torch.Tensor:
        """Project ``x`` (last dim must equal ``donor_dim``) into the target space.

        Mirrors the upstream formula exactly. ``strength`` interpolates toward
        ``target_mean`` for the cross-dim case (donor and target dimensions
        differ, as they do for every published donor).
        """
        orig_dtype = x.dtype
        work = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
        if vision:
            if self.vision is None:
                raise ValueError("this key has no vision projection")
            R, donor_mean, target_mean = self.vision
        else:
            R, donor_mean, target_mean = self.R, self.donor_mean, self.target_mean
        if x.shape[-1] != int(R.shape[0]):
            raise ValueError(
                f"donor hidden dim {x.shape[-1]} does not match key donor dim {int(R.shape[0])}")
        device = x.device
        R = R.to(device=device, dtype=work)
        donor_mean = donor_mean.to(device=device, dtype=work)
        target_mean = target_mean.to(device=device, dtype=work)
        scale = self.scale.to(device=device, dtype=work)
        xw = x.to(work)
        projected = ((xw - donor_mean) @ R) * scale
        if R.shape[0] == R.shape[1]:
            mapped = projected + target_mean
            out = xw * (1.0 - strength) + mapped * strength if strength != 1.0 else mapped
        else:
            out = target_mean + projected * strength if strength != 1.0 else projected + target_mean
        return out.to(orig_dtype)


def load_token0_sink(path: str | Path) -> torch.Tensor:
    """The 5120-dim Qwen3-VL-32B token-0 attention sink (fp32), for injection."""
    with CheckpointReader(path) as reader:
        keys = reader.keys()
        if not keys:
            raise ValueError(f"{path}: empty sink file")
        name = "token0_sink" if "token0_sink" in keys else keys[0]
        return reader.tensor(name).float().clone()
