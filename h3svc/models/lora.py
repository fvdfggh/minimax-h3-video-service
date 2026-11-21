"""Merge MiniMax-H3 turbo LoRAs into the standalone DiT weights.

The production director graph does not run the LoRA on the fly: it merges every
patched weight once, then the forward keeps the plain W8A8 ConvRot kernel
(``ComfyUI_MiniMaxH3_Director_Opt/h3mg/lora_materialize.py``, the
``H3MG_LORA_MODE=merge`` path). This module reproduces that merge:

    W_f32   = dequant(q, scale)                       # rotate back to the basis
    W_f32  += strength * alpha/rank * (B @ A)         # fp32 delta
    q, s    = quantize_int8_convrot(W_f32, groupsize) # back to int8 rows

so the sampler in :mod:`h3svc.models.dit` needs no LoRA-aware branches.

Two deviations from ComfyUI, each confined to one int8 quantization step:

* the dequantized base and the merge stay in fp32 (ComfyUI round-trips the base
  through fp16 via ``lora_compute_dtype``);
* requantization is round-to-nearest without stochastic rounding (ComfyUI seeds
  a +/-1 LSB dither per weight key). Both only move an int8 code by one count.

Dense targets (the fp32 ``token_refiner``) follow ComfyUI exactly: the temp
weight is fp16, the delta is added in fp16, and the result is stored back as
fp32.
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn as nn

from .dit import _hadamard, _rotate_groups, dequant_convrot

log = logging.getLogger(__name__)

#: Production LoRA per DiT variant, straight from ``_r329_1seg.json``. ``None``
#: in :class:`ServiceConfig.lora` means "use these when the files exist".
PRODUCTION_LORAS: dict[str, tuple[tuple[str, float], ...]] = {
    "ref2va": (("minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors", 0.75),),
    "fl2va": (
        ("minimax_h3_fl2v_turbo_4step_v1.2_768p_comfyui_resized_avg_rank_64_bf16.safetensors", 1.0),
        ("TaoMate-H3-3step-ComfyUI.safetensors", 0.75),
    ),
}

class LoraFile:
    """One LoRA file: ``(up, down, alpha)`` per target module path.

    ``up`` is ``lora_B.weight`` and ``down`` is ``lora_A.weight`` (ComfyUI's
    naming), so the delta is ``up @ down``. Paths drop the ``diffusion_model.``
    prefix and read ``blocks.3.attn.qkv_proj`` / ``token_refiner.blocks.0...``.
    """

    def __init__(self, path: str | Path, strength: float) -> None:
        from safetensors import safe_open

        self.path = Path(path)
        self.strength = float(strength)
        self.entries: dict[str, tuple[torch.Tensor, torch.Tensor, float | None]] = {}
        with safe_open(str(self.path), framework="pt", device="cpu") as fh:
            keys = set(fh.keys())
            for key in sorted(keys):
                if not key.endswith(".lora_B.weight"):
                    continue
                base = key[: -len(".lora_B.weight")]
                down_key = f"{base}.lora_A.weight"
                if down_key not in keys:
                    continue
                name = base[len("diffusion_model."):] if base.startswith("diffusion_model.") else base
                alpha_key = f"{base}.alpha"
                alpha = float(fh.get_tensor(alpha_key).item()) if alpha_key in keys else None
                self.entries[name] = (fh.get_tensor(key).clone(), fh.get_tensor(down_key).clone(), alpha)

    def __len__(self) -> int:
        return len(self.entries)

    def names_under(self, prefix: str) -> list[str]:
        head = prefix + "."
        return [name for name in self.entries if name.startswith(head)]

    def take(self, name: str) -> tuple[torch.Tensor, torch.Tensor, float | None]:
        """Pop one entry: the tensors are freed as soon as they are merged."""
        return self.entries.pop(name)


def _delta(up: torch.Tensor, down: torch.Tensor, alpha: float | None,
           strength: float, device: torch.device) -> torch.Tensor:
    """``strength * alpha/rank * (up @ down)`` in fp32 (ComfyUI's formula)."""
    scale = strength * (alpha / down.shape[0] if alpha is not None else 1.0)
    return torch.mm(
        up.to(device=device, dtype=torch.float32),
        down.to(device=device, dtype=torch.float32),
    ).mul_(scale)


def _quant_convrot(w: torch.Tensor, group: int,
                   device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 -> INT8 ConvRot rows, via the same registry ComfyUI quantizes with."""
    try:
        import comfy_kitchen as ck

        impl = ck.registry.get_implementation(
            "quantize_int8_convrot_weight",
            kwargs={"weight": w, "group_size": group, "stochastic_rounding": 0},
        )
        return impl(w, group, stochastic_rounding=0)
    except Exception as exc:  # noqa: BLE001 - any backend gap falls back to the math
        log.debug("fused convrot quantize unavailable (%r); rotating explicitly", exc)
        rotated = _rotate_groups(w, _hadamard(group, device).transpose(0, 1).contiguous(), group)
        scale = rotated.abs().amax(dim=-1, keepdim=True).div_(127.0).clamp_(min=1e-30)
        q = rotated.div_(scale).round_().clamp_(-128.0, 127.0).to(torch.int8)
        return q, scale


def merge_int8_linear(module: nn.Module, up: torch.Tensor, down: torch.Tensor,
                      alpha: float | None, strength: float, device: torch.device) -> None:
    """Dequantize, add the delta, rotate and requantize one ConvRot Linear."""
    group = int(module.quant.get("convrot_groupsize") or 256)
    orig_device = module.weight.device
    scale = module.weight_scale.data.to(device=device, dtype=torch.float32)
    w = dequant_convrot(module.weight.data.to(device=device), scale, group)
    w.add_(_delta(up, down, alpha, strength, device))
    q, scale_new = _quant_convrot(w, group, device)
    module.weight = nn.Parameter(q.to(device=orig_device), requires_grad=False)
    module.weight_scale = nn.Parameter(scale_new.reshape(-1, 1).float().to(device=orig_device),
                                       requires_grad=False)


def merge_dense_linear(module: nn.Module, up: torch.Tensor, down: torch.Tensor,
                       alpha: float | None, strength: float, device: torch.device) -> None:
    """fp16 temp weight + fp16 delta, stored back at the weight's own dtype."""
    weight = module.weight.data
    merged = weight.to(device=device, dtype=torch.float16)
    merged.add_(_delta(up, down, alpha, strength, device).to(torch.float16))
    module.weight.data = merged.to(device=weight.device, dtype=weight.dtype)


def merge_linear(module: nn.Module, up: torch.Tensor, down: torch.Tensor,
                 alpha: float | None, strength: float, device: torch.device) -> str:
    if getattr(module, "is_int8", False):
        merge_int8_linear(module, up, down, alpha, strength, device)
        return "int8"
    merge_dense_linear(module, up, down, alpha, strength, device)
    return "dense"


def resolve_files(config, model: str) -> list[tuple[Path, float]]:
    """LoRA files for ``model``: explicit ``--lora`` values, else production."""
    if config.lora is not None:
        return [(Path(path), strength) for path, strength in config.lora]
    out: list[tuple[Path, float]] = []
    for filename, strength in PRODUCTION_LORAS.get(model, ()):
        path = config.models_dir / "loras" / filename
        if path.is_file():
            out.append((path, strength))
        else:
            log.warning("production LoRA for %s not found at %s; running without it", model, path)
    return out
