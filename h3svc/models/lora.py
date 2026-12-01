"""Merge MiniMax-H3 turbo LoRAs into the standalone DiT weights.

The production director graph does not run the LoRA on the fly: it merges every
patched weight once, then the forward keeps the plain W8A8 ConvRot kernel
(``ComfyUI_MiniMaxH3_Director_Opt/h3mg/lora_materialize.py``, the
``H3MG_LORA_MODE=merge`` path). This module reproduces that merge:

    W_f32   = dequant(q, scale)                       # rotate back to the basis
    W_f32  += strength * alpha/rank * (B @ A)         # fp32 delta
    q, s    = quantize_int8_convrot(W_f32, groupsize) # back to int8 rows

so the sampler in :mod:`h3svc.models.dit` needs no LoRA-aware branches.

The int8 path reproduces ``ModelPatcher.patch_weight_to_device`` step for step
(``comfy/model_patcher.py:922``, ``comfy/weight_adapter/lora.py:224``):

    temp   = dequant(q, scale, dtype=orig_dtype)      # orig_dtype == compute (fp16)
    delta  = mm(up.f32, down.f32) * (strength * alpha/rank)
    temp  += delta.to(temp.dtype)                     # add in the weight dtype
    q, s   = quantize_int8_convrot(temp, group,
                                   stochastic_rounding=CRC32(full_key))

The stochastic-rounding seed is ``comfy.utils.string_to_seed`` over the patched
state-dict key (``"diffusion_model.blocks.0.attn.qkv_proj.weight"``); passing
the bare module name would dither every row against the wrong noise and shift a
few percent of the int8 codes. Dense targets (the ``token_refiner``) follow the
same adapter math: fp16 temp weight, fp16 delta, stored back at the weight dtype.
"""

from __future__ import annotations

import logging
import threading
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
        from .checkpoint import CheckpointReader

        self.path = Path(path)
        self.strength = float(strength)
        self.entries: dict[str, tuple[torch.Tensor, torch.Tensor, float | None]] = {}
        with CheckpointReader(self.path) as reader:
            keys = set(reader.keys())
            for key in sorted(keys):
                if not key.endswith(".lora_B.weight"):
                    continue
                base = key[: -len(".lora_B.weight")]
                down_key = f"{base}.lora_A.weight"
                if down_key not in keys:
                    continue
                name = base[len("diffusion_model."):] if base.startswith("diffusion_model.") else base
                alpha_key = f"{base}.alpha"
                alpha = float(reader.tensor(alpha_key).item()) if alpha_key in keys else None
                self.entries[name] = (reader.tensor(key).clone(), reader.tensor(down_key).clone(), alpha)

    def __len__(self) -> int:
        return len(self.entries)

    def names_under(self, prefix: str) -> list[str]:
        head = prefix + "."
        return [name for name in self.entries if name.startswith(head)]

    def take(self, name: str) -> tuple[torch.Tensor, torch.Tensor, float | None]:
        """Pop one entry: the tensors are freed as soon as they are merged."""
        return self.entries.pop(name)


#: one fp32 delta buffer per merge lane: the product is as large as the weight
#: (up to 462 MB for a qkv), and allocating it per target cost more than the
#: matmul itself under WDDM. Reused across targets; freed with its lane thread.
_MERGE_SCRATCH = threading.local()


def _delta(up: torch.Tensor, down: torch.Tensor, alpha: float | None,
           strength: float, device: torch.device) -> torch.Tensor:
    """``strength * alpha/rank * (up @ down)`` in fp32 (ComfyUI's formula).

    Written into a per-lane scratch buffer; the caller must consume the result
    before the next merge on the same thread.
    """
    up32 = up.to(device=device, dtype=torch.float32)
    down32 = down.to(device=device, dtype=torch.float32)
    shape = (up32.shape[0], down32.shape[1])
    buf = getattr(_MERGE_SCRATCH, "delta", None)
    if buf is None or tuple(buf.shape) != shape or buf.device != up32.device:
        buf = torch.empty(shape, dtype=torch.float32, device=up32.device)
        _MERGE_SCRATCH.delta = buf
    torch.mm(up32, down32, out=buf)
    scale = strength * (alpha / down.shape[0] if alpha is not None else 1.0)
    return buf.mul_(scale)


def string_to_seed(data: str) -> int:
    """Verbatim ``comfy.utils.string_to_seed`` (CRC-32, same init/xorout)."""
    crc = 0xFFFFFFFF
    for ch in data:
        crc ^= ord(ch)
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0xEDB88320
            else:
                crc >>= 1
    return crc ^ 0xFFFFFFFF


#: ``_INT8_DEQUANT_DTYPE_TO_CODE`` in comfy_kitchen/tensor/int8.py
_DEQUANT_FP16 = 1


def _dequant_convrot_fp16(q: torch.Tensor, scale: torch.Tensor,
                          group: int) -> torch.Tensor:
    """INT8 rows -> fp16 weights, the dtype ComfyUI merges in.

    ``cast_to_device(weight, device, lora_compute_dtype)`` dequantizes with the
    module's ``orig_dtype`` — the load-time compute dtype, fp16 on these cards.
    """
    try:
        return torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype(
            q, scale, group, _DEQUANT_FP16)
    except (AttributeError, RuntimeError) as exc:
        log.debug("fused fp16 convrot dequant unavailable (%r); fp32 then cast", exc)
        return dequant_convrot(q, scale, group).to(torch.float16)


def _quant_convrot(w: torch.Tensor, group: int, device: torch.device,
                   seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """fp16/fp32 -> INT8 ConvRot rows, via the same registry ComfyUI quantizes with."""
    try:
        import comfy_kitchen as ck

        impl = ck.registry.get_implementation(
            "quantize_int8_convrot_weight",
            kwargs={"weight": w, "group_size": group, "stochastic_rounding": seed},
        )
        return impl(w, group, stochastic_rounding=seed)
    except Exception as exc:  # noqa: BLE001 - any backend gap falls back to the math
        log.debug("fused convrot quantize unavailable (%r); rotating explicitly", exc)
        rotated = _rotate_groups(w, _hadamard(group, device).transpose(0, 1).contiguous(), group)
        scale = rotated.abs().amax(dim=-1, keepdim=True).div_(127.0).clamp_(min=1e-30)
        q = rotated.div_(scale).round_().clamp_(-128.0, 127.0).to(torch.int8)
        return q, scale


def merge_int8_linear(module: nn.Module, up: torch.Tensor, down: torch.Tensor,
                      alpha: float | None, strength: float, device: torch.device,
                      key: str | None = None) -> None:
    """Dequantize, add the delta, rotate and requantize one ConvRot Linear.

    The merged rows go back into the storage the weight already occupies. During
    the DiT build that storage is a view of the block's pinned host buffer, so
    the download lands in pinned memory (3.3 GB/s instead of 1.4) and the
    pageable->pinned flatten has nothing left to copy.
    """
    group = int(module.quant.get("convrot_groupsize") or 256)
    weight = module.weight.data
    orig_device = weight.device
    scale = module.weight_scale.data.to(device=device, dtype=torch.float32)
    w = _dequant_convrot_fp16(weight.to(device=device), scale, group)
    w.add_(_delta(up, down, alpha, strength, device).to(torch.float16))
    seed = string_to_seed(key) if key else 0
    q, scale_new = _quant_convrot(w, group, device, seed)
    new_scale = scale_new.reshape(-1, 1).float()
    scale_dst = module.weight_scale.data
    if (orig_device.type == "cpu" and q.shape == weight.shape
            and q.dtype == weight.dtype and new_scale.shape == scale_dst.shape):
        non_blocking = weight.is_pinned()
        weight.copy_(q, non_blocking=non_blocking)
        scale_dst.copy_(new_scale)
        if non_blocking:
            # the caller publishes this host buffer next; wait for the DMA
            torch.cuda.synchronize(q.device)
        return
    module.weight = nn.Parameter(q.to(device=orig_device), requires_grad=False)
    module.weight_scale = nn.Parameter(new_scale.to(device=orig_device),
                                       requires_grad=False)


def merge_dense_linear(module: nn.Module, up: torch.Tensor, down: torch.Tensor,
                       alpha: float | None, strength: float, device: torch.device) -> None:
    """fp16 temp weight + fp16 delta, stored back at the weight's own dtype."""
    weight = module.weight.data
    merged = weight.to(device=device, dtype=torch.float16)
    merged.add_(_delta(up, down, alpha, strength, device).to(torch.float16))
    if weight.device.type == "cpu" and weight.shape == merged.shape:
        non_blocking = weight.is_pinned()
        weight.copy_(merged.to(dtype=weight.dtype), non_blocking=non_blocking)
        if non_blocking:
            torch.cuda.synchronize(merged.device)
    else:
        module.weight.data = merged.to(device=weight.device, dtype=weight.dtype)


def merge_linear(module: nn.Module, up: torch.Tensor, down: torch.Tensor,
                 alpha: float | None, strength: float, device: torch.device,
                 key: str | None = None) -> str:
    """``key`` is the ComfyUI patch key (``diffusion_model....weight``); the int8
    requant dither seed is derived from it, so it must be the full key."""
    if getattr(module, "is_int8", False):
        merge_int8_linear(module, up, down, alpha, strength, device, key=key)
        return "int8"
    merge_dense_linear(module, up, down, alpha, strength, device)
    return "dense"


def merge_batch(items: list[tuple], device: torch.device) -> int:
    """Merge one block's targets, overlapping upload, kernels and download.

    ``items`` is ``(module, up, down, alpha, strength, key)`` per target. When
    every target is a ConvRot int8 weight already sitting in pinned host memory,
    the block's H2D runs on its own stream two targets ahead of the kernels and
    the requantized rows go back on a third stream: an x4 link here carries
    ~3.1 GB/s each way and 5.6 GB/s both ways at once, so the round trip stops
    being serial. Each target still runs the exact ``merge_int8_linear``
    sequence on the same tensors, so the bytes are identical either way.
    """
    if not items:
        return 0
    pipelined = device.type == "cuda" and all(
        getattr(module, "is_int8", False)
        and module.weight.data.device.type == "cpu"
        and module.weight.data.is_pinned()
        for module, *_ in items)
    if not pipelined:
        for module, up, down, alpha, strength, key in items:
            merge_linear(module, up, down, alpha, strength, device, key=key)
        return len(items)

    compute = torch.cuda.current_stream(device)
    upload = torch.cuda.Stream(device=device)
    download = torch.cuda.Stream(device=device)
    staged: list = [None] * len(items)

    def issue(index: int) -> None:
        module = items[index][0]
        weight = module.weight.data
        scale = module.weight_scale.data
        with torch.cuda.stream(upload):
            gpu_w = weight.to(device=device, non_blocking=True)
            gpu_s = scale.to(device=device, dtype=torch.float32, non_blocking=True)
            gpu_w.record_stream(compute)
            gpu_s.record_stream(compute)
            event = torch.cuda.Event()
            event.record(upload)
        staged[index] = (gpu_w, gpu_s, event)

    issue(0)
    if len(items) > 1:
        issue(1)
    merged = 0
    for index, (module, up, down, alpha, strength, key) in enumerate(items):
        gpu_w, gpu_s, event = staged[index]
        staged[index] = None
        compute.wait_event(event)
        group = int(module.quant.get("convrot_groupsize") or 256)
        w = _dequant_convrot_fp16(gpu_w, gpu_s, group)
        w.add_(_delta(up, down, alpha, strength, device).to(torch.float16))
        seed = string_to_seed(key) if key else 0
        q, scale_new = _quant_convrot(w, group, device, seed)
        new_scale = scale_new.reshape(-1, 1).float()
        weight = module.weight.data
        scale = module.weight_scale.data
        merged += 1
        if q.shape != weight.shape or q.dtype != weight.dtype:
            # a parameter swap would leave the flat buffer the streamer publishes
            # holding the unmerged rows, so this counts as a corrupt merge
            raise RuntimeError(
                f"LoRA merge changed {key!r} from {tuple(weight.shape)} {weight.dtype} "
                f"to {tuple(q.shape)} {q.dtype}")
        q.record_stream(download)
        new_scale.record_stream(download)
        with torch.cuda.stream(download):
            download.wait_stream(compute)
            weight.copy_(q, non_blocking=True)
            scale.copy_(new_scale, non_blocking=True)
        if index + 2 < len(items):
            issue(index + 2)
    done = torch.cuda.Event()
    done.record(download)
    # the caller publishes this block's host buffer right after this returns
    done.synchronize()
    return merged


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
