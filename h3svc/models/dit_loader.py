"""Load H3 DiT weights from a safetensors checkpoint into the standalone model.

On-disk names equal attribute paths of :class:`MiniMaxH3Model`, so no renaming
table is needed. INT8 ConvRot modules are detected by the presence of a sibling
``weight_scale`` tensor; the quantization spec comes from the ``comfy_quant``
JSON next to the module, parsed by the header index.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn

from .checkpoint import CheckpointReader
from .dit import Linear, MiniMaxH3Model
from .tensor_index import CheckpointIndex, read_index
from .weights import assign_param as _assign
from .weights import get_module as _get_module
from .weights import materialize as _materialize

PATCH_SIZE = (1, 2, 2)
# buffers that must stay fp32 regardless of the compute dtype
FP32_BUFFERS = ("adaln_t_table", "rope.inv_freq")


def model_kwargs_from_derived(derived: dict[str, Any], patch_size=PATCH_SIZE) -> dict[str, Any]:
    """Map a ``mapping.json`` DiT ``derived`` block to constructor arguments."""
    required = ("hidden_size", "attention_inner", "head_dim", "layers", "ffn_hidden",
                "time_embed_dim", "cond_width", "video_token_dim", "audio_token_dim")
    missing = [key for key in required if not derived.get(key)]
    if missing:
        raise ValueError(f"DiT plan is incomplete: {', '.join(missing)}")
    patch_elems = patch_size[0] * patch_size[1] * patch_size[2]
    video_token_dim = int(derived["video_token_dim"])
    if video_token_dim % patch_elems:
        raise ValueError(f"video token dim {video_token_dim} is not a multiple of patch {patch_size}")
    return {
        "hidden_size": int(derived["hidden_size"]),
        "num_layers": int(derived["layers"]),
        "token_refiner_num_layers": int(derived.get("token_refiner_layers") or 0),
        "num_attention_heads": int(derived["attention_inner"]) // int(derived["head_dim"]),
        "attention_head_dim": int(derived["head_dim"]),
        "ffn_hidden_size": int(derived["ffn_hidden"]),
        "latents_dim": video_token_dim // patch_elems,
        "audio_latents_dim": int(derived["audio_token_dim"]),
        "patch_size": tuple(patch_size),
        "text_dim": int(derived["cond_width"]),
        "time_embed_dim": int(derived["time_embed_dim"]),
        "timestep_input_dim": int(derived.get("timestep_input_dim") or 256),
        "time_embed_hidden_size": int(derived.get("time_embed_hidden") or 5376),
        "rope_inv_freq_len": int(derived.get("rope_freqs") or 16),
        "adaln_curve_grid": derived.get("curve_points"),
        "adaln_rank": int(derived.get("adaln_rank") or 0),
        "interval_time_embedding": bool(derived.get("interval_time_embedding")),
    }


def build_dit(plan: dict[str, Any], dtype: torch.dtype | None = None, device: str = "meta") -> MiniMaxH3Model:
    """Instantiate the model shape described by one DiT file plan.

    The default ``meta`` device allocates no storage: a full 50-block model would
    otherwise need tens of GB of dense fp32 scratch before any weight is loaded.
    """
    with torch.device(device):
        model = MiniMaxH3Model(**model_kwargs_from_derived(plan["derived"]), dtype=dtype)
    model.eval()
    return model


def _in_block_range(rel: str, block_range: tuple[int, int] | None) -> bool:
    if block_range is None:
        return True
    parts = rel.split(".")
    if len(parts) > 2 and parts[0] == "blocks" and parts[1].isdigit():
        return block_range[0] <= int(parts[1]) < block_range[1]
    return True


def load_dit_weights(
    root: nn.Module,
    path: str | Path,
    *,
    prefix: str = "",
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cpu",
    block_range: tuple[int, int] | None = None,
    index: CheckpointIndex | None = None,
    cache_dir: str | Path | None = None,
    progress: Callable[[int, int], None] | None = None,
    reader: CheckpointReader | None = None,
) -> dict[str, Any]:
    """Assign checkpoint tensors into ``root`` (in place).

    ``prefix`` strips a leading key namespace, so a single block can be filled by
    passing ``root=block, prefix="blocks.0"``. ``block_range`` loads only the
    listed DiT blocks and everything outside ``blocks.*``, which is what the
    CPU-offload path uses. Tensors are materialized on ``device`` directly.

    Pass ``reader`` to reuse one mapping across blocks; otherwise this call maps
    the file for its own duration.
    """
    path = Path(path)
    index = index or read_index(path, cache_dir=Path(cache_dir) if cache_dir else None)
    prefix_dot = f"{prefix}." if prefix else ""
    keys = [k for k in index.tensors if k.startswith(prefix_dot)]
    stats: dict[str, Any] = {
        "tensors": 0,
        "int8_modules": 0,
        "dense_params": 0,
        "buffers": 0,
        "skipped": 0,
        "bytes": 0,
        "loaded": [],
    }
    total = len(keys)
    own_reader = reader is None
    reader = reader or CheckpointReader(path)
    try:
        for done, key in enumerate(keys, 1):
            rel = key[len(prefix_dot):]
            if not _in_block_range(rel, block_range):
                stats["skipped"] += 1
                continue
            info = index.tensors[key]
            base, _, param = rel.rpartition(".")

            if param == "weight_scale":
                continue  # consumed together with the int8 weight
            if param == "weight" and f"{prefix_dot}{base}.weight_scale" in index.tensors:
                scale_key = f"{prefix_dot}{base}.weight_scale"
                module = _get_module(root, base)
                if not hasattr(module, "load_int8"):
                    raise TypeError(f"{key}: int8 tensors target a module without load_int8")
                quant = info.quant or {}
                if not quant:
                    raise ValueError(f"{key}: int8 weight has no comfy_quant spec")
                weight = _materialize(reader.tensor(key), device)
                scale = _materialize(reader.tensor(scale_key), device)
                module.load_int8(weight, scale, quant)
                stats["int8_modules"] += 1
                stats["tensors"] += 2
                stats["bytes"] += weight.numel() + scale.numel() * scale.element_size()
            elif rel in FP32_BUFFERS:
                value = _materialize(reader.tensor(key), device, torch.float32)
                owner = _get_module(root, base) if base else root
                _assign(owner, param, value)
                stats["buffers"] += 1
                stats["tensors"] += 1
                stats["bytes"] += value.numel() * value.element_size()
            elif param in ("weight", "bias"):
                owner = _get_module(root, base) if base else root
                # ComfyUI loads every Linear through mixed-precision ops, whose
                # Parameter dtype is the compute dtype: the on-disk tensor is
                # stored at fp16 and cast up per forward. The checkpoint's fp32
                # islands (patch projs, final heads) are therefore fp16-rounded
                # in memory; keeping them full fp32 shifts every patch embed.
                current = getattr(owner, param, None)
                target = current.dtype if isinstance(current, torch.Tensor) else dtype
                tensor = reader.tensor(key)
                if isinstance(owner, Linear) and target != dtype:
                    value = _materialize(tensor, device, dtype).to(target)
                else:
                    value = _materialize(tensor, device, target)
                _assign(owner, param, value)
                stats["dense_params"] += 1
                stats["tensors"] += 1
                stats["bytes"] += value.numel() * value.element_size()
            else:
                raise KeyError(f"{key}: unsupported parameter name {param!r}")
            stats["loaded"].append(rel)
            if progress is not None:
                progress(done, total)
    finally:
        if own_reader:
            reader.close()
    return stats


def missing_params(root: nn.Module, loaded: set[str]) -> list[str]:
    """Names of dense parameters the checkpoint did not provide."""
    out = []
    for name, _ in root.named_parameters():
        if name.endswith("weight_scale"):
            continue
        if name not in loaded:
            out.append(name)
    return sorted(out)
