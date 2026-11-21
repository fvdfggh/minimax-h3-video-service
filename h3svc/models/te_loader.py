"""Load the Qwen3-VL text tower from the H3 text encoder checkpoint.

On-disk names are the HF Qwen3-VL ones (``model.*`` for the text tower,
``visual.*`` for the vision tower); our module tree uses ``text.*`` and
``vision.*``, so only the root namespace is renamed. The checkpoint is int8
ConvRot for every projection; norms and the embedding table stay dense.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn

from .te import (
    DEFAULT_NORM_EPS,
    DEFAULT_ROPE_THETA,
    EMBEDDING_DTYPE,
    TextEncoderModel,
    VisionTower,
)
from .tensor_index import CheckpointIndex, read_index
from .weights import assign_param, get_module, materialize

ROOT_ALIASES = {"model": "text", "visual": "vision"}


def te_kwargs_from_derived(derived: dict[str, Any]) -> dict[str, Any]:
    """Map a ``mapping.json`` text-encoder ``derived`` block to tower arguments."""
    required = ("vocab_size", "text_hidden_size", "text_layers", "text_heads",
                "kv_heads", "head_dim", "mlp_intermediate")
    missing = [key for key in required if not derived.get(key)]
    if missing:
        raise ValueError(f"text encoder plan is incomplete: {', '.join(missing)}")
    return {
        "vocab_size": int(derived["vocab_size"]),
        "hidden_size": int(derived["text_hidden_size"]),
        "num_layers": int(derived["text_layers"]),
        "num_heads": int(derived["text_heads"]),
        "num_kv_heads": int(derived["kv_heads"]),
        "head_dim": int(derived["head_dim"]),
        "intermediate_size": int(derived["mlp_intermediate"]),
        "rope_theta": DEFAULT_ROPE_THETA,
        "eps": DEFAULT_NORM_EPS,
    }


def build_text_encoder(plan: dict[str, Any], dtype: torch.dtype | None = None, device: str = "meta") -> TextEncoderModel:
    """Instantiate the tower shape from the plan without allocating weights."""
    with torch.device(device):
        model = TextEncoderModel(text=te_kwargs_from_derived(plan["derived"]), dtype=dtype)
    model.eval()
    return model


def target_path(rel: str) -> str:
    head, _, rest = rel.partition(".")
    mapped = ROOT_ALIASES.get(head)
    return f"{mapped}.{rest}" if mapped else rel


def text_layer_index(rel: str) -> int | None:
    parts = rel.split(".")
    if len(parts) > 2 and parts[0] == "model" and parts[1] == "layers" and parts[2].isdigit():
        return int(parts[2])
    return None


def _param_dtype(target: str, dtype: torch.dtype) -> torch.dtype:
    if target.endswith("embed_tokens.weight") or target.endswith("pos_embed.weight"):
        return EMBEDDING_DTYPE
    return dtype


def load_te_weights(
    root: nn.Module,
    path: str | Path,
    *,
    prefix: str = "",
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
    layer_range: tuple[int, int] | None = None,
    index: CheckpointIndex | None = None,
    cache_dir: str | Path | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Assign checkpoint tensors into ``root`` (in place).

    ``prefix`` strips a leading key namespace, so one block can be filled with
    ``root=block, prefix="model.layers.0"``. ``layer_range`` restricts which text
    layers are loaded; everything outside ``model.layers.*`` (the embedding) is
    always loaded. Vision tensors are skipped: only the text tower is built.
    """
    from safetensors import safe_open

    path = Path(path)
    index = index or read_index(path, cache_dir=Path(cache_dir) if cache_dir else None)
    prefix_dot = f"{prefix}." if prefix else ""
    keys = [k for k in index.tensors if k.startswith(prefix_dot)]
    stats: dict[str, Any] = {
        "tensors": 0,
        "int8_modules": 0,
        "dense_params": 0,
        "vision_tensors": 0,
        "bytes": 0,
        "loaded": [],
    }
    total = len(keys)
    with safe_open(str(path), framework="pt", device="cpu") as fh:
        for done, key in enumerate(keys, 1):
            rel = key[len(prefix_dot):]
            if rel.startswith("visual."):
                stats["vision_tensors"] += 1
                if progress is not None:
                    progress(done, total)
                continue
            if rel.endswith(".comfy_quant"):
                if progress is not None:
                    progress(done, total)
                continue
            layer = text_layer_index(rel)
            if layer is not None and layer_range is not None and not (layer_range[0] <= layer < layer_range[1]):
                if progress is not None:
                    progress(done, total)
                continue

            target = target_path(rel)
            base, _, param = target.rpartition(".")
            info = index.tensors[key]
            if param == "weight_scale":
                continue
            if param == "weight" and f"{prefix_dot}{rel[: -len('weight')]}weight_scale" in index.tensors:
                module = get_module(root, base)
                if not hasattr(module, "load_int8"):
                    raise TypeError(f"{key}: int8 tensors target a module without load_int8")
                quant = info.quant or {}
                if not quant:
                    raise ValueError(f"{key}: int8 weight has no comfy_quant spec")
                scale_key = f"{prefix_dot}{rel[: -len('weight')]}weight_scale"
                weight = materialize(fh.get_tensor(key), device)
                scale = materialize(fh.get_tensor(scale_key), device)
                module.load_int8(weight, scale, quant)
                stats["int8_modules"] += 1
                stats["tensors"] += 2
                stats["bytes"] += weight.numel() + scale.numel() * scale.element_size()
            elif param in ("weight", "bias"):
                owner = get_module(root, base) if base else root
                value = materialize(fh.get_tensor(key), device, _param_dtype(target, dtype))
                assign_param(owner, param, value)
                stats["dense_params"] += 1
                stats["tensors"] += 1
                stats["bytes"] += value.numel() * value.element_size()
            else:
                raise KeyError(f"{key}: unsupported parameter name {param!r}")
            stats["loaded"].append(rel)
            if progress is not None:
                progress(done, total)
    return stats


def missing_params(root: nn.Module, loaded: set[str]) -> list[str]:
    """Names of dense parameters the checkpoint did not provide."""
    mapped = {target_path(rel) for rel in loaded}
    return sorted(
        name
        for name, _ in root.named_parameters()
        if not name.endswith("weight_scale") and not name.startswith("vision.") and name not in mapped
    )


def build_vision_tower(out_hidden_size: int, dtype: torch.dtype | None = None,
                       device: str = "meta") -> VisionTower:
    """Instantiate the Qwen3-VL vision tower shape without allocating weights."""
    with torch.device(device):
        tower = VisionTower(out_hidden_size, dtype=dtype)
    tower.eval()
    return tower


def load_vision_weights(
    root: nn.Module,
    path: str | Path,
    *,
    prefix: str = "visual",
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
    index: CheckpointIndex | None = None,
    cache_dir: str | Path | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Load the vision tower's dense BF16 tensors (no quantized projections).

    The H3 text-encoder checkpoint stores the ViT in BF16 and the text tower in
    int8 ConvRot; a vision tensor that comes with a ``weight_scale`` would mean
    an unexpected re-export, so fail loudly instead of guessing.
    """
    from safetensors import safe_open

    path = Path(path)
    index = index or read_index(path, cache_dir=Path(cache_dir) if cache_dir else None)
    prefix_dot = f"{prefix}."
    keys = [k for k in index.tensors if k.startswith(prefix_dot)]
    stats: dict[str, Any] = {"tensors": 0, "params": 0, "bytes": 0}
    total = len(keys)
    with safe_open(str(path), framework="pt", device="cpu") as fh:
        for done, key in enumerate(keys, 1):
            rel = key[len(prefix_dot):]
            base, _, param = rel.rpartition(".")
            if param == "weight_scale" or rel.endswith(".comfy_quant"):
                raise ValueError(f"{key}: the vision tower is expected to be dense BF16")
            if param not in ("weight", "bias"):
                raise KeyError(f"{key}: unsupported parameter name {param!r}")
            value = materialize(fh.get_tensor(key), device, dtype)
            assign_param(get_module(root, base), param, value)
            stats["params"] += 1
            stats["tensors"] += 1
            stats["bytes"] += value.numel() * value.element_size()
            if progress is not None:
                progress(done, total)
    return stats
