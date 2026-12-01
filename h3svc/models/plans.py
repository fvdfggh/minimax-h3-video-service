"""Checkpoint key -> planned module mapping.

The checkpoints on disk are ComfyUI-era int8_convrot exports whose layouts do not
match diffusers classes, so the loader is our own code. This module is the single
place that says which checkpoint tensor feeds which module, how it is stored
(dense / int8 convrot), and what structural facts we expect (block counts,
shapes, renames). The mapping report is what the future loading code will trust.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .specs import CHECKPOINT_SPECS, CheckpointSpec
from .tensor_index import CheckpointIndex, TensorInfo, read_index

CONVROT_FORMAT = "int8_tensorwise"
CONVROT_GROUPSIZE = 256

OP_INT8 = "int8_convrot_linear"
OP_LINEAR = "linear"
OP_NORM = "norm"
OP_LAYERNORM = "layernorm"
OP_CONV2D = "conv2d"
OP_CONV3D = "conv3d"
OP_EMBEDDING = "embedding"
OP_BUFFER = "buffer"
OP_VALUE = "value"


@dataclass(frozen=True)
class Rule:
    pattern: re.Pattern[str]
    module: str | None = None
    op: str = "auto"


def _r(pattern: str, module: str | None = None, op: str = "auto") -> Rule:
    return Rule(re.compile(pattern), module, op)


DIT_RULES: tuple[Rule, ...] = (
    _r(r"^adaln_t_table$", "time_curve.table", OP_BUFFER),
    _r(r"^time_embedder\.proj_(?P<io>in|out)\.(?P<param>weight|bias)$", "time_embedder.proj_{io}", OP_LINEAR),
    _r(r"^r_time_embedder\.proj_(?P<io>in|out)\.(?P<param>weight|bias)$", "r_time_embedder.proj_{io}", OP_LINEAR),
    _r(r"^rope\.inv_freq$", "rope.inv_freq", OP_BUFFER),
    _r(r"^video_patch_proj\.(?P<param>weight|bias)$", "embed.video_patch_proj", OP_LINEAR),
    _r(r"^audio_patch_proj\.(?P<param>weight|bias)$", "embed.audio_patch_proj", OP_LINEAR),
    _r(r"^condition_proj\.(?P<param>weight|bias)$", "embed.condition_proj", OP_LINEAR),
    _r(r"^blocks\.(?P<i>\d+)\.adaln_proj\.linear\.(?P<param>weight|bias)$", "blocks.{i}.adaln_proj.linear", OP_LINEAR),
    _r(r"^blocks\.(?P<i>\d+)\.adaln_proj\.linear_1\.(?P<param>weight|bias)$", "blocks.{i}.adaln_proj.linear_1", OP_LINEAR),
    _r(r"^blocks\.(?P<i>\d+)\.adaln_proj\.linear_2\.(?P<param>weight|bias)$", "blocks.{i}.adaln_proj.linear_2", OP_LINEAR),
    _r(r"^blocks\.(?P<i>\d+)\.attn\.(?P<proj>qkv_proj|out_proj)\.(?P<param>weight|weight_scale)$", "blocks.{i}.attn.{proj}", OP_INT8),
    _r(r"^blocks\.(?P<i>\d+)\.attn\.(?P<norm>q_norm|k_norm)\.weight$", "blocks.{i}.attn.{norm}", OP_NORM),
    _r(r"^blocks\.(?P<i>\d+)\.mlp\.(?P<fc>fc1|fc2)\.(?P<param>weight|weight_scale)$", "blocks.{i}.mlp.{fc}", OP_INT8),
    _r(r"^blocks\.(?P<i>\d+)\.(?P<norm>norm1|norm2)\.weight$", "blocks.{i}.{norm}", OP_NORM),
    _r(r"^token_refiner\.blocks\.(?P<i>\d+)\.attn\.(?P<proj>qkv_proj|out_proj)\.weight$", "token_refiner.blocks.{i}.attn.{proj}", OP_LINEAR),
    _r(r"^token_refiner\.blocks\.(?P<i>\d+)\.attn\.(?P<norm>q_norm|k_norm)\.weight$", "token_refiner.blocks.{i}.attn.{norm}", OP_NORM),
    _r(r"^token_refiner\.blocks\.(?P<i>\d+)\.mlp\.(?P<fc>fc1|fc2)\.weight$", "token_refiner.blocks.{i}.mlp.{fc}", OP_LINEAR),
    _r(r"^token_refiner\.blocks\.(?P<i>\d+)\.(?P<norm>norm1|norm2)\.weight$", "token_refiner.blocks.{i}.{norm}", OP_NORM),
    _r(r"^token_refiner\.final_norm\.weight$", "token_refiner.final_norm", OP_NORM),
    _r(r"^final_layer\.adaln_proj\.linear\.(?P<param>weight|bias)$", "final_layer.adaln_proj.linear", OP_LINEAR),
    _r(r"^final_layer\.(?P<proj>video_out|audio_out)\.(?P<param>weight|bias)$", "final_layer.{proj}", OP_LINEAR),
    _r(r"^final_layer\.norm\.weight$", "final_layer.norm", OP_NORM),
)

TE_RULES: tuple[Rule, ...] = (
    _r(r"^model\.embed_tokens\.weight$", "text.embed_tokens", OP_EMBEDDING),
    _r(r"^model\.layers\.(?P<i>\d+)\.(?P<norm>input_layernorm|post_attention_layernorm)\.weight$", "text.layers.{i}.{norm}", OP_NORM),
    _r(r"^model\.layers\.(?P<i>\d+)\.self_attn\.(?P<norm>q_norm|k_norm)\.weight$", "text.layers.{i}.self_attn.{norm}", OP_NORM),
    _r(r"^model\.layers\.(?P<i>\d+)\.self_attn\.(?P<proj>q_proj|k_proj|v_proj|o_proj)\.(?P<param>weight|weight_scale)$", "text.layers.{i}.self_attn.{proj}", OP_INT8),
    _r(r"^model\.layers\.(?P<i>\d+)\.mlp\.(?P<proj>gate_proj|up_proj|down_proj)\.(?P<param>weight|weight_scale)$", "text.layers.{i}.mlp.{proj}", OP_INT8),
    _r(r"^visual\.patch_embed\.proj\.(?P<param>weight|bias)$", "vision.patch_embed.proj", OP_CONV3D),
    _r(r"^visual\.pos_embed\.weight$", "vision.pos_embed", OP_EMBEDDING),
    _r(r"^visual\.blocks\.(?P<i>\d+)\.(?P<norm>norm1|norm2)\.(?P<param>weight|bias)$", "vision.blocks.{i}.{norm}", OP_LAYERNORM),
    _r(r"^visual\.blocks\.(?P<i>\d+)\.attn\.(?P<proj>qkv|proj)\.(?P<param>weight|bias)$", "vision.blocks.{i}.attn.{proj}", OP_LINEAR),
    _r(r"^visual\.blocks\.(?P<i>\d+)\.mlp\.(?P<fc>linear_fc1|linear_fc2)\.(?P<param>weight|bias)$", "vision.blocks.{i}.mlp.{fc}", OP_LINEAR),
    _r(r"^visual\.merger\.(?P<module>norm|linear_fc1|linear_fc2)\.(?P<param>weight|bias)$", "vision.merger.{module}", "auto"),
    _r(r"^visual\.deepstack_merger_list\.(?P<i>\d+)\.(?P<module>norm|linear_fc1|linear_fc2)\.(?P<param>weight|bias)$", "vision.deepstack_merger_list.{i}.{module}", "auto"),
)

# Encoder/decoder checkpoints keep their on-disk names in our implementation.
PASSTHROUGH_RULES: tuple[Rule, ...] = (_r(r"^(?P<rest>.+)$"),)

RULES: dict[str, tuple[Rule, ...]] = {
    "dit": DIT_RULES,
    "text_encoder": TE_RULES,
    "video_vae": PASSTHROUGH_RULES,
    "sol_vae": PASSTHROUGH_RULES,
    "audio_vae": PASSTHROUGH_RULES,
    "latent_upscaler": PASSTHROUGH_RULES,
}

TARGETS: dict[str, dict[str, Any]] = {
    "dit": {
        "class": "H3DiT (self-implemented; curve, dense or low-rank adaLN)",
        "load": "int8 ConvRot weights dequantized with comfy_kitchen eager kernel; dense fp tensors cast to runtime dtype",
        "notes": [
            "token_refiner blocks are dense fp, not int8",
            "curve exports read the final adaln from the 8-dim curve value; "
            "time-embedder exports feed it the full time embedding",
            "H3-Tiny few-step exports add r_time_embedder: emb(t) + emb_r(r - t)",
        ],
    },
    "text_encoder": {
        "class": "transformers.Qwen3VLTextModel + Qwen3VLVisionModel",
        "load": "rename 'model.' -> text tower, 'visual.' -> vision tower; int8 text projections dequantized per GEMM (weight-only, fp32 activations, as ComfyUI runs this encoder)",
        "notes": [
            "checkpoint is truncated to 50 text layers; no final norm and no lm_head",
            "the text tower must return the hidden state before any final norm",
            "vision rotary inv_freq is a non-persistent buffer and is absent on purpose",
        ],
    },
    "video_vae": {
        "class": "VideoVAE (CNN encoder + ViT-style decoder, self-implemented)",
        "load": "keep on-disk names; int8 convrot tensors stay int8 and run the kitchen W8A8 kernels",
        "notes": ["24 latent channels; decoder is 36 blocks over a 2048-wide latent"],
    },
    "sol_vae": {
        "class": "VideoVAE(noncausal=True) — NonCausalViT3DDecoder, self-implemented",
        "load": "keep on-disk names; int8 convrot tensors stay int8 and run the kitchen W8A8 kernels",
        "notes": ["24 decoder blocks, whole clip in one pass (16x16 local windows + 5 global rows per 5-latent block)"],
    },
    "audio_vae": {
        "class": "AudioVAE (BigVGAN decoder, self-implemented)",
        "load": "dense fp32 only; no quant tensors",
        "notes": ["21 residual blocks, 7 upsampling stages"],
    },
    "latent_upscaler": {
        "class": "LatentUpscaler3D (self-implemented)",
        "load": "dense fp16 only",
        "notes": ["18 in_blocks / 18 out_blocks, no attention"],
    },
}

_PARAM_SUFFIXES = ("weight_scale", "weight", "bias")


def _split_param(name: str) -> tuple[str, str]:
    for suffix in _PARAM_SUFFIXES:
        if name.endswith("." + suffix):
            return name[: -len(suffix) - 1], suffix
    return name, "value"


def _infer_op(info: TensorInfo, param: str) -> str:
    if info.quant:
        return OP_INT8
    ndim = len(info.shape)
    if param == "weight":
        if ndim >= 5:
            return OP_CONV3D
        if ndim == 4:
            return OP_CONV2D
        if ndim == 2:
            return OP_LINEAR
        if ndim == 1:
            return OP_NORM
    if param == "bias":
        return "bias"
    return OP_VALUE


def _quant_body(info: TensorInfo) -> dict[str, Any] | None:
    if not info.quant:
        return None
    return {
        "format": info.quant.get("format"),
        "convrot": info.quant.get("convrot"),
        "convrot_groupsize": info.quant.get("convrot_groupsize"),
    }


def _module_pattern(module: str) -> str:
    return re.sub(r"\.\d+(?=\.|$)", ".*", module)


def _issue(issues: list[str], ok: bool, message: str) -> None:
    if not ok:
        issues.append(message)


def _shape(modules: dict[str, dict], module: str, param: str = "weight") -> tuple[int, ...] | None:
    entry = modules.get(module)
    if not entry:
        return None
    tensor = entry["params"].get(param)
    return tuple(tensor["shape"]) if tensor else None


def _validate_dit(modules: dict[str, dict], issues: list[str]) -> dict[str, Any]:
    """Validate either time form of the DiT and derive its constructor facts.

    Two checkpoints exist in the wild: the 50-block exports store AdaLN in
    ComfyUI's curve form (``adaln_t_table`` + a shared 8-wide projection), while
    the H3-Tiny pruned/few-step exports keep a full time embedder and factor the
    block modulation through a rank bottleneck. Depth and FFN width are read
    from the tensors, so both load through the same constructor.
    """
    blocks = sorted({int(m.split(".")[1]) for m in modules if m.startswith("blocks.")})
    _issue(issues, bool(blocks), "checkpoint has no DiT blocks")
    _issue(issues, blocks == list(range(len(blocks))), f"diT block indices are not contiguous: {blocks[:3]}..{blocks[-3:] if blocks else []}")

    table = _shape(modules, "time_curve.table", "value")
    te_in = _shape(modules, "time_embedder.proj_in")
    te_out = _shape(modules, "time_embedder.proj_out")
    rte_in = _shape(modules, "r_time_embedder.proj_in")
    rte_out = _shape(modules, "r_time_embedder.proj_out")
    curve = table is not None
    _issue(issues, not (curve and (te_in or te_out)),
           "checkpoint has both adaln_t_table and a time embedder")
    _issue(issues, curve or bool(te_in and te_out),
           "checkpoint has neither adaln_t_table nor time_embedder")
    if curve:
        _issue(issues, table[-1] == 8, f"time curve table is not 8-wide: {table}")
        t_dim = 8
    elif te_in and te_out:
        _issue(issues, te_in[1] > 0 and te_out[0] > 0, f"time embedder shape odd: {te_in} -> {te_out}")
        _issue(issues, te_out[1] == te_in[0], f"time embedder in/out width disagree: {te_in} -> {te_out}")
        t_dim = te_out[0]
    else:
        t_dim = None
    _issue(issues, not (rte_in or rte_out) or bool(rte_in and rte_out),
           "interval time embedder is incomplete")
    if rte_in and rte_out:
        _issue(issues, rte_in == te_in and rte_out == te_out,
               f"interval time embedder {rte_in}->{rte_out} does not mirror {te_in}->{te_out}")

    hidden = inner = mod_out = None
    adaln_form = None
    rank_sizes: set[int] = set()
    for index in blocks:
        prefix = f"blocks.{index}"
        qkv = _shape(modules, f"{prefix}.attn.qkv_proj")
        out = _shape(modules, f"{prefix}.attn.out_proj")
        fc1 = _shape(modules, f"{prefix}.mlp.fc1")
        fc2 = _shape(modules, f"{prefix}.mlp.fc2")
        dense = _shape(modules, f"{prefix}.adaln_proj.linear")
        first = _shape(modules, f"{prefix}.adaln_proj.linear_1")
        second = _shape(modules, f"{prefix}.adaln_proj.linear_2")
        if not (qkv and out and fc1 and fc2 and (dense or (first and second))):
            issues.append(f"{prefix}: incomplete tensor set")
            continue
        if hidden is None:
            hidden, inner = qkv[1], out[1]
            _issue(issues, qkv[0] == inner * 3, f"qkv out {qkv[0]} != 3 * inner {inner}")
            _issue(issues, fc1[1] == hidden and fc2[0] == hidden, "mlp shapes do not match hidden size")
        for module in (f"{prefix}.attn.qkv_proj", f"{prefix}.attn.out_proj", f"{prefix}.mlp.fc1", f"{prefix}.mlp.fc2"):
            quant = modules[module]["params"].get("weight", {}).get("quant") or {}
            good = quant.get("format") == CONVROT_FORMAT and quant.get("convrot") is True and quant.get("convrot_groupsize") == CONVROT_GROUPSIZE
            _issue(issues, good, f"{module}: not an int8 ConvRot weight")
            scale = modules[module]["params"].get("weight_scale")
            _issue(issues, scale is not None and tuple(scale["shape"]) == (modules[module]["params"]["weight"]["shape"][0], 1), f"{module}: weight_scale shape mismatch")
        if first is not None or second is not None:
            if not (first and second):
                issues.append(f"{prefix}.adaln_proj: incomplete low-rank tensor set")
                continue
            _issue(issues, dense is None, f"{prefix}.adaln_proj: both dense and low-rank projections")
            rank_sizes.add(first[0])
            adaln_form = adaln_form or "lowrank"
            mod_out = second[0]
            _issue(issues, t_dim is not None and first[1] == t_dim,
                   f"{prefix}.adaln_proj.linear_1 in {first[1]} != time embed {t_dim}")
            _issue(issues, hidden is not None and second[0] == hidden * 18,
                   f"{prefix}.adaln_proj.linear_2 out {second[0]} != {hidden} * 18")
            _issue(issues, second[1] == first[0],
                   f"{prefix}.adaln_proj rank mismatch {first} / {second}")
        else:
            adaln_form = adaln_form or ("curve" if curve else "dense")
            mod_out = dense[0]
            _issue(issues, t_dim is not None and dense[1] == t_dim,
                   f"{prefix}.adaln_proj linear in {dense[1]} != time embed {t_dim}")
            _issue(issues, hidden is not None and dense[0] == hidden * 18,
                   f"{prefix}.adaln_proj out {dense[0]} != {hidden} * 18")
    _issue(issues, len(rank_sizes) <= 1, f"inconsistent adaLN ranks: {sorted(rank_sizes)}")
    adaln_rank = next(iter(rank_sizes), 0)

    refiner = sorted({int(m.split(".")[2]) for m in modules if m.startswith("token_refiner.blocks.")})
    _issue(issues, refiner == [0, 1], f"expected 2 token_refiner blocks, found {refiner}")
    for index in refiner:
        if modules.get(f"token_refiner.blocks.{index}.attn.qkv_proj", {}).get("params", {}).get("weight", {}).get("quant"):
            issues.append(f"token_refiner block {index} unexpectedly quantized")

    final_adaln = _shape(modules, "final_layer.adaln_proj.linear")
    _issue(issues, final_adaln is not None, "final_layer.adaln_proj.linear is missing")
    if final_adaln is not None and hidden is not None:
        _issue(issues, final_adaln[0] == hidden * 2, f"final_layer adaln out {final_adaln[0]} != {hidden} * 2")
        _issue(issues, t_dim is not None and final_adaln[1] == t_dim,
               f"final_layer adaln in {final_adaln[1]} != time embed {t_dim}")

    video_out = _shape(modules, "final_layer.video_out")
    audio_out = _shape(modules, "final_layer.audio_out")
    cond = _shape(modules, "embed.condition_proj")
    video_patch = _shape(modules, "embed.video_patch_proj")
    audio_patch = _shape(modules, "embed.audio_patch_proj")
    _issue(issues, video_patch is None or audio_patch is None or video_patch[1] == (video_out[0] if video_out else -1), "video patch/out dims disagree")
    _issue(issues, audio_patch is None or audio_out is None or audio_patch[1] == audio_out[0], "audio patch/out dims disagree")

    qkv = _shape(modules, f"blocks.{blocks[0]}.attn.qkv_proj") if blocks else None
    out = _shape(modules, f"blocks.{blocks[0]}.attn.out_proj") if blocks else None
    fc1 = _shape(modules, f"blocks.{blocks[0]}.mlp.fc1") if blocks else None
    rope = _shape(modules, "rope.inv_freq", "value")
    return {
        "hidden_size": qkv[1] if qkv else None,
        "attention_inner": out[1] if out else None,
        "num_heads": (out[1] // 128) if out else None,
        "head_dim": 128,
        "layers": len(blocks),
        "token_refiner_layers": len(refiner),
        "ffn_hidden": (fc1[0] // 2) if fc1 else None,
        "time_embed_dim": t_dim,
        "modulation_dims": (mod_out // hidden) if mod_out and hidden else None,
        "final_modulation_dims": (final_adaln[0] // hidden) if final_adaln and hidden else None,
        "curve_points": table[0] if table else None,
        "adaln_form": adaln_form,
        "adaln_rank": adaln_rank,
        "interval_time_embedding": bool(rte_in and rte_out),
        "timestep_input_dim": te_in[1] if te_in else None,
        "time_embed_hidden": te_in[0] if te_in else None,
        "cond_width": cond[1] if cond else None,
        "video_token_dim": video_patch[1] if video_patch else None,
        "audio_token_dim": audio_patch[1] if audio_patch else None,
        "rope_freqs": rope[0] if rope else None,
    }


def _validate_text(modules: dict[str, dict], issues: list[str]) -> dict[str, Any]:
    layers = sorted({int(m.split(".")[2]) for m in modules if m.startswith("text.layers.")})
    _issue(issues, layers == list(range(len(layers))), "text layer indices are not contiguous")
    _issue(issues, len(layers) == 50, f"expected 50 text layers, found {len(layers)}")
    _issue(issues, "text.norm" not in modules, "checkpoint unexpectedly contains a final text norm")
    _issue(issues, not any(m.startswith("lm_head") for m in modules), "checkpoint unexpectedly contains lm_head")

    embed = _shape(modules, "text.embed_tokens")
    _issue(issues, embed is not None and len(embed) == 2, f"embed_tokens shape odd: {embed}")
    if layers:
        prefix = f"text.layers.{layers[0]}"
        q = _shape(modules, f"{prefix}.self_attn.q_proj")
        k = _shape(modules, f"{prefix}.self_attn.k_proj")
        o = _shape(modules, f"{prefix}.self_attn.o_proj")
        fc1 = _shape(modules, f"{prefix}.mlp.gate_proj")
        _issue(issues, q is not None and k is not None and o is not None and q[0] == o[1], "text attention projections disagree")
        _issue(issues, q is not None and k is not None and q[0] % k[0] == 0, "text attention is not a clean GQA ratio")
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            key = f"{prefix}.self_attn.{proj}" if proj in ("q_proj", "k_proj", "v_proj", "o_proj") else f"{prefix}.mlp.{proj}"
            quant = modules.get(key, {}).get("params", {}).get("weight", {}).get("quant") or {}
            good = quant.get("format") == CONVROT_FORMAT and quant.get("convrot") is True
            _issue(issues, good, f"{key}: not an int8 ConvRot weight")

    vision_blocks = sorted({int(m.split(".")[2]) for m in modules if m.startswith("vision.blocks.")})
    _issue(issues, vision_blocks == list(range(len(vision_blocks))), "vision block indices are not contiguous")
    _issue(issues, len(vision_blocks) == 27, f"expected 27 vision blocks, found {len(vision_blocks)}")
    deepstack = sorted({int(m.split(".")[2]) for m in modules if m.startswith("vision.deepstack_merger_list.")})
    _issue(issues, deepstack == [0, 1, 2], f"expected 3 deepstack mergers, found {deepstack}")

    patch = _shape(modules, "vision.patch_embed.proj")
    _issue(issues, patch is not None and len(patch) == 5, f"vision patch_embed is not Conv3d: {patch}")

    return {
        "text_hidden_size": embed[1] if embed else None,
        "vocab_size": embed[0] if embed else None,
        "text_layers": len(layers),
        "text_heads": (q[0] // 128) if layers and q else None,
        "kv_heads": (k[0] // 128) if layers and k else None,
        "head_dim": 128,
        "mlp_intermediate": fc1[0] if fc1 else None,
        "vision_blocks": len(vision_blocks),
        "vision_hidden_size": patch[0] if patch else None,
        "vision_patch": list(patch[1:]) if patch else None,
        "deepstack_mergers": len(deepstack),
    }


def _validate_video_vae(index: CheckpointIndex, modules: dict[str, dict], issues: list[str], blocks_prefix: str, expected_blocks: int) -> dict[str, Any]:
    blocks = sorted({int(m.split(".")[2]) for m in modules if m.startswith(blocks_prefix)})
    _issue(issues, len(blocks) == expected_blocks, f"expected {expected_blocks} decoder blocks, found {len(blocks)}")
    quant = [name for name, info in index.tensors.items() if info.quant]
    _issue(issues, len(quant) == expected_blocks * 4, f"int8 decoder tensors {len(quant)} != {expected_blocks * 4}")
    for name in quant[:1]:
        spec = index.tensors[name].quant or {}
        _issue(issues, spec.get("format") == CONVROT_FORMAT and spec.get("convrot") is True, f"{name}: not int8 ConvRot")
    latents = _shape(modules, "latents_mean", "value")
    x_embedder = _shape(modules, "decoder.x_embedder")
    _issue(issues, latents is not None and x_embedder is not None and latents[0] == x_embedder[1], "latent channels disagree with decoder x_embedder")
    return {
        "latent_channels": latents[0] if latents else None,
        "decoder_blocks": len(blocks),
        "decoder_hidden": x_embedder[0] if x_embedder else None,
        "int8_tensors": len(quant),
    }


def _validate_audio_vae(index: CheckpointIndex, modules: dict[str, dict], issues: list[str]) -> dict[str, Any]:
    resblocks = sorted({int(m.split(".")[2]) for m in modules if m.startswith("decoder.resblocks.")})
    ups = sorted({int(m.split(".")[2]) for m in modules if m.startswith("decoder.ups.")})
    enc_blocks = sorted({int(m.split(".")[2]) for m in modules if m.startswith("encoder.block.")})
    _issue(issues, len(resblocks) == 21, f"expected 21 audio resblocks, found {len(resblocks)}")
    _issue(issues, len(ups) == 7, f"expected 7 upsample stages, found {len(ups)}")
    _issue(issues, len(enc_blocks) == 8, f"expected 8 encoder blocks, found {len(enc_blocks)}")
    quant = [name for name, info in index.tensors.items() if info.quant]
    _issue(issues, not quant, f"audio VAE unexpectedly has {len(quant)} quantized tensors")
    latents = _shape(modules, "latents_mean", "value")
    return {
        "latent_channels": latents[0] if latents else None,
        "resblocks": len(resblocks),
        "upsample_stages": len(ups),
        "encoder_blocks": len(enc_blocks),
    }


def _validate_upscaler(index: CheckpointIndex, modules: dict[str, dict], issues: list[str]) -> dict[str, Any]:
    in_blocks = sorted({int(m.split(".")[1]) for m in modules if m.startswith("in_blocks.")})
    out_blocks = sorted({int(m.split(".")[1]) for m in modules if m.startswith("out_blocks.")})
    _issue(issues, len(in_blocks) == 18, f"expected 18 in_blocks, found {len(in_blocks)}")
    _issue(issues, len(out_blocks) == 18, f"expected 18 out_blocks, found {len(out_blocks)}")
    quant = [name for name, info in index.tensors.items() if info.quant]
    _issue(issues, not quant, f"latent upscaler unexpectedly has {len(quant)} quantized tensors")
    conv_in = _shape(modules, "conv_in")
    return {
        "in_blocks": len(in_blocks),
        "out_blocks": len(out_blocks),
        "conv_in_shape": list(conv_in) if conv_in else None,
    }


def build_file_plan(kind: str, spec: CheckpointSpec, index: CheckpointIndex) -> dict[str, Any]:
    rules = RULES[kind]
    claims: dict[str, dict[str, Any]] = {}
    unknown: list[str] = []

    for name, info in index.tensors.items():
        for rule in rules:
            match = rule.pattern.match(name)
            if not match:
                continue
            module = rule.module.format(**match.groupdict()) if rule.module else _split_param(name)[0]
            param = _split_param(name)[1]
            claims[name] = {
                "module": module,
                "param": param,
                "op": rule.op if rule.op != "auto" else _infer_op(info, param),
                "info": info,
            }
            break
        else:
            unknown.append(name)

    modules: dict[str, dict[str, Any]] = {}
    for name, claim in claims.items():
        entry = modules.setdefault(claim["module"], {"op": claim["op"], "params": {}})
        if claim["op"] not in ("auto", OP_VALUE) and entry["op"] in ("auto", OP_VALUE):
            entry["op"] = claim["op"]
        tensor = {
            "shape": list(claim["info"].shape),
            "dtype": claim["info"].dtype,
            "source": name,
        }
        quant = _quant_body(claim["info"])
        if quant:
            tensor["quant"] = quant
        entry["params"][claim["param"]] = tensor

    issues: list[str] = []
    derived: dict[str, Any] = {}
    if kind == "dit":
        derived = _validate_dit(modules, issues)
    elif kind == "text_encoder":
        derived = _validate_text(modules, issues)
    elif kind == "video_vae":
        derived = _validate_video_vae(index, modules, issues, "decoder.transformer_blocks.", 36)
    elif kind == "sol_vae":
        derived = _validate_video_vae(index, modules, issues, "decoder.blocks.", 24)
    elif kind == "audio_vae":
        derived = _validate_audio_vae(index, modules, issues)
    elif kind == "latent_upscaler":
        derived = _validate_upscaler(index, modules, issues)

    components: dict[str, dict[str, Any]] = {}
    for module, entry in modules.items():
        pattern = _module_pattern(module)
        component = components.setdefault(pattern, {"op": entry["op"], "instances": 0, "tensors": 0})
        component["instances"] += 1
        component["tensors"] += len(entry["params"])

    quant_tensors = sum(1 for info in index.tensors.values() if info.quant)
    plan = {
        "key": spec.key,
        "kind": kind,
        "filename": spec.filename,
        "folder": spec.folder,
        "required": spec.required,
        "exists": True,
        "bytes": index.bytes,
        "metadata": index.metadata,
        "tensors": len(index.tensors),
        "int8_tensors": quant_tensors,
        "modules": modules,
        "components": [{"pattern": pattern, **body} for pattern, body in sorted(components.items())],
        "coverage": {
            "claimed": len(claims),
            "unknown": unknown,
        },
        "derived": derived,
        "target": TARGETS[kind],
        "issues": issues,
        "ok": not unknown and not issues,
    }
    return plan


ProgressFn = Callable[[int, int, str], None]


def build_all_plans(
    models_dir: Path,
    cache_dir: Path | None = None,
    on_progress: ProgressFn | None = None,
) -> dict[str, Any]:
    plans: dict[str, Any] = {}
    total = len(CHECKPOINT_SPECS)
    for position, spec in enumerate(CHECKPOINT_SPECS, start=1):
        path = models_dir / spec.folder / spec.filename
        if on_progress:
            on_progress(position - 1, total, spec.key)
        if not path.exists():
            plans[spec.key] = {
                "key": spec.key,
                "kind": spec.kind,
                "filename": spec.filename,
                "folder": spec.folder,
                "required": spec.required,
                "exists": False,
                "ok": not spec.required,
                "issues": ["file is missing"] if spec.required else ["optional file is missing"],
                "coverage": {"claimed": 0, "unknown": []},
            }
            continue
        index = read_index(path, cache_dir)
        plans[spec.key] = build_file_plan(spec.kind, spec, index)
    if on_progress:
        on_progress(total, total, "done")

    dit_keys = [spec.key for spec in CHECKPOINT_SPECS if spec.kind == "dit"]
    dit_ok = any(plans[key].get("ok") for key in dit_keys)
    required_ok = dit_ok and all(
        plan.get("ok") for key, plan in plans.items() if plan.get("required") and key not in dit_keys
    )
    return {
        "models_dir": str(models_dir),
        "plans": plans,
        "ok": bool(required_ok),
    }
