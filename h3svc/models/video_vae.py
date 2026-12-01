"""Standalone MiniMax H3 video VAE: decoder-only ViT3D with temporal chunks and spatial tiles.

Ported from the ComfyUI reference implementation without any ``comfy.*``
imports. INT8 ConvRot weights stay int8 and go through ``ck.int8_linear`` with
fused RMSNorm / SwiGLU input activations and residual addcmul; dense layers run
in the VAE compute dtype (fp16), as in the reference.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy_kitchen as ck

from .dit import Linear

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

LATENTS_MEAN = [
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
]

LATENTS_STD = [
    1.2223774194717407, 1.2767263650894165, 1.68317747116088865, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.96531379222869875, 1.05698859691619875,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049925, 0.7197399735450745, 0.69362932443618775,
    2.961095094680786, 2.7694199085235595, 3.0496184825897215, 2.1088054180145265,
    3.276226282119751, 3.1627357006073, 2.28168129920959475, 2.6127843856811525,
]

ROPE_THETA = 100.0
ROPE_DIM_RATIO = 0.75
NUM_REGISTER_TOKENS = 4


def _activate(x: torch.Tensor, kind: str, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    if kind == "rms_norm":
        return F.rms_norm(x, (x.shape[-1],), weight, eps)
    gate, up = x.chunk(2, dim=-1)
    return F.silu(gate) * up


def linear_act(
    lin: Linear,
    x: torch.Tensor,
    input_act: str | None = None,
    act_weight: torch.Tensor | None = None,
    act_eps: float = 0.0,
    residual: torch.Tensor | None = None,
    residual_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """``linear(act(x))`` with the residual addcmul fused, matching ``comfy.ops.linear_input_act``."""
    bias = None if lin.bias is None else lin.bias.to(x.dtype)
    if lin.is_int8:
        return ck.int8_linear(
            x,
            lin.weight,
            lin.weight_scale,
            bias,
            x.dtype,
            convrot=bool(lin.quant.get("convrot")),
            convrot_groupsize=int(lin.quant.get("convrot_groupsize") or 256),
            input_act=input_act,
            input_act_weight=None if act_weight is None else act_weight.to(x.dtype),
            input_act_eps=act_eps,
            residual=residual,
            residual_scale=residual_scale,
        )
    if input_act is not None:
        x = _activate(x, input_act, act_weight, act_eps)
    out = F.linear(x, lin.weight.to(x.dtype), bias)
    return out if residual is None else torch.addcmul(residual, out, residual_scale)


def unpatchify(output, b, t, h, w, out_channels, patch_size_t, patch_size):
    output = output.view(b, t, h, w, out_channels, patch_size_t, patch_size, patch_size)
    return output.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(b, out_channels, t * patch_size_t, h * patch_size, w * patch_size)


def create_token_ids(patch_dims, device, dtype):
    coords_list = []
    for dim_size in patch_dims:
        coords = torch.arange(0.5, dim_size, dtype=dtype, device=device)
        coords = coords / dim_size
        coords = 2.0 * coords - 1.0
        coords_list.append(coords)
    coords = torch.stack(torch.meshgrid(*coords_list, indexing="ij"), dim=-1)
    return coords.flatten(0, len(patch_dims) - 1).unsqueeze(0)


class RotaryEmbeddingND(nn.Module):
    def __init__(self, dim, rotary_base=ROPE_THETA, n_dim=3):
        super().__init__()
        self.n_dim = n_dim
        self.angle_scale = 2.0 * math.pi
        inv_freq = 1 / rotary_base ** torch.arange(0, 1, 2 * n_dim / dim, dtype=torch.float32)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, img_ids):
        angles = (
            self.angle_scale
            * img_ids[:, :, :, None].float()
            * self.inv_freq.to(img_ids.device)[None, None, None, :]
        )
        angles = angles.flatten(2, 3)
        c, s = torch.cos(angles), torch.sin(angles)
        table = torch.stack([c, -s, s, c], dim=-1).reshape(*angles.shape[:2], 1, angles.shape[-1], 2, 2)
        return table.to(img_ids.dtype)


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4, bias=True, init=True):
        super().__init__()
        inner_dim = dim * mult
        self.w1 = Linear(dim, inner_dim * 2, bias=bias, init=init)
        self.w2 = Linear(inner_dim, dim, bias=bias, init=init)


class Attention(nn.Module):
    def __init__(self, heads, dim_head, bias=True, eps=1e-5, init=True):
        super().__init__()
        self.dim_head = dim_head
        self.heads = heads
        self.eps = eps
        inner_dim = dim_head * heads
        self.register_buffer("qk_norm_scale", torch.ones(dim_head), persistent=False)
        self.to_qkv = Linear(inner_dim, inner_dim * 3, bias=bias, init=init)
        self.to_out = Linear(inner_dim, inner_dim, bias=bias, init=init)

    def attend(self, x, rotary_pos_emb, norm_weight):
        batch_size, seq_len, _ = x.shape
        qkv = linear_act(self.to_qkv, x, "rms_norm", norm_weight, self.eps)
        qkv = qkv.view(batch_size, seq_len, -1, 3 * self.dim_head)
        query, key, value = torch.chunk(qkv, 3, dim=-1)
        query, key = self.rms_rope(query, key, rotary_pos_emb)
        return self.attention(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2))

    def rms_rope(self, query, key, rotary_pos_emb):
        # fused per-head RMSNorm + partial split-half rope (comfy ``Attention.rms_rope``)
        return ck.rms_rope_split_half_(
            query,
            key,
            rotary_pos_emb,
            self.qk_norm_scale.to(query.device),
            epsilon=self.eps,
            rot_dim=rotary_pos_emb.shape[-3] * 2,
        )

    def attention(self, query, key, value):
        # [B, heads, L, dh] (any key length) -> [B, L, heads*dh]
        batch_size, _, seq_len, _ = query.shape
        if self.to_qkv.is_int8 and ck.int8_attention_is_available(query.device):
            out = ck.int8_attention(query, key, value)
        else:
            out = F.scaled_dot_product_attention(query, key, value)
        return torch.nan_to_num(out.transpose(1, 2).reshape(batch_size, seq_len, -1))


class TransformerBlock(nn.Module):
    def __init__(self, heads, dim_head, bias=True, eps=1e-5, init=True):
        super().__init__()
        dim = heads * dim_head
        self.eps = eps
        self.norm1 = nn.Parameter(torch.ones(dim))
        self.attn = Attention(heads=heads, dim_head=dim_head, bias=bias, eps=eps, init=init)
        self.scale1 = nn.Parameter(torch.ones(dim))
        self.norm2 = nn.Parameter(torch.ones(dim))
        self.ff = FeedForward(dim=dim, bias=bias, init=init)
        self.scale2 = nn.Parameter(torch.ones(dim))

    def forward(self, x, rotary_pos_emb):
        return self.post_attention(self.attn.attend(x, rotary_pos_emb, self.norm1), x)

    def post_attention(self, out, x):
        x = linear_act(self.attn.to_out, out, None, residual=x, residual_scale=self.scale1.to(x.dtype))
        h = linear_act(self.ff.w1, x, "rms_norm", self.norm2, self.eps)
        return linear_act(self.ff.w2, h, "swiglu", residual=x, residual_scale=self.scale2.to(x.dtype))


class ViT3DDecoder(nn.Module):
    def __init__(self, patch_size=16, patch_size_t=4, in_channels=24, out_channels=3, num_layers=36,
                 heads=32, dim_head=64, bias=True, eps=1e-5, num_register_tokens=NUM_REGISTER_TOKENS,
                 init=True):
        super().__init__()
        dim = heads * dim_head
        self.patch_size = patch_size
        self.patch_size_t = patch_size_t
        self.out_channels = out_channels
        self.num_register_tokens = num_register_tokens
        self.eps = eps

        self.pos_embed = RotaryEmbeddingND(int(dim_head * ROPE_DIM_RATIO), ROPE_THETA, n_dim=3)
        self.x_embedder = Linear(in_channels, dim, bias=bias, init=init)
        self.register_tokens = nn.Parameter(torch.empty(1, num_register_tokens, dim))
        self.transformer_blocks = nn.ModuleList(
            [TransformerBlock(heads=heads, dim_head=dim_head, bias=bias, eps=eps, init=init) for _ in range(num_layers)]
        )
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=True, eps=eps)
        self.proj_out = Linear(dim, out_channels * patch_size_t * patch_size * patch_size, bias=bias, init=init)

    def forward(self, x):
        b, c, latent_t, latent_h, latent_w = x.shape
        h = self.x_embedder(x.flatten(2).transpose(1, 2))

        num_patches = h.shape[1]
        num_suffix = 1 + self.num_register_tokens
        h = torch.cat(
            [h, self.register_tokens.to(h.dtype).expand(b, -1, -1), torch.zeros_like(h[:, 0:1, :])],
            dim=1,
        )

        img_ids = create_token_ids((latent_t, latent_h, latent_w), x.device, x.dtype).expand(b, -1, -1)
        suffix_ids = torch.zeros((b, num_suffix, 3), device=x.device, dtype=img_ids.dtype)
        img_ids = torch.cat([img_ids, suffix_ids], dim=1)
        rotary_pos_emb = self.pos_embed(img_ids)

        for block in self.transformer_blocks:
            h = block(h, rotary_pos_emb)

        output = self.proj_out(F.layer_norm(h, (h.shape[-1],), self.norm_out.weight, self.norm_out.bias, self.eps))
        return unpatchify(
            output[:, :num_patches, :], b, latent_t, latent_h, latent_w,
            self.out_channels, self.patch_size_t, self.patch_size,
        )


class NonCausalViT3DDecoder(nn.Module):
    """Sol-H3-VAE decoder, ported verbatim from ``comfy/ldm/minimax/vae.py``.

    The ViT decoder pruned to 24 layers and distilled to decode a whole clip at
    once, so there is no spatial tiling and no temporal overlap recompute.
    Attention is local: 16x16-token spatial windows over 5-latent temporal
    windows (odd layers shift both by half a window), plus 5 global tokens per
    native 5-latent block. Rope ids are window-local.

    Tokens live in block-major rows (a block's tokens, then its global rows),
    so every linear layer runs on plain row chunks and only the residual stream
    and one layer's q/k/v ever span the clip.
    """

    max_windows = 64  # spatial windows per attention call
    ring = 2  # blocks of q/k/v/attention output live at once: a window spans at most two blocks

    def __init__(self, patch_size=16, patch_size_t=4, in_channels=24, out_channels=3, num_layers=24,
                 heads=32, dim_head=64, bias=True, eps=1e-5, num_register_tokens=NUM_REGISTER_TOKENS,
                 window=16, block=5, time_shift=2, frames_to_trim=3, init=True):
        super().__init__()
        dim = heads * dim_head
        self.patch_size, self.patch_size_t, self.out_channels = patch_size, patch_size_t, out_channels
        self.heads, self.dim_head, self.dim = heads, dim_head, dim
        self.window, self.block, self.time_shift, self.frames_to_trim = window, block, time_shift, frames_to_trim
        self.num_global = num_register_tokens + 1
        self.eps = eps
        self.x_embedder = Linear(in_channels, dim, bias=bias, init=init)
        self.register_tokens = nn.Parameter(torch.empty(1, num_register_tokens, dim))
        self.blocks = nn.ModuleList(
            [TransformerBlock(heads=heads, dim_head=dim_head, bias=bias, eps=eps, init=init) for _ in range(num_layers)]
        )
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=True, eps=eps)
        self.proj_out = Linear(dim, out_channels * patch_size_t * patch_size * patch_size, bias=bias, init=init)
        self.pos_embed = RotaryEmbeddingND(int(dim_head * ROPE_DIM_RATIO), ROPE_THETA, n_dim=3)

    def _build_geometry(self, T, H, W):
        """CPU index tables for one latent shape: clip rows are block-major (a block's tokens in (t, y, x) order,
        then its global rows); q/k/v and attention outputs live in ring slots, slot b % ring holding block b."""
        ws, tb, S, R, HW = self.window, self.block, self.num_global, self.ring, H * W
        nb = -(-T // tb)
        starts = [min(b * tb, T) * HW + b * S for b in range(nb + 1)]
        slot_rows = tb * HW + S
        t = torch.arange(T)
        tblk = t // tb
        row = (torch.tensor(starts)[tblk] + (t - tblk * tb) * HW)[:, None, None] + torch.arange(HW).view(H, W)
        slot = row + ((tblk % R) * slot_rows - torch.tensor(starts)[tblk])[:, None, None]
        glob = torch.tensor(starts[1:])[:, None] - S + torch.arange(S)
        gslot = glob + ((torch.arange(nb) % R) * slot_rows - torch.tensor(starts[:nb]))[:, None]
        geo = {"rows": list(zip(starts, starts[1:])), "slot_rows": slot_rows, "tok": row.reshape(-1),
               "glob": glob.reshape(-1), "gslot": gslot, "shifts": []}

        def spans(n, shift, size):  # [lo, hi) of the windows along one axis, shifted by `shift`, clipped to [0, n)
            edges = ((max(i * size - shift, 0), min((i + 1) * size - shift, n)) for i in range(-(-(n + shift) // size)))
            return [(lo, hi) for lo, hi in edges if hi > lo]

        for s, st in ((0, 0), (ws // 2, self.time_shift)):
            # window-local rope ids in [-1, 1]; global rows keep 0, i.e. no rotation
            axes = [((torch.arange(n) + o) % m + 0.5) / m * 2 - 1 for n, o, m in ((T, st, tb), (H, s, ws), (W, s, ws))]
            ids = torch.zeros(starts[-1], 3)
            ids[row.reshape(-1)] = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
            # a temporal window runs once its last block is in; a block's out-proj runs once its last window has
            windows_at, done_at = [[] for _ in range(nb)], [0] * nb
            for t_lo, t_hi in spans(T, st, tb):
                blocks = sorted({t_lo // tb, (t_hi - 1) // tb})
                gk = gslot[blocks].reshape(-1)
                groups = {}  # spatial windows batched by shape; keys = own tokens + the blocks' global rows
                for y_lo, y_hi in spans(H, s, ws):
                    for x_lo, x_hi in spans(W, s, ws):
                        qi = slot[t_lo:t_hi, y_lo:y_hi, x_lo:x_hi].reshape(-1)
                        groups.setdefault(len(qi), []).append((qi, torch.cat([qi, gk])))
                for wins in groups.values():
                    for c in range(0, len(wins), self.max_windows):
                        windows_at[blocks[-1]].append(tuple(torch.stack(t) for t in zip(*wins[c:c + self.max_windows])))
                for b in blocks:
                    done_at[b] = max(done_at[b], blocks[-1])
            blocks_at = [[c for c in range(nb) if done_at[c] == b] for b in range(nb)]
            geo["shifts"].append({"ids": ids, "windows_at": windows_at, "blocks_at": blocks_at})
        return geo

    def iter_decode(self, z):
        """z: [1, C, T, H, W] -> yields (first frame index, pixels [1, 3, F, 16H, 16W]) per native block.

        Only the residual stream spans the clip; each layer streams over blocks with a ring of q/k/v slots."""
        _, C, T, H, W = z.shape
        heads, dh, D, S, R = self.heads, self.dim_head, self.dim, self.num_global, self.ring
        dev = z.device
        geo = self._build_geometry(T, H, W)
        rows, slot_rows = geo["rows"], geo["slot_rows"]
        gslot = geo["gslot"].to(dev)
        shifts = [(sh["ids"].to(dev), [[(qi.to(dev), ki.to(dev)) for qi, ki in wins] for wins in sh["windows_at"]],
                   sh["blocks_at"]) for sh in geo["shifts"]]
        x = torch.empty(rows[-1][1], D, dtype=z.dtype, device=dev)
        x[geo["tok"].to(dev)] = self.x_embedder(z[0].permute(1, 2, 3, 0).reshape(-1, C))
        x[geo["glob"].to(dev)] = torch.cat([self.register_tokens[0].to(x), x.new_zeros(1, D)], 0).repeat(len(rows), 1)
        q, k, v = (torch.empty(R * slot_rows, heads, dh, dtype=z.dtype, device=dev) for _ in range(3))
        attn_out = torch.empty(R * slot_rows, D, dtype=z.dtype, device=dev)
        for li, blk in enumerate(self.blocks):
            attn, (ids, windows_at, blocks_at) = blk.attn, shifts[li % 2]
            for b, (r0, r1) in enumerate(rows):
                s0 = (b % R) * slot_rows
                s1 = s0 + r1 - r0
                qkv = linear_act(attn.to_qkv, x[r0:r1], "rms_norm", blk.norm1, self.eps)
                qq, kk, vv = qkv.view(1, r1 - r0, heads, 3 * dh).chunk(3, -1)
                qq, kk = attn.rms_rope(qq, kk, self.pos_embed(ids[None, r0:r1].to(z.dtype)))
                q[s0:s1], k[s0:s1], v[s0:s1] = qq[0], kk[0], vv[0]
                for qi, ki in windows_at[b]:
                    attn_out[qi] = attn.attention(*(t.transpose(1, 2) for t in (q[qi], k[ki], v[ki])))
                # the global rows attend to their whole block: too few queries to be worth re-quantizing the block
                gs = gslot[b]
                attn_out[gs] = _plain_attention(*(t[None].transpose(1, 2) for t in (q[gs], k[s0:s1], v[s0:s1])), heads)[0]
                for c in blocks_at[b]:
                    c0, c1 = rows[c]
                    cs = (c % R) * slot_rows
                    x[c0:c1] = blk.post_attention(attn_out[cs:cs + c1 - c0], x[c0:c1])
        del q, k, v, attn_out, shifts
        f0 = 0
        for r0, r1 in rows:
            y = unpatchify(self.proj_out(self.norm_out(x[r0:r1 - S]))[None], 1, (r1 - r0 - S) // (H * W), H, W,
                           self.out_channels, self.patch_size_t, self.patch_size)
            y = y[:, :, self.frames_to_trim:]  # the first latent of a block keeps one of its four frames
            yield f0, y
            f0 += y.shape[2]


def _plain_attention(query, key, value, heads):
    """``optimized_attention(..., skip_reshape=True)``: plain SDPA on [B, heads, L, dh] -> [B, L, heads*dh]."""
    out = F.scaled_dot_product_attention(query, key, value)
    return out.transpose(1, 2).reshape(query.shape[0], query.shape[2], -1)


# 3D causal CNN encoder (reference ``comfy/ldm/minimax/vae.py``, kitchen convs)
#
# The reference does not run the encoder through plain NCDHW convs: on CUDA
# fp16 it fuses GroupNorm+SiLU+reflect/zero padding into one comfy_kitchen
# kernel that emits NDHWC, then convolves with a channels_last_3d weight.
# That changes the rounding of every activation, and a four-step turbo run
# amplifies the difference, so the same kernels are used here.


def _kitchen_ndhwc(x: torch.Tensor) -> bool:
    return (hasattr(ck, "group_norm_silu_pad3d") and torch.version.hip is None
            and x.is_cuda and x.dtype in (torch.float16, torch.bfloat16))


def _fused_norm_pad(x, norm, spatial_pad, front):
    # per-frame GroupNorm + SiLU + padding in one kitchen pass, NDHWC out
    if not _kitchen_ndhwc(x) or x.shape[1] % 8:
        return None
    if norm is None:
        return ck.group_norm_silu_pad3d(
            x, None, None, 1, 0.0, (*spatial_pad, front), silu=False)
    weight = norm.weight.to(device=x.device, dtype=x.dtype)
    bias = norm.bias.to(device=x.device, dtype=x.dtype) if norm.bias is not None else None
    return ck.group_norm_silu_pad3d(
        x, weight, bias, norm.num_groups, norm.eps, (*spatial_pad, front), silu=True)


def _fp16_accum_conv(conv, x, weight, bias, residual):
    # kitchen fp16-accumulate conv, same opt-in as the fp16 GEMMs
    if not hasattr(ck, "fp16_conv3d") or not (
            getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)
            and x.dtype == torch.float16 and x.is_cuda):
        return None
    return ck.fp16_conv3d(x, weight, bias, residual, conv.stride)


class CausalConv3d(nn.Module):
    """Reflect spatial padding, causal (front-only zeros) temporal padding.

    A single-frame input drops the causal zero frames and keeps only the last
    temporal tap of the kernel (``autopad="causal_zero"`` upstream).
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        ks = (kernel_size,) * 3 if isinstance(kernel_size, int) else tuple(kernel_size)
        self.stride = (stride,) * 3 if isinstance(stride, int) else tuple(stride)
        self.causal_padding = (padding,) * 3 if isinstance(padding, int) else tuple(padding)
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, *ks))
        self.bias = nn.Parameter(torch.empty(out_channels))

    def forward(self, x, pre_norm=None, spatial_pad=None, residual=None):
        pad_t, pad_h, pad_w = self.causal_padding
        if spatial_pad is None:
            spatial_pad = (pad_w, pad_w, pad_h, pad_h)
        front = 0 if x.shape[2] == 1 else pad_t * 2

        ndhwc = _kitchen_ndhwc(x)
        if ndhwc and self.weight.is_cuda \
                and not self.weight.is_contiguous(memory_format=torch.channels_last_3d):
            self.weight.data = self.weight.data.contiguous(memory_format=torch.channels_last_3d)

        if pre_norm is not None or front or any(spatial_pad):
            fused = _fused_norm_pad(x, pre_norm, spatial_pad, front)
            if fused is not None:
                x = fused
            else:
                if pre_norm is not None:
                    x = F.silu(pre_norm(x), inplace=True)
                if any(spatial_pad):
                    x = F.pad(x, (*spatial_pad, 0, 0), mode="reflect")
                if front:
                    x = F.pad(x, (0, 0, 0, 0, front, 0), mode="constant")

        if x.shape[2] == 1 and pad_t:
            # single frame: the causal front padding is all zeros — truncate the
            # temporal taps instead of convolving zero frames
            weight = self.weight[:, :, -1:, :, :]
            out = F.conv3d(x, weight, self.bias, self.stride)
        elif ndhwc:
            weight = self.weight.contiguous(memory_format=torch.channels_last_3d)
            out = _fp16_accum_conv(self, x, weight, self.bias, residual)
            if out is None:
                out = F.conv3d(x, weight, self.bias, self.stride)
        else:
            out = F.conv3d(x, self.weight, self.bias, self.stride)
        if residual is not None:
            out = out + residual
        return out


class TemporalIsolatedGroupNorm(nn.GroupNorm):
    """GroupNorm with statistics computed per frame (time merged into batch)."""

    def forward(self, x):
        if x.dim() == 5:
            b, c, t, h, w = x.shape
            x = x.permute(0, 2, 1, 3, 4).contiguous().view(b * t, c, 1, h, w)
            x = super().forward(x)
            return x.view(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()
        return super().forward(x)


def group_norm_3d(num_channels):
    return TemporalIsolatedGroupNorm(num_groups=32, num_channels=num_channels, eps=1e-6, affine=True)


class Downsample3D(nn.Module):
    def __init__(self, in_channels, out_channels, time_stride=1, space_stride=2):
        super().__init__()
        self.space_stride = space_stride
        self.conv = CausalConv3d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=(1, 0, 0),
            stride=(time_stride, space_stride, space_stride),
        )

    def forward(self, x):
        if self.space_stride == 2:
            return self.conv(x, spatial_pad=(0, 1, 0, 1))
        return self.conv(x)


class ResnetBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels=None):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels

        self.norm1 = group_norm_3d(in_channels)
        self.norm2 = group_norm_3d(out_channels)
        self.conv1 = CausalConv3d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = CausalConv3d(out_channels, out_channels, kernel_size=3, padding=1)
        if in_channels != out_channels:
            self.nin_shortcut = CausalConv3d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        h = self.conv1(x, pre_norm=self.norm1)
        if self.in_channels != self.out_channels:
            x = self.nin_shortcut(x)
        return self.conv2(h, pre_norm=self.norm2, residual=x)


class EncoderFCN3D(nn.Module):
    def __init__(self, ch, ch_mult, space_down, time_down, num_res_blocks, in_channels,
                 z_channels, double_z=True):
        super().__init__()
        self.num_levels = len(ch_mult)
        if isinstance(num_res_blocks, int):
            num_res_blocks = [num_res_blocks] * self.num_levels
        self.num_res_blocks = num_res_blocks

        block_mid = [ch * ch_mult[i] for i in range(self.num_levels)]
        block_in = [block_mid[0]] + block_mid[:-1]
        block_out = block_mid

        self.conv_in = CausalConv3d(in_channels, block_in[0], kernel_size=3, padding=1)

        self.down = nn.ModuleList()
        for i_level in range(self.num_levels):
            down = nn.Module()
            down.block = nn.ModuleList()
            for i in range(self.num_res_blocks[i_level]):
                down.block.append(
                    ResnetBlock3D(
                        in_channels=block_in[i_level] if i == 0 else block_mid[i_level],
                        out_channels=block_mid[i_level],
                    )
                )
            if space_down[i_level] * time_down[i_level] > 1:
                down.downsample = Downsample3D(
                    block_mid[i_level],
                    block_out[i_level],
                    time_stride=time_down[i_level],
                    space_stride=space_down[i_level],
                )
            self.down.append(down)

        self.norm_out = group_norm_3d(block_out[-1])
        self.conv_out = CausalConv3d(
            block_out[-1],
            2 * z_channels if double_z else z_channels,
            kernel_size=3,
            padding=1,
        )

    def forward(self, x):
        h = self.conv_in(x)
        for i_level in range(self.num_levels):
            for i_block in range(self.num_res_blocks[i_level]):
                h = self.down[i_level].block[i_block](h)
            if hasattr(self.down[i_level], "downsample"):
                h = self.down[i_level].downsample(h)
        return self.conv_out(h, pre_norm=self.norm_out)


class VideoVAE(nn.Module):
    """Pixels <-> latents: decoder [B,24,T,H,W] -> [B,3,frames,H*16,W*16] in [0, 1],
    encoder the other way (only keyframes / reference images use it)."""

    def __init__(
        self,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float16,
        num_layers: int = 36,
        heads: int = 32,
        dim_head: int = 64,
        clip_length: int = 17,
        token_drop: int = 3,
        tile_size: int = 256,
        tile_overlap_min: int = 64,
        init_weights: bool = True,
        noncausal: bool = False,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.dtype = dtype
        self.vae_ratio = 16
        self.vae_ratio_t = 4
        # Sol-H3-VAE: a distilled decoder that takes the whole clip at once, no tiling or temporal chunking
        self.noncausal = noncausal

        self.clip_length = clip_length
        self.token_drop = token_drop
        self.frame_pre_padding = (-clip_length) % self.vae_ratio_t
        self.tokens_chunk_size = math.ceil(clip_length / self.vae_ratio_t)
        self.token_overlap = (-token_drop) % self.tokens_chunk_size
        self.frame_overlap = max(self.token_overlap * self.vae_ratio_t - self.frame_pre_padding, 0)

        self.tile_size = tile_size
        self.tile_overlap_min = tile_overlap_min

        self.post_quant_conv = nn.Conv3d(24, 24, 1)
        decoder_cls = NonCausalViT3DDecoder if noncausal else ViT3DDecoder
        self.decoder = decoder_cls(
            patch_size=self.vae_ratio, patch_size_t=self.vae_ratio_t, in_channels=24, out_channels=3,
            num_layers=num_layers, heads=heads, dim_head=dim_head, init=init_weights,
        )
        self.encoder = EncoderFCN3D(
            ch=128,
            ch_mult=[1, 2, 2, 4, 4, 8],
            space_down=[2, 2, 2, 2, 1, 1],
            time_down=[1, 2, 2, 1, 1, 1],
            num_res_blocks=2,
            in_channels=3,
            z_channels=24,
            double_z=True,
        )
        self.quant_conv = nn.Conv3d(48, 48, 1)
        self.register_buffer("latents_mean", torch.tensor(LATENTS_MEAN))
        self.register_buffer("latents_std", torch.tensor(LATENTS_STD))
        self.register_buffer("pixel_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1, 1), persistent=False)
        self.register_buffer("pixel_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1, 1), persistent=False)
        # one host copy per parameter, kept across GPU stints: ``to_host`` swaps
        # the pointer back instead of copying the weights down again
        self._host_params: dict[nn.Parameter, torch.Tensor] = {}
        self._host_buffers: dict[torch.Tensor, torch.Tensor] = {}

    def capture_host(self) -> "VideoVAE":
        """Record the current (host) tensors as the copy ``to_host`` restores.

        Replicas that adopt a donor end up with shared host tensors here, so the
        recorded pointers are the donor's storage -- moving to the GPU copies
        out of it, moving back re-points at it and never writes.
        """
        self._host_params = {param: param.data for param in self.parameters()}
        self._host_buffers = {buf: buf.data for buf in self.buffers()}
        return self

    def to_compute(self) -> "VideoVAE":
        # int8 data stays int8 and its scale stays fp32; only dense params/buffers take the compute dtype.
        # ComfyUI casts the whole VAE -- rope frequencies and pixel constants included -- to
        # ``vae_dtype``, so those buffers must be fp16-rounded here too or the rope table (and every
        # decoded pixel) drifts. The encoder stays parked: decode never needs it, and its 360 MB of
        # fp16 would otherwise sit on the card while the DiT wants the whole VRAM.
        fp32_buffers = ("latents_mean", "latents_std")
        for name, param in self.named_parameters():
            if name.startswith(("encoder.", "quant_conv.")):
                continue
            if param.dtype == torch.int8:
                param.data = param.data.to(self.device)
            elif name.endswith("weight_scale"):
                param.data = param.data.to(device=self.device, dtype=torch.float32)
            else:
                param.data = param.data.to(device=self.device, dtype=self.dtype)
        for name, buf in self.named_buffers():
            if name in fp32_buffers:
                buf.data = buf.data.to(device=self.device, dtype=torch.float32)
            else:
                buf.data = buf.data.to(device=self.device, dtype=self.dtype)
        return self

    def to_host(self) -> "VideoVAE":
        """Park the decoder in host RAM; the DiT needs the VRAM while it samples."""
        for param in self.parameters():
            host = self._host_params.get(param)
            param.data = host if host is not None else param.data.to("cpu")
        for buf in self.buffers():
            host = self._host_buffers.get(buf)
            buf.data = host if host is not None else buf.data.to("cpu")
        return self

    # encoder residency: only keyframes / reference images need these weights

    def encoder_to_compute(self) -> "VideoVAE":
        """Bring just the encoder + quant_conv onto the card, nothing else."""
        for name, param in self.named_parameters():
            if name.startswith(("encoder.", "quant_conv.")):
                param.data = param.data.to(device=self.device, dtype=self.dtype)
        return self

    def encoder_to_host(self) -> "VideoVAE":
        for name, param in self.named_parameters():
            if name.startswith(("encoder.", "quant_conv.")):
                host = self._host_params.get(param)
                param.data = host if host is not None else param.data.to("cpu")
        return self

    @property
    def encoder_resident(self) -> bool:
        first = next(self.encoder.parameters())
        return first.device.type != "cpu"

    # tiling

    def split_tiles(self, input_len: int):
        tile_size = self.tile_size
        if tile_size >= input_len:
            return [0], [input_len], []

        n = math.ceil(input_len / tile_size)
        while True:
            overlaps = [self.tile_overlap_min] * (n - 1)
            remaining = tile_size * n - sum(overlaps) - input_len
            if remaining < 0:
                n += 1
            else:
                break

        remaining_units = remaining // self.vae_ratio
        for i in range(remaining_units):
            overlaps[i % (n - 1)] += self.vae_ratio

        tile_start_idx = [0]
        for i in range(n - 1):
            tile_start_idx.append(tile_start_idx[-1] + tile_size - overlaps[i])
        return tile_start_idx, [tile_size] * n, overlaps

    def blend(self, a, b, blend_extent, dim):
        blend_extent = min(a.shape[dim], b.shape[dim], blend_extent)
        positions = torch.arange(blend_extent, device=b.device, dtype=b.dtype)
        weight_a = 1 - positions / blend_extent
        weight_b = positions / blend_extent
        shape = [1] * a.ndim
        shape[dim] = blend_extent
        weight_a = weight_a.view(shape)
        weight_b = weight_b.view(shape)

        slice_a = [slice(None)] * a.ndim
        slice_a[dim] = slice(-blend_extent, None)
        slice_b = [slice(None)] * b.ndim
        slice_b[dim] = slice(0, blend_extent)
        blended = a[tuple(slice_a)] * weight_a + b[tuple(slice_b)] * weight_b
        if blend_extent < b.shape[dim]:
            slice_b_rest = [slice(None)] * b.ndim
            slice_b_rest[dim] = slice(blend_extent, None)
            return torch.cat([blended, b[tuple(slice_b_rest)]], dim=dim)
        return blended

    def _decode_pixels(self, z):
        return self.decoder(self.post_quant_conv(z))

    def tiled_decode(self, z, frames=slice(None)):
        """Decode a temporal clip row by row, one decoder call per tile row.

        The stock loop called the 36-block decoder once per tile; the per-call
        dispatch cost, not the FLOPs, dominated (2.2x on a 158-frame clip).
        Batch is the only change: the strip/left-tail blending below is the
        reference (``comfy/ldm/minimax/vae.py``) order, so the pixels match it.
        """
        height, width = z.shape[-2] * self.vae_ratio, z.shape[-1] * self.vae_ratio
        y_idx, y_len, y_overlap = self.split_tiles(height)
        x_idx, x_len, x_overlap = self.split_tiles(width)
        batch = z.shape[0]

        canvas = None
        strip = None
        out_y = 0
        tile_height = 0
        for i, (i_pos, i_len) in enumerate(zip(y_idx, y_len)):
            zi, zl = i_pos // self.vae_ratio, i_len // self.vae_ratio
            row = z[..., zi:zi + zl, :]
            latent_tiles = [row[..., j_pos // self.vae_ratio:(j_pos + j_len) // self.vae_ratio]
                            for j_pos, j_len in zip(x_idx, x_len)]
            tiles = iter(self._decode_pixels(torch.cat(latent_tiles, dim=0)).split(batch, dim=0))
            new_strip = None
            left_tail = None
            out_x = 0
            for j in range(len(x_idx)):
                tile = next(tiles)[:, :, frames]
                if i > 0:
                    tile = self.blend(strip[..., :, x_idx[j]:x_idx[j] + x_len[j]], tile, y_overlap[i - 1], dim=-2)
                if j > 0:
                    tile = self.blend(left_tail, tile, x_overlap[j - 1], dim=-1)
                left_tail = tile[..., :, -x_overlap[j]:].clone() if j < len(x_idx) - 1 else None
                if j < len(x_idx) - 1:
                    tile = tile[..., :, :-x_overlap[j]]
                if canvas is None:
                    canvas = torch.empty(*tile.shape[:-2], height, width, dtype=tile.dtype, device=tile.device)
                if i < len(y_idx) - 1:
                    if new_strip is None:
                        new_strip = torch.empty(*tile.shape[:-2], y_overlap[i], width, dtype=tile.dtype, device=tile.device)
                    new_strip[..., :, out_x:out_x + tile.shape[-1]] = tile[..., -y_overlap[i]:, :]
                    tile = tile[..., :-y_overlap[i], :]
                canvas[..., out_y:out_y + tile.shape[-2], out_x:out_x + tile.shape[-1]].copy_(tile)
                tile_height = tile.shape[-2]
                out_x += tile.shape[-1]
                del tile
            strip = new_strip
            out_y += tile_height
        return canvas

    # temporal chunking

    def _decode_temporal_pad_frames(self, z_len, pad_tokens):
        if pad_tokens <= 0:
            return 0
        intra_tail = self.clip_length % self.vae_ratio_t
        if intra_tail == 0:
            return pad_tokens * self.vae_ratio_t
        z_len_before_pad = z_len - pad_tokens
        return sum(
            (intra_tail if (z_len_before_pad + k) % self.tokens_chunk_size == 0 else self.vae_ratio_t)
            for k in range(pad_tokens)
        )

    def _decode_temporal_frame_plan(self, z_len, num_chunks, pad_tokens):
        chunk_dec = self.tokens_chunk_size * self.vae_ratio_t
        split_count = int(self.token_drop > 0) + 1
        total_frames = 0
        final_overlap_frames = 0
        for i in range(num_chunks):
            t_start_idx = i * self.tokens_chunk_size
            t_end_idx = t_start_idx + self.tokens_chunk_size + self.token_overlap
            clip_token_len = max(0, min(t_end_idx, z_len) - min(t_start_idx, z_len))
            clip_frame_len = clip_token_len * self.vae_ratio_t
            for j in range(split_count):
                f_start_idx = j * chunk_dec
                f_end_idx = min(f_start_idx + chunk_dec, clip_frame_len)
                chunk_frames = max(0, f_end_idx - f_start_idx - self.frame_pre_padding)
                if j == 0:
                    total_frames += chunk_frames
                else:
                    final_overlap_frames = chunk_frames
        return total_frames + final_overlap_frames - self._decode_temporal_pad_frames(z_len, pad_tokens)

    def _decode_temporal_chunks(self, z_len):
        pseudo_total_tokens = z_len + self.token_drop
        pad_tokens = (-pseudo_total_tokens) % self.tokens_chunk_size
        pseudo_total_tokens += pad_tokens
        num_chunks = pseudo_total_tokens // self.tokens_chunk_size - int(self.token_drop > 0)
        if num_chunks < 1:
            pad_tokens += self.tokens_chunk_size
            num_chunks += 1
        return pad_tokens, num_chunks

    def decode_output_shape(self, input_shape):
        b, c, t, h, w = input_shape
        if self.noncausal:
            # four frames per latent, the first latent of every 5-latent block keeps one
            frames = t * self.vae_ratio_t - self.decoder.frames_to_trim * -(-t // self.decoder.block)
        elif t == 1:
            frames = 1
        else:
            pad_tokens, num_chunks = self._decode_temporal_chunks(t)
            frames = self._decode_temporal_frame_plan(t + pad_tokens, num_chunks, pad_tokens)
        return (b, self.decoder.out_channels, frames, h * self.vae_ratio, w * self.vae_ratio)

    def _finalize_pixels(self, part):
        part = part * self.pixel_std.to(device=part.device, dtype=torch.float32)
        return part.add_(self.pixel_mean.to(device=part.device, dtype=torch.float32)).clamp_(0.0, 1.0)

    def decode_temporal(self, z, output_buffer=None, on_chunk: Callable[[int, int], None] | None = None):
        chunk_dec = self.tokens_chunk_size * self.vae_ratio_t
        split_count = int(self.token_drop > 0) + 1
        if output_buffer is None:
            output_buffer = torch.empty(self.decode_output_shape(z.shape), dtype=torch.float32, device="cpu")

        pad_tokens, num_chunks = self._decode_temporal_chunks(z.shape[2])
        if pad_tokens > 0:
            pad_z = z[:, :, -1:, :, :].repeat(1, 1, pad_tokens, 1, 1)
            z = torch.cat([z, pad_z], dim=2)

        dec = output_buffer
        dec_overlap = None
        write_pos = 0

        def write_part(part):
            nonlocal write_pos
            part_frames = part.shape[2]
            if part_frames <= 0:
                return
            part = self._finalize_pixels(part)
            copy_frames = min(part_frames, max(0, dec.shape[2] - write_pos))
            if copy_frames > 0:
                dec[:, :, write_pos:write_pos + copy_frames, :, :].copy_(part[:, :, :copy_frames, :, :])
                write_pos += copy_frames

        for i in range(num_chunks):
            t_start_idx = i * self.tokens_chunk_size
            t_end_idx = t_start_idx + self.tokens_chunk_size + self.token_overlap
            clip_z = z[:, :, t_start_idx:t_end_idx, :, :]
            clip_dec = self.tiled_decode(clip_z)

            for j in range(split_count):
                f_start_idx = j * chunk_dec
                f_end_idx = min(f_start_idx + chunk_dec, clip_dec.shape[2])
                clip_dec_chunk = clip_dec[:, :, f_start_idx:f_end_idx, :, :]
                clip_dec_chunk = clip_dec_chunk[:, :, self.frame_pre_padding:, :, :]
                if j == 0:
                    if dec_overlap is not None:
                        clip_dec_chunk = self.blend(dec_overlap, clip_dec_chunk, self.frame_overlap, dim=-3)
                        dec_overlap = None
                    write_part(clip_dec_chunk)
                else:
                    dec_overlap = clip_dec_chunk.contiguous()

            if i == num_chunks - 1 and dec_overlap is not None:
                write_part(dec_overlap)
                dec_overlap = None

            del clip_dec, clip_z, clip_dec_chunk
            if on_chunk is not None:
                on_chunk(i + 1, num_chunks)

        return dec

    # encoding (keyframes and reference images)

    def _encode_moments(self, x):
        return self.quant_conv(self.encoder(x))

    def _normalize_pixels(self, x):
        # ImageNet-normalized pixels, exactly like the reference VAE wrapper's
        # ``pixels*2-1`` -> ``_normalize_pixels`` (out of place: callers may hold
        # the tensor on the device already)
        mean = self.pixel_mean.to(device=x.device, dtype=x.dtype)
        std = self.pixel_std.to(device=x.device, dtype=x.dtype)
        return (x + 1.0).mul(0.5).sub(mean).div(std)

    def tiled_encode(self, x):
        height, width = x.shape[-2], x.shape[-1]
        y_idx, y_len, y_overlap = self.split_tiles(height)
        x_idx, x_len, x_overlap = self.split_tiles(width)

        rows = [
            [self._encode_moments(x[..., i_pos:i_pos + i_len, j_pos:j_pos + j_len])
             for j_pos, j_len in zip(x_idx, x_len)]
            for i_pos, i_len in zip(y_idx, y_len)
        ]

        latent_y_overlap = [o // self.vae_ratio for o in y_overlap]
        latent_x_overlap = [o // self.vae_ratio for o in x_overlap]

        result_rows = []
        for i, row in enumerate(rows):
            result_row = []
            for j, tile in enumerate(row):
                if i > 0:
                    tile = self.blend(rows[i - 1][j], tile, latent_y_overlap[i - 1], dim=-2)
                if j > 0:
                    tile = self.blend(row[j - 1], tile, latent_x_overlap[j - 1], dim=-1)
                if i < len(rows) - 1:
                    tile = tile[..., :-latent_y_overlap[i], :]
                if j < len(row) - 1:
                    tile = tile[..., :, :-latent_x_overlap[j]]
                result_row.append(tile)
            result_rows.append(torch.cat(result_row, dim=-1))
        return torch.cat(result_rows, dim=-2)

    def encode_native(self, pixels: torch.Tensor) -> torch.Tensor:
        """``[B,3,H,W]`` / ``[B,3,T,H,W]`` in [-1, 1] -> normalized latents.

        The caller owns the GPU residency (``encoder_to_compute`` /
        ``encoder_to_host``) so several materials share one weight move.
        """
        with torch.no_grad():
            x = pixels.to(device=self.device, dtype=self.dtype)
            if x.ndim == 4:
                x = x.unsqueeze(2)
            x = self._normalize_pixels(x)
            if x.shape[2] == 1:
                moments = self.tiled_encode(x)[:, :, -1:]
            else:
                moments = self.encode_temporal(x)
            mean = torch.chunk(moments.float(), 2, dim=1)[0]
            # ComfyUI casts the whole VAE (buffers included) to the compute dtype,
            # so its normalization constants are fp16-rounded. Match that here,
            # even though ``to_compute`` parks these buffers as float32.
            latents_mean = self.latents_mean.to(dtype=self.dtype).to(mean).view(1, -1, 1, 1, 1)
            latents_std = self.latents_std.to(dtype=self.dtype).to(mean).view(1, -1, 1, 1, 1)
            return (mean - latents_mean) / latents_std

    def encode_temporal(self, x):
        """Frame clip -> latents, one VAE clip (17 frames) at a time."""
        z_list = []
        for i in range(math.ceil(x.shape[2] / self.clip_length)):
            clip_x = x[:, :, i * self.clip_length:(i + 1) * self.clip_length]
            if clip_x.shape[2] < self.clip_length:
                pad_frames = clip_x[:, :, -1:].repeat(1, 1, self.clip_length - clip_x.shape[2], 1, 1)
                clip_x = torch.cat([clip_x, pad_frames], dim=2)
            z_list.append(self.tiled_encode(clip_x))
        z = torch.cat(z_list, dim=2)
        if self.token_drop > 0:
            z = z[:, :, :-self.token_drop]
        return z

    def encode_streamed(self, pixels: torch.Tensor, clips_per_batch: int = 2) -> torch.Tensor:
        """Host ``[B,3,T,H,W]`` -> latents, only a few clips on the card at once.

        Bit-identical to ``encode_temporal``: ``tiled_encode`` is independent per
        17-frame clip, so the only cross-clip state is the final ``token_drop``.
        A long reference video never has to sit on the GPU as normalized pixels;
        uint8 pixels (0..255) are also accepted and converted per clip.
        """
        with torch.no_grad():
            host = pixels
            if host.ndim == 4:
                host = host.unsqueeze(2)
            clip = self.clip_length
            groups = math.ceil(host.shape[2] / clip)
            means = []
            for start in range(0, groups, max(1, clips_per_batch)):
                stop = min(start + max(1, clips_per_batch), groups)
                chunk = host[:, :, start * clip:stop * clip]
                want = (stop - start) * clip
                if chunk.shape[2] < want:
                    pad = chunk[:, :, -1:].repeat(1, 1, want - chunk.shape[2], 1, 1)
                    chunk = torch.cat([chunk, pad], dim=2)
                x = chunk.to(device=self.device)
                if x.dtype == torch.uint8:
                    x = x.to(self.dtype) / 255.0 * 2.0 - 1.0
                else:
                    x = x.to(dtype=self.dtype)
                means.append(torch.chunk(self.tiled_encode(self._normalize_pixels(x)).float(), 2, dim=1)[0])
            z = torch.cat(means, dim=2)
            # same fp16 rounding as ``encode_native`` (ComfyUI casts the buffers)
            latents_mean = self.latents_mean.to(dtype=self.dtype).to(z).view(1, -1, 1, 1, 1)
            latents_std = self.latents_std.to(dtype=self.dtype).to(z).view(1, -1, 1, 1, 1)
            z = (z - latents_mean) / latents_std
            if self.token_drop > 0:
                z = z[:, :, :-self.token_drop]
            return z

    def decode_noncausal(self, z, output_buffer=None, on_chunk: Callable[[int, int], None] | None = None):
        # the whole clip decodes in one pass; blocks of finalized frames stream out as they come off the head
        if output_buffer is None:
            output_buffer = torch.empty(self.decode_output_shape(z.shape), dtype=torch.float32, device="cpu")
        still = z.shape[2] == 1
        if still:
            # a lone latent decodes badly here too; the first frame of a full block of copies is as good as
            # the stock decoder's still path
            z = z.repeat(1, 1, self.decoder.block, 1, 1)
        for i in range(z.shape[0]):
            for f0, part in self.decoder.iter_decode(self.post_quant_conv(z[i:i + 1])):
                if still:
                    output_buffer[i:i + 1].copy_(self._finalize_pixels(part[:, :, :1]))
                    break
                output_buffer[i:i + 1, :, f0:f0 + part.shape[2]].copy_(self._finalize_pixels(part))
        if on_chunk is not None:
            on_chunk(1, 1)
        return output_buffer

    def decode(self, z: torch.Tensor, output_buffer=None, on_chunk=None) -> torch.Tensor:
        # Decoding never needs a graph. Without this, the 36 int8 blocks keep
        # every hidden state alive for a backward that never runs; the service
        # already calls this inside inference_mode, this makes a direct call safe.
        with torch.no_grad():
            z = z.to(device=self.device, dtype=self.dtype)
            mean = self.latents_mean.to(z).view(1, -1, 1, 1, 1)
            std = self.latents_std.to(z).view(1, -1, 1, 1, 1)
            z = z * std + mean
            if self.noncausal:
                return self.decode_noncausal(z, output_buffer, on_chunk)
            if z.shape[2] == 1:
                first = slice(self.frame_pre_padding, self.frame_pre_padding + 1)
                dec = self.tiled_decode(z.repeat(1, 1, self.tokens_chunk_size, 1, 1), first)
                dec = self._finalize_pixels(dec)
                if output_buffer is None:
                    return dec.cpu()
                output_buffer.copy_(dec)
                return output_buffer
            return self.decode_temporal(z, output_buffer, on_chunk)


def load_video_vae(
    model: VideoVAE,
    path: str | Path,
    index,
    dtype: torch.dtype = torch.float16,
    device: str | torch.device = "cuda",
    key_map: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Fill ``model`` from a stock-H3 video VAE checkpoint (decoder + causal encoder).

    Tensors land on ``device`` in the dtype the forward wants; the caller owns
    the GPU move (``to_compute`` / ``encoder_to_compute``) and the host
    bookkeeping (``capture_host``). ``key_map`` renames on-disk keys before they
    are resolved against the module tree (the Sol variant names its decoder
    blocks ``decoder.blocks.``).
    """
    from .checkpoint import CheckpointReader

    from .weights import assign_param as _assign
    from .weights import get_module as _get_module
    from .weights import materialize as _materialize

    path = Path(path)
    device = torch.device(device)
    stats = {"tensors": 0, "int8_modules": 0, "skipped": 0}
    with CheckpointReader(path) as reader:
        for raw_key, info in index.tensors.items():
            key = key_map(raw_key) if key_map is not None else raw_key
            if raw_key.endswith(".comfy_quant") or raw_key == "decoder.mask_token":
                continue
            if not (key.startswith(("decoder.", "post_quant_conv.", "encoder.", "quant_conv."))
                    or key.startswith("latents_")):
                stats["skipped"] += 1
                continue
            if raw_key.endswith(".weight_scale"):
                continue
            base, _, param = key.rpartition(".")
            owner = _get_module(model, base) if base else model
            if key.startswith("latents_"):
                target = torch.float32
            else:
                target = dtype
            if isinstance(owner, nn.Parameter):
                # The checkpoint stores the block norms as modules
                # (``norm1.weight``); this port keeps the RMSNorm weight as a
                # bare Parameter, so assign the tensor itself.
                if param != "weight":
                    raise ValueError(f"unexpected tensor path {key}")
                owner.data = _materialize(reader.tensor(raw_key), device, target)
                stats["tensors"] += 1
                continue
            if param == "weight" and info.quant is not None:
                weight = _materialize(reader.tensor(raw_key), device, torch.int8)
                scale_key = f"{raw_key.rpartition('.')[0]}.weight_scale"
                if scale_key not in index.tensors:
                    raise ValueError(f"int8 tensor without weight_scale: {raw_key}")
                scale = _materialize(reader.tensor(scale_key), device, torch.float32)
                owner.load_int8(weight, scale, info.quant)
                stats["int8_modules"] += 1
                stats["tensors"] += 1
                continue
            value = _materialize(reader.tensor(raw_key), device, target)
            _assign(owner, param, value)
            stats["tensors"] += 1
    return stats


def load_sol_vae(
    model: VideoVAE,
    path: str | Path,
    index,
    dtype: torch.dtype = torch.float16,
    device: str | torch.device = "cuda",
) -> dict[str, Any]:
    """Fill a whole-clip ``VideoVAE(noncausal=True)`` from ``minimax_h3_sol_vae_int8_convrot``.

    The Sol decoder is not the stock ViT decoder with 24 layers: it is
    ``NonCausalViT3DDecoder`` (local 16x16 spatial windows over 5-latent
    temporal blocks, 5 global rows per block, whole clip in one pass), whose
    blocks live under ``decoder.blocks.`` — exactly the on-disk prefix, so no
    key mapping is needed.
    """
    return load_video_vae(model, path, index, dtype=dtype, device=device)
