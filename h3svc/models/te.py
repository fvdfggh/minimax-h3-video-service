"""Standalone Qwen3-VL text + vision towers used for MiniMax H3 conditioning.

The H3 text encoder is Qwen3-VL-32B truncated to 50 layers with no final norm
and no lm_head, so the conditioning is simply the hidden state after the last
block. Prompts are not chat-templated: ids are raw prompt text with vision
blocks spliced in. The text projections are INT8 ConvRot weights and run the
W8A8 kernel: activations are quantized per row around the rotated GEMM, so
host memory carries int8 weights and the card only holds the streamed block.

Reference images reach the text encoder as Qwen3-VL vision blocks: the ViT
merges each image into text-width tokens that replace the ``<|image_pad|>``
span, its DeepStack mergers feed the first three decoder layers at the image
positions, and the decoder runs interleaved 3-axis mRoPE.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import comfy_kitchen as ck

from .dit import Linear, RMSNorm

LayerHook = Callable[[int, nn.Module], None]

DEFAULT_ROPE_THETA = 5_000_000.0
DEFAULT_NORM_EPS = 1e-6
EMBEDDING_DTYPE = torch.bfloat16
#: The reference text tower runs its residual stream in fp16 (ComfyUI's
#: ``h3mg/te_accel`` casts the fp32 embeds down and passes ``dtype=fp16``).
TEXT_COMPUTE_DTYPE = torch.float16
#: ComfyUI's SDPA backend priority, verbatim (comfy/ops.py).
SDPA_BACKEND_PRIORITY = [SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION,
                         SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
SDPA_LARGE_INPUT = 1024 * 128
#: Qwen3-VL interleaved mRoPE sections (T, H, W) over head_dim / 2
DEFAULT_ROPE_DIMS = (24, 20, 20)

# Qwen3-VL-32B vision tower shape (checkpoint-derived constants)
VISION_HIDDEN = 1152
VISION_HEADS = 16
VISION_DEPTH = 27
VISION_INTERMEDIATE = 4304
VISION_PATCH = 16
VISION_TEMPORAL_PATCH = 2
VISION_IN_CHANNELS = 3
VISION_MERGE = 2
VISION_POS_EMBEDDINGS = 2304
VISION_DEEPSTACK = (8, 16, 24)
VISION_THETA = 10000.0
VISION_MIN_PIXELS = 3136
VISION_MAX_PIXELS = 12_845_056


class Embedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim, dtype=dtype))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids, self.weight)


def text_rope_matrix(position_ids: torch.Tensor, head_dim: int, theta: float,
                     device: torch.device) -> torch.Tensor:
    """ComfyUI's split-half rope matrix (``precompute_freqs_cis`` + ``rope_matrix``).

    ``position_ids`` is ``(1, seq)`` for text-only prompts and ``(3, seq)`` when
    image spans own their T/H/W positions; the latter takes the interleaved
    mRoPE branch, where T fills every dimension and H/W replace every third slot
    of their section. The result is packed as 2x2 rotation blocks so the same
    compiled kernel ComfyUI uses (``comfy_kitchen.apply_rope_split_half``) can
    consume it.
    """
    theta_numerator = torch.arange(0, head_dim, 2, device=device).float()
    inv_freq = 1.0 / (theta ** (theta_numerator / head_dim))
    inv_freq_expanded = inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
    position_ids_expanded = position_ids[:, None, :].float()
    freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
    if position_ids.shape[0] > 1:
        interleaved = freqs[0].clone()
        for axis, offset in ((1, 1), (2, 2)):
            length = DEFAULT_ROPE_DIMS[axis] * 3
            index = slice(offset, length, 3)
            interleaved[..., index] = freqs[axis, ..., index]
        emb = torch.cat((interleaved, interleaved), dim=-1)
        cos = emb.cos().unsqueeze(0)
        sin = emb.sin().unsqueeze(0)
    else:
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().unsqueeze(1)
        sin = emb.sin().unsqueeze(1)
    half = sin.shape[-1] // 2
    matrix = torch.stack((cos[..., :half], -sin[..., half:], sin[..., :half], cos[..., half:]), dim=-1)
    return matrix.reshape(*matrix.shape[:-1], 2, 2)


def mrope_position_ids(spans: Sequence[dict], grids: Sequence[torch.Tensor], seq_len: int,
                       device: torch.device) -> torch.Tensor | None:
    """``(3, seq)`` T/H/W positions: text runs sequentially, each image span gets its grid.

    The temporal axis advances by one over the image while the spatial axes
    advance by the merged grid side, so text after the image continues from the
    spatial extent (the accumulated ``offset`` keeps later spans aligned).
    """
    position_ids = None
    offset = 0
    for span, grid in zip(spans, grids):
        grid = grid.reshape(-1, 3)
        start = int(span["index"])
        if position_ids is None:
            position_ids = torch.zeros((3, seq_len), device=device)
            position_ids[:, :start] = torch.arange(0, start, device=device)
        end = int(span["size"]) + start
        len_max = int(grid.max()) // 2
        start_next = len_max + start
        position_ids[:, end:] = torch.arange(
            start_next + offset, start_next + (seq_len - end) + offset, device=device)
        position_ids[0, start:end] = start + offset
        max_h = int(grid[0][1]) // 2
        position_ids[1, start:end] = torch.arange(
            start + offset, start + max_h + offset, device=device
        ).unsqueeze(1).repeat(1, math.ceil((end - start) / max_h)).flatten(0)[:end - start]
        max_w = int(grid[0][2]) // 2
        position_ids[2, start:end] = torch.arange(
            start + offset, start + max_w + offset, device=device
        ).unsqueeze(0).repeat(math.ceil((end - start) / max_w), 1).flatten(0)[:end - start]
        offset += len_max - (end - start)
    return position_ids


def vision_inputs(spans: Sequence[dict], features: Sequence[dict], seq_len: int,
                  device: torch.device) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """DeepStack mask and per-layer features for the decoder, in tower order."""
    masks = torch.zeros((1, seq_len), dtype=torch.bool, device=device)
    deepstack: list[torch.Tensor] = []
    for span, feature in zip(spans, features):
        start, size = int(span["index"]), int(span["size"])
        masks[0, start:start + size] = True
        layers = feature["deepstack"]
        if not deepstack:
            deepstack = [layer.to(device) for layer in layers]
        else:
            deepstack = [torch.cat([deepstack[i], layers[i].to(device)], dim=0)
                         for i in range(len(deepstack))]
    return masks, deepstack


class Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        eps: float = DEFAULT_NORM_EPS,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_proj = Linear(hidden_size, num_heads * head_dim, False, dtype)
        self.k_proj = Linear(hidden_size, num_kv_heads * head_dim, False, dtype)
        self.v_proj = Linear(hidden_size, num_kv_heads * head_dim, False, dtype)
        self.o_proj = Linear(num_heads * head_dim, hidden_size, False, dtype)
        self.q_norm = RMSNorm(head_dim, eps)
        self.k_norm = RMSNorm(head_dim, eps)

    def forward(self, x: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
        batch, seq, _ = x.shape
        q = self.q_proj(x).view(batch, seq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)
        k = self.k_norm(k)
        if matrix.dim() == 5:
            # ComfyUI's apply_rope: the per-sequence matrix needs the leading
            # batch axis the fused kernel broadcasts the heads onto.
            matrix = matrix.unsqueeze(0)
        q, k = ck.apply_rope_split_half(q, k, matrix)
        if self.num_heads != self.num_kv_heads:
            # ComfyUI's SDPA path repeats the KV heads whenever the fused
            # kernels cannot take GQA together with an additive mask.
            repeat = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)
        mask = self._causal_mask(seq, q.dtype, q.device)
        if q.nelement() >= SDPA_LARGE_INPUT:
            with sdpa_kernel(SDPA_BACKEND_PRIORITY, set_priority=True):
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0,
                                                     is_causal=False)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0,
                                                 is_causal=False)
        out = out.transpose(1, 2).reshape(batch, seq, self.num_heads * self.head_dim)
        return self.o_proj(out)

    def _causal_mask(self, seq: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        cached = getattr(self, "_mask_cache", None)
        if cached is not None and cached[0] == seq and cached[1] == dtype and cached[2] == device:
            return cached[3]
        mask = torch.empty(seq, seq, dtype=dtype, device=device).fill_(
            torch.finfo(dtype).min / 4).triu_(1).unsqueeze(0).unsqueeze(0)
        self._mask_cache = (seq, dtype, device, mask)
        return mask


class MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.gate_proj = Linear(hidden_size, intermediate_size, False, dtype)
        self.up_proj = Linear(hidden_size, intermediate_size, False, dtype)
        self.down_proj = Linear(intermediate_size, hidden_size, False, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TextBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        intermediate_size: int,
        eps: float = DEFAULT_NORM_EPS,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(hidden_size, eps)
        self.self_attn = Attention(hidden_size, num_heads, num_kv_heads, head_dim, eps, dtype)
        self.post_attention_layernorm = RMSNorm(hidden_size, eps)
        self.mlp = MLP(hidden_size, intermediate_size, dtype)

    def forward(self, x: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), matrix)
        return x + self.mlp(self.post_attention_layernorm(x))


class TextTower(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        num_layers: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        intermediate_size: int,
        rope_theta: float = DEFAULT_ROPE_THETA,
        eps: float = DEFAULT_NORM_EPS,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.embed_tokens = Embedding(vocab_size, hidden_size, EMBEDDING_DTYPE)
        self.layers = nn.ModuleList(
            [
                TextBlock(hidden_size, num_heads, num_kv_heads, head_dim, intermediate_size, eps, dtype)
                for _ in range(num_layers)
            ]
        )
        self._rope_cache: tuple[int, torch.device, torch.Tensor, torch.Tensor] | None = None

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Token ids [B, S] -> fp32 hidden states on the embedding's device."""
        return self.embed_tokens(input_ids).to(torch.float32)

    def _rope(self, seq_len: int, device: torch.device) -> torch.Tensor:
        cached = self._rope_cache
        if cached is not None and cached[0] == seq_len and cached[1] == device:
            return cached[2]
        position_ids = torch.arange(0, seq_len, device=device).unsqueeze(0)
        matrix = text_rope_matrix(position_ids, self.head_dim, self.rope_theta, device)
        self._rope_cache = (seq_len, device, matrix)
        return matrix

    def forward(
        self,
        embeds: torch.Tensor,
        layer_hook: LayerHook | None = None,
        position_ids: torch.Tensor | None = None,
        visual_pos_masks: torch.Tensor | None = None,
        deepstack_embeds: Sequence[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        x = embeds.to(TEXT_COMPUTE_DTYPE)
        if position_ids is None:
            matrix = self._rope(x.shape[1], x.device)
        else:
            matrix = text_rope_matrix(position_ids, self.head_dim, self.rope_theta, x.device)
        for index, layer in enumerate(self.layers):
            if layer_hook is not None:
                layer_hook(index, layer)
            x = layer(x, matrix)
            # DeepStack: the vision tower's per-layer features land in the
            # first decoder layers, added at the image positions only.
            if deepstack_embeds is not None and index < len(deepstack_embeds):
                x[visual_pos_masks] = x[visual_pos_masks] + deepstack_embeds[index].to(x)
        return x


class TextEncoderModel(nn.Module):
    def __init__(self, *, text: dict, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.text = TextTower(**text, dtype=dtype)

    def forward(
        self,
        embeds: torch.Tensor,
        layer_hook: LayerHook | None = None,
        position_ids: torch.Tensor | None = None,
        visual_pos_masks: torch.Tensor | None = None,
        deepstack_embeds: Sequence[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        return self.text(embeds, layer_hook=layer_hook, position_ids=position_ids,
                         visual_pos_masks=visual_pos_masks, deepstack_embeds=deepstack_embeds)


# --------------------------------------------------------------------------- #
# Qwen3-VL vision tower (patch embed -> 27 blocks -> merger + DeepStack)
# --------------------------------------------------------------------------- #

class VisionPatchEmbed(nn.Module):
    def __init__(self, hidden_size: int, patch_size: int, temporal_patch_size: int,
                 in_channels: int, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        kernel = (temporal_patch_size, patch_size, patch_size)
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.in_channels = in_channels
        self.embed_dim = hidden_size
        self.proj = nn.Conv3d(in_channels, hidden_size, kernel_size=kernel, stride=kernel,
                              bias=True, dtype=dtype)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        x = patches.view(-1, self.in_channels, self.temporal_patch_size,
                         self.patch_size, self.patch_size)
        return self.proj(x).view(-1, self.embed_dim)


class VisionMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.linear_fc1 = nn.Linear(hidden_size, intermediate_size, bias=True, dtype=dtype)
        self.linear_fc2 = nn.Linear(intermediate_size, hidden_size, bias=True, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # the ViT MLP is the tanh-approximated GELU; the mergers below use exact GELU
        return self.linear_fc2(F.gelu(self.linear_fc1(x), approximate="tanh"))


class VisionAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=True, dtype=dtype)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=True, dtype=dtype)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        seq = x.shape[0]
        q, k, v = self.qkv(x).view(seq, 3, self.num_heads, self.head_dim).permute(1, 0, 2, 3).unbind(0)
        # ComfyUI's ViT rotates (seq, heads, dim) through the same fused kernel
        # the decoder uses: the 2x2 split-half matrix carries one (heads=1) slot
        # that broadcasts, so q/k keep the model dtype.
        half = sin.shape[-1] // 2
        matrix = torch.stack((cos[..., :half], -sin[..., half:], sin[..., :half],
                              cos[..., half:]), dim=-1)
        matrix = matrix.reshape(*matrix.shape[:-1], 2, 2).unsqueeze(0)
        q, k = ck.apply_rope_split_half(q.unsqueeze(0), k.unsqueeze(0), matrix)
        q, k = q.squeeze(0), k.squeeze(0)
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0), is_causal=False,
        )
        return self.proj(out[0].transpose(0, 1).reshape(seq, self.num_heads * self.head_dim))


class VisionBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int,
                 dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, eps=DEFAULT_NORM_EPS, dtype=dtype)
        self.norm2 = nn.LayerNorm(hidden_size, eps=DEFAULT_NORM_EPS, dtype=dtype)
        self.attn = VisionAttention(hidden_size, num_heads, dtype)
        self.mlp = VisionMLP(hidden_size, intermediate_size, dtype)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class VisionMerger(nn.Module):
    """Spatial merge: LayerNorm before the shuffle, then fc1-gelu-fc2 to text width."""

    def __init__(self, hidden_size: int, merge_size: int, out_hidden_size: int,
                 dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.merge_dim = hidden_size * (merge_size ** 2)
        self.norm = nn.LayerNorm(hidden_size, eps=DEFAULT_NORM_EPS, dtype=dtype)
        self.linear_fc1 = nn.Linear(self.merge_dim, self.merge_dim, dtype=dtype)
        self.linear_fc2 = nn.Linear(self.merge_dim, out_hidden_size, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_fc2(F.gelu(self.linear_fc1(self.norm(x).view(-1, self.merge_dim))))


class VisionDeepstackMerger(VisionMerger):
    """DeepStack variant: the LayerNorm is applied after the shuffle."""

    def __init__(self, hidden_size: int, merge_size: int, out_hidden_size: int,
                 dtype: torch.dtype | None = None) -> None:
        super().__init__(hidden_size, merge_size, out_hidden_size, dtype)
        self.norm = nn.LayerNorm(self.merge_dim, eps=DEFAULT_NORM_EPS, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_fc2(F.gelu(self.linear_fc1(self.norm(x.view(-1, self.merge_dim)))))


class VisionTower(nn.Module):
    def __init__(
        self,
        out_hidden_size: int,
        hidden_size: int = VISION_HIDDEN,
        num_heads: int = VISION_HEADS,
        depth: int = VISION_DEPTH,
        intermediate_size: int = VISION_INTERMEDIATE,
        patch_size: int = VISION_PATCH,
        temporal_patch_size: int = VISION_TEMPORAL_PATCH,
        in_channels: int = VISION_IN_CHANNELS,
        spatial_merge_size: int = VISION_MERGE,
        num_position_embeddings: int = VISION_POS_EMBEDDINGS,
        deepstack_visual_indexes: Sequence[int] = VISION_DEEPSTACK,
        rope_theta: float = VISION_THETA,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.spatial_merge_size = spatial_merge_size
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.deepstack_visual_indexes = tuple(deepstack_visual_indexes)
        self.patch_embed = VisionPatchEmbed(hidden_size, patch_size, temporal_patch_size,
                                            in_channels, dtype)
        self.pos_embed = nn.Embedding(num_position_embeddings, hidden_size, dtype=dtype)
        self.num_grid_per_side = int(round(num_position_embeddings ** 0.5))
        rotary_dim = self.head_dim // 2
        self.register_buffer(
            "inv_freq",
            1.0 / (rope_theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)),
            persistent=False,
        )
        self.blocks = nn.ModuleList([
            VisionBlock(hidden_size, num_heads, intermediate_size, dtype) for _ in range(depth)
        ])
        self.merger = VisionMerger(hidden_size, spatial_merge_size, out_hidden_size, dtype)
        self.deepstack_merger_list = nn.ModuleList([
            VisionDeepstackMerger(hidden_size, spatial_merge_size, out_hidden_size, dtype)
            for _ in self.deepstack_visual_indexes
        ])

    def rot_pos_emb(self, grid: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
        merge = self.spatial_merge_size
        rows = grid.tolist()
        max_hw = max(max(h, w) for _, h, w in rows)
        # ComfyUI's VisionRotaryEmbedding lives in the model dtype, so the outer
        # product and every cos/sin below round at fp16 for the director's tower.
        inv_freq = self.inv_freq.to(dtype) if dtype is not None else self.inv_freq
        freq_table = torch.outer(torch.arange(max_hw, device=inv_freq.device,
                                              dtype=inv_freq.dtype), inv_freq)
        device = freq_table.device
        total = sum(int(t * h * w) for t, h, w in rows)
        pos_ids = torch.empty((total, 2), dtype=torch.long, device=device)
        offset = 0
        for frames, height, width in rows:
            frames, height, width = int(frames), int(height), int(width)
            merged_h, merged_w = height // merge, width // merge
            block_rows = torch.arange(merged_h, device=device)
            block_cols = torch.arange(merged_w, device=device)
            intra = torch.arange(merge, device=device)
            row_idx = (block_rows[:, None, None, None] * merge + intra[None, None, :, None])
            col_idx = (block_cols[None, :, None, None] * merge + intra[None, None, None, :])
            row_idx = row_idx.expand(merged_h, merged_w, merge, merge).reshape(-1)
            col_idx = col_idx.expand(merged_h, merged_w, merge, merge).reshape(-1)
            coords = torch.stack((row_idx, col_idx), dim=-1)
            if frames > 1:
                coords = coords.repeat(frames, 1)
            pos_ids[offset:offset + coords.shape[0]] = coords
            offset += coords.shape[0]
        return freq_table[pos_ids].flatten(1)

    def fast_pos_embed_interpolate(self, grid: torch.Tensor) -> torch.Tensor:
        side = self.num_grid_per_side
        device = self.pos_embed.weight.device
        pieces = []
        for _, height, width in grid.tolist():
            height, width = int(height), int(width)
            h = torch.linspace(0, side - 1, height, device=device)
            w = torch.linspace(0, side - 1, width, device=device)
            h_floor = h.int()
            w_floor = w.int()
            h_ceil = (h.int() + 1).clip(max=side - 1)
            w_ceil = (w.int() + 1).clip(max=side - 1)
            dh, dw = h - h_floor, w - w_floor
            base = h_floor * side
            base_ceil = h_ceil * side
            indices = [base[:, None] + w_floor[None], base[:, None] + w_ceil[None],
                       base_ceil[:, None] + w_floor[None], base_ceil[:, None] + w_ceil[None]]
            weights = [(1 - dh)[:, None] * (1 - dw)[None], (1 - dh)[:, None] * dw[None],
                       dh[:, None] * (1 - dw)[None], dh[:, None] * dw[None]]
            embeds = [self.pos_embed(index.reshape(-1)) * weight.reshape(-1, 1).to(self.pos_embed.weight.dtype)
                      for index, weight in zip(indices, weights)]
            pieces.append((embeds[0] + embeds[1] + embeds[2] + embeds[3]).view(height, width, -1))
        merge = self.spatial_merge_size
        out = []
        for piece, (frames, height, width) in zip(pieces, grid.tolist()):
            piece = piece.repeat(int(frames), 1, 1)
            out.append(
                piece.view(int(frames), height // merge, merge, width // merge, merge, -1)
                .permute(0, 1, 3, 2, 4, 5)
                .flatten(0, 4)
            )
        return torch.cat(out)

    def forward(self, patches: torch.Tensor, grid: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = self.patch_embed(patches)
        x = x + self.fast_pos_embed_interpolate(grid).to(x.device)
        rotary = self.rot_pos_emb(grid, x.dtype).to(x.device)
        # (N, 2 * rotary_dim) = head_dim; both halves share the same angle, so
        # split-half rotation pairs dim j with dim j + head_dim/2
        emb = torch.cat((rotary, rotary), dim=-1)
        # (N, 1, head_dim): one slot per token, broadcast over the heads
        cos = emb.cos().unsqueeze(1)
        sin = emb.sin().unsqueeze(1)
        deepstack: list[torch.Tensor] = []
        for index, block in enumerate(self.blocks):
            x = block(x, cos, sin)
            if index in self.deepstack_visual_indexes:
                deepstack.append(self.deepstack_merger_list[
                    self.deepstack_visual_indexes.index(index)](x))
        return self.merger(x), deepstack


def vision_grid(
    height: int,
    width: int,
    patch_size: int = VISION_PATCH,
    merge_size: int = VISION_MERGE,
    min_pixels: int = VISION_MIN_PIXELS,
    max_pixels: int = VISION_MAX_PIXELS,
) -> tuple[int, int, int]:
    """``(grid_t, grid_h, grid_w)`` of the ViT's resized input for a pixel size.

    ComfyUI's ``process_qwen2vl_images`` policy: snap to ``patch * merge``, then
    clamp to the pixel budget. The prompt tokenizer needs the merged token count
    before the pixels are encoded, so this is the single source of the geometry.
    """
    factor = patch_size * merge_size
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return 1, h_bar // patch_size, w_bar // patch_size


def vision_tokens(grid: tuple[int, int, int], merge_size: int = VISION_MERGE) -> int:
    """ViT patch count -> merged tokens the decoder sees for one image."""
    frames, height, width = grid
    return int(frames) * int(height) * int(width) // (merge_size * merge_size)


def prepare_vision_patches(
    image: torch.Tensor,
    patch_size: int = VISION_PATCH,
    temporal_patch_size: int = VISION_TEMPORAL_PATCH,
    merge_size: int = VISION_MERGE,
    min_pixels: int = VISION_MIN_PIXELS,
    max_pixels: int = VISION_MAX_PIXELS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``[B, H, W, C]`` pixels in [0, 1] -> flattened patches and ``(1, 3)`` grid.

    Same resize/normalize policy as ComfyUI's ``process_qwen2vl_images``: snapped
    to ``patch * merge``, clamped to the pixel budget, Qwen normalization
    (mean/std 0.5), a single frame duplicated to fill the temporal patch, then
    reordered into spatial-merge block order.
    """
    pixels = image[..., :3]
    batch, height, width, channels = pixels.shape
    pixels = pixels.permute(0, 3, 1, 2)
    single = pixels[0]
    _, grid_h, grid_w = vision_grid(height, width, patch_size, merge_size, min_pixels, max_pixels)
    h_bar, w_bar = grid_h * patch_size, grid_w * patch_size
    resized = F.interpolate(single.unsqueeze(0), size=(h_bar, w_bar),
                            mode="bilinear", align_corners=False).squeeze(0)
    normalized = (resized - 0.5) / 0.5
    grid_h, grid_w = h_bar // patch_size, w_bar // patch_size
    frames = normalized.unsqueeze(0).repeat(temporal_patch_size, 1, 1, 1)
    patches = frames.reshape(
        1, temporal_patch_size, channels, grid_h // merge_size, merge_size, patch_size,
        grid_w // merge_size, merge_size, patch_size,
    )
    patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    flatten = patches.reshape(
        grid_h * grid_w, channels * temporal_patch_size * patch_size * patch_size)
    grid = torch.tensor([[1, grid_h, grid_w]], dtype=torch.long, device=image.device)
    return flatten, grid


def prepare_video_patches(
    frames: torch.Tensor,
    patch_size: int = VISION_PATCH,
    temporal_patch_size: int = VISION_TEMPORAL_PATCH,
    merge_size: int = VISION_MERGE,
    min_pixels: int = VISION_MIN_PIXELS,
    max_pixels: int = VISION_MAX_PIXELS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``[2, H, W, C]`` frame pair -> patches with ``grid_t=1``.

    ComfyUI's ``process_video_block``: the same resize/normalize policy as a
    still image, but the two frames fill the temporal patch instead of one frame
    being repeated, so the merged token count matches a still of that size.
    """
    pixels = frames[..., :3]
    height, width = int(frames.shape[1]), int(frames.shape[2])
    pixels = pixels.permute(0, 3, 1, 2)
    if pixels.shape[0] != temporal_patch_size:
        raise ValueError(f"a video block needs {temporal_patch_size} frames, got {pixels.shape[0]}")
    _, grid_h, grid_w = vision_grid(height, width, patch_size, merge_size, min_pixels, max_pixels)
    h_bar, w_bar = grid_h * patch_size, grid_w * patch_size
    resized = F.interpolate(pixels, size=(h_bar, w_bar), mode="bilinear", align_corners=False)
    normalized = (resized - 0.5) / 0.5
    channels = normalized.shape[1]
    grid_h, grid_w = h_bar // patch_size, w_bar // patch_size
    patches = normalized.reshape(
        1, temporal_patch_size, channels, grid_h // merge_size, merge_size, patch_size,
        grid_w // merge_size, merge_size, patch_size,
    )
    patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    flatten = patches.reshape(
        grid_h * grid_w, channels * temporal_patch_size * patch_size * patch_size)
    grid = torch.tensor([[1, grid_h, grid_w]], dtype=torch.long, device=frames.device)
    return flatten, grid
