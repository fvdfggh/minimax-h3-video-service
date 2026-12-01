"""Qwen3.5-9B donor text tower (hybrid Gated DeltaNet + full attention).

The Plato's Key donor encoder is Qwen3.5-9B text tower + its 27-block vision
tower. The math below is a verbatim port of ``transformers.models.qwen3_5``
(``modeling_qwen3_5.py`` @ 5.14.1) so the numbers match the framework the PK key
was calibrated against, but every projection runs on the h3svc INT8 ConvRot
``Linear`` so the 9B tower streams through the same W8A8 kernel and layer
offload as the native 32B text encoder.

Two Qwen3.5 conventions differ from the native Qwen3-VL 32B tower and are easy
to get wrong:

* ``Qwen3_5RMSNorm`` is **zero-centred**: the stored weight is a delta from 1 and
  the norm applies ``x * (1 + w)`` (the 32B tower applies ``x * w``). The
  linear-attention gate norm (``Qwen3_5RMSNormGated``) is the usual ``x * w``.
* RoPE is **partial** (``partial_rotary_factor=0.25`` → 64 of 256 head dims) and
  interleaved mRoPE; text-only positions collapse the three axes to one.

Layer layout (32 layers, ``full_attention_interval=4``): layers 3/7/…/31 are
gated full attention (``self_attn``), the other 24 are Gated DeltaNet
(``linear_attn``). PK reads 6 tap layers (``donor_layers``) and concatenates
them into the 24,576-dim space the Ridge ``R`` expects.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dit import Linear
from .te import Embedding

# Qwen3.5-9B text tower shape (checkpoint/config-derived constants)
HIDDEN = 4096
INTERMEDIATE = 12288
NUM_LAYERS = 32
NUM_HEADS = 16
NUM_KV_HEADS = 4
HEAD_DIM = 256
KV_DIM = NUM_KV_HEADS * HEAD_DIM  # 1024
VOCAB = 248320
EPS = 1e-6
ROPE_THETA = 10_000_000.0
PARTIAL_ROTARY_FACTOR = 0.25
ROTARY_DIM = int(HEAD_DIM * PARTIAL_ROTARY_FACTOR)  # 64
MROPE_SECTION = (11, 11, 10)

# Gated DeltaNet (linear attention) shape
LIN_NUM_K_HEADS = 16
LIN_NUM_V_HEADS = 32
LIN_KEY_HEAD_DIM = 128
LIN_VALUE_HEAD_DIM = 128
LIN_KEY_DIM = LIN_NUM_K_HEADS * LIN_KEY_HEAD_DIM  # 2048
LIN_VALUE_DIM = LIN_NUM_V_HEADS * LIN_VALUE_HEAD_DIM  # 4096
LIN_CONV_DIM = LIN_KEY_DIM * 2 + LIN_VALUE_DIM  # 8192
LIN_CONV_KERNEL = 4
HEAD_RATIO = LIN_NUM_V_HEADS // LIN_NUM_K_HEADS  # 2

FULL_ATTENTION_LAYERS = frozenset(i for i in range(NUM_LAYERS) if (i + 1) % 4 == 0)


class DonorRMSNorm(nn.Module):
    """Qwen3.5 zero-centred RMSNorm: ``x * (1 + w)`` (weights stored ≈0)."""

    def __init__(self, dim: int, eps: float = EPS, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim, dtype=dtype))
        self.eps = eps

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self._norm(x.float()) * (1.0 + self.weight.float())
        return out.type_as(x)


class GatedRMSNorm(nn.Module):
    """Qwen3.5 ``Qwen3_5RMSNormGated``: standard ``x * w`` then ``* silu(gate)``."""

    def __init__(self, dim: int, eps: float = EPS) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        h = hidden_states.to(torch.float32)
        variance = h.pow(2).mean(-1, keepdim=True)
        h = h * torch.rsqrt(variance + self.eps)
        h = self.weight * h.to(input_dtype)
        h = h * F.silu(gate.to(torch.float32))
        return h.to(input_dtype)


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, None]:
    """Verbatim port of transformers' ``torch_chunk_gated_delta_rule`` (float32)."""
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)

    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, None


class GatedDeltaNet(nn.Module):
    """Qwen3.5 linear-attention layer (prefill path only)."""

    def __init__(self, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.conv1d = nn.Conv1d(
            in_channels=LIN_CONV_DIM,
            out_channels=LIN_CONV_DIM,
            bias=False,
            kernel_size=LIN_CONV_KERNEL,
            groups=LIN_CONV_DIM,
            padding=LIN_CONV_KERNEL - 1,
            dtype=dtype,
        )
        self.dt_bias = nn.Parameter(torch.ones(LIN_NUM_V_HEADS))
        self.A_log = nn.Parameter(torch.zeros(LIN_NUM_V_HEADS))
        self.norm = GatedRMSNorm(LIN_VALUE_HEAD_DIM)
        self.in_proj_qkv = Linear(HIDDEN, LIN_CONV_DIM, False, dtype, init=False)
        self.in_proj_z = Linear(HIDDEN, LIN_VALUE_DIM, False, dtype, init=False)
        self.in_proj_b = Linear(HIDDEN, LIN_NUM_V_HEADS, False, dtype, init=False)
        self.in_proj_a = Linear(HIDDEN, LIN_NUM_V_HEADS, False, dtype, init=False)
        self.out_proj = Linear(LIN_VALUE_DIM, HIDDEN, False, dtype, init=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, LIN_VALUE_HEAD_DIM)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, : mixed_qkv.shape[-1]])
        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(mixed_qkv, [LIN_KEY_DIM, LIN_KEY_DIM, LIN_VALUE_DIM], dim=-1)

        query = query.reshape(batch_size, seq_len, -1, LIN_KEY_HEAD_DIM)
        key = key.reshape(batch_size, seq_len, -1, LIN_KEY_HEAD_DIM)
        value = value.reshape(batch_size, seq_len, -1, LIN_VALUE_HEAD_DIM)

        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        if HEAD_RATIO > 1:
            query = query.repeat_interleave(HEAD_RATIO, dim=2)
            key = key.repeat_interleave(HEAD_RATIO, dim=2)

        core_attn_out, _ = chunk_gated_delta_rule(
            query, key, value, g=g, beta=beta, use_qk_l2norm_in_kernel=True
        )
        core_attn_out = core_attn_out.reshape(-1, LIN_VALUE_HEAD_DIM)
        z = z.reshape(-1, LIN_VALUE_HEAD_DIM)
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
        return self.out_proj(core_attn_out)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Partial RoPE: rotate only the first ``rotary_dim`` channels (unsqueeze_dim=1)."""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_embed = torch.cat([(q_rot * cos) + (rotate_half(q_rot) * sin), q_pass], dim=-1)
    k_embed = torch.cat([(k_rot * cos) + (rotate_half(k_rot) * sin), k_pass], dim=-1)
    return q_embed, k_embed


def text_rope(position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Interleaved-mRoPE cos/sin matching ``Qwen3_5TextRotaryEmbedding``.

    ``position_ids`` is ``[bs, seq]`` (text) or ``[3, bs, seq]`` (mRoPE). Text-only
    positions make the three axes identical, so the interleave is a no-op.
    """
    if position_ids.ndim == 2:
        if position_ids.shape[0] == 3:
            # already a (T,H,W) mRoPE tensor from the presentation plan
            position_ids = position_ids[:, None, :]
        else:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
    inv_freq = 1.0 / (
        ROPE_THETA ** (torch.arange(0, ROTARY_DIM, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / ROTARY_DIM)
    )
    inv_freq_expanded = inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1)
    position_ids_expanded = position_ids[:, :, None, :].float()
    with torch.autocast(device_type=device.type if device.type != "mps" else "cpu", enabled=False):
        freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
        freqs_t = freqs[0]
        for dim, offset in enumerate((1, 2), start=1):
            length = MROPE_SECTION[dim] * 3
            idx = slice(offset, length, 3)
            freqs_t[..., idx] = freqs[dim, ..., idx]
        emb = torch.cat((freqs_t, freqs_t), dim=-1)
        cos = emb.cos()
        sin = emb.sin()
    return cos.to(dtype=dtype), sin.to(dtype=dtype)


class DonorAttention(nn.Module):
    """Qwen3.5 gated full attention (q_proj doubles as a sigmoid gate)."""

    def __init__(self, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.num_key_value_groups = NUM_HEADS // NUM_KV_HEADS
        self.scaling = HEAD_DIM ** -0.5
        self.q_proj = Linear(HIDDEN, NUM_HEADS * HEAD_DIM * 2, False, dtype, init=False)
        self.k_proj = Linear(HIDDEN, KV_DIM, False, dtype, init=False)
        self.v_proj = Linear(HIDDEN, KV_DIM, False, dtype, init=False)
        self.o_proj = Linear(NUM_HEADS * HEAD_DIM, HIDDEN, False, dtype, init=False)
        self.q_norm = DonorRMSNorm(HEAD_DIM)
        self.k_norm = DonorRMSNorm(HEAD_DIM)

    def forward(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch, seq, _ = hidden_states.shape
        hidden_shape = (batch, seq, -1, HEAD_DIM)
        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(batch, seq, -1, HEAD_DIM * 2), 2, dim=-1
        )
        gate = gate.reshape(batch, seq, -1)

        q = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if self.num_key_value_groups > 1:
            k = k.repeat_interleave(self.num_key_value_groups, dim=1)
            v = v.repeat_interleave(self.num_key_value_groups, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scaling)
        out = out.transpose(1, 2).reshape(batch, seq, -1).contiguous()
        out = out * torch.sigmoid(gate)
        return self.o_proj(out)


class DonorMLP(nn.Module):
    def __init__(self, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.gate_proj = Linear(HIDDEN, INTERMEDIATE, False, dtype, init=False)
        self.up_proj = Linear(HIDDEN, INTERMEDIATE, False, dtype, init=False)
        self.down_proj = Linear(INTERMEDIATE, HIDDEN, False, dtype, init=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DonorBlock(nn.Module):
    def __init__(self, layer_idx: int, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.full_attention = layer_idx in FULL_ATTENTION_LAYERS
        self.mlp = DonorMLP(dtype)
        self.input_layernorm = DonorRMSNorm(HIDDEN)
        self.post_attention_layernorm = DonorRMSNorm(HIDDEN)
        if self.full_attention:
            self.self_attn = DonorAttention(dtype)
        else:
            self.linear_attn = GatedDeltaNet(dtype)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.input_layernorm(x)
        if self.full_attention:
            h = self.self_attn(h, cos, sin)
        else:
            h = self.linear_attn(h)
        x = residual + h
        residual = x
        x = residual + self.mlp(self.post_attention_layernorm(x))
        return x


class DonorTextTower(nn.Module):
    """Qwen3.5-9B text tower; ``forward`` returns the selected tap hidden states."""

    def __init__(self, dtype: torch.dtype | None = None, tap_indices: Sequence[int] = (),
                 num_layers: int = NUM_LAYERS) -> None:
        super().__init__()
        self.embed_tokens = Embedding(VOCAB, HIDDEN, None)
        self.layers = nn.ModuleList([DonorBlock(i, dtype) for i in range(num_layers)])
        self.norm = DonorRMSNorm(HIDDEN)
        # tap_indices: absolute indices into hidden_states = [emb, out_L0, ..., out_L31]
        self.tap_indices = tuple(int(i) for i in tap_indices)

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids).to(torch.float32)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        *,
        layer_hook: Callable[[int, nn.Module], None] | None = None,
        position_ids: torch.Tensor | None = None,
        tap_indices: Sequence[int] | None = None,
    ) -> torch.Tensor:
        taps = tuple(tap_indices) if tap_indices is not None else self.tap_indices
        x = inputs_embeds
        device, dtype = x.device, x.dtype
        if position_ids is None:
            position_ids = torch.arange(x.shape[1], device=device).unsqueeze(0)
        cos, sin = text_rope(position_ids, device, dtype)

        want = set(taps) if taps else set()
        captured: dict[int, torch.Tensor] = {}
        if 0 in want:
            captured[0] = x
        for index, layer in enumerate(self.layers):
            if layer_hook is not None:
                layer_hook(index, layer)
            x = layer(x, cos, sin)
            if (index + 1) in want:
                captured[index + 1] = x
        if taps:
            return torch.cat([captured[i] for i in taps], dim=-1)
        return self.norm(x)
