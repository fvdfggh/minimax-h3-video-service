"""Standalone MiniMax H3 audio-video DiT.

Ported from the ComfyUI reference implementation but free of `comfy.*` imports:
the only shared dependency is the standalone `comfy_kitchen` pip package, which
serves INT8 ConvRot GEMM and fused RMSNorm+RoPE. Weight storage follows the
checkpoint layout: int8 weights stay int8 and are consumed by `int8_linear`,
dense weights are float.

Both the DiT and the text tower run the W8A8 kernel: int8 weights stay int8
and the activations are quantized per row at the GEMM boundary.

Packed sequence per forward:
    [text | cond rows | audio | video]        t2va / fl2va
    [text | reference blocks | audio | video] ref2va
"""

from __future__ import annotations

import logging
import math
import os
import threading
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy_kitchen as ck

from .. import fwd_probe as _probe
from ..kernels import sol_sm75

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0
VISUAL_COND_TIMESTEP = 0.999
AUDIO_COND_TIMESTEP = 1.0

#: ``H3SVC_BLOCK_PROBE=1``: log a per-block fingerprint of ``h`` after each block,
#: so it can be lined up against the director's per-block ``RB`` probe.  Gated,
#: default off; only the digest is printed, no arithmetic is touched.
_BLOCK_PROBE = str(os.environ.get("H3SVC_BLOCK_PROBE", "") or "").strip().lower() not in (
    "", "0", "false", "off", "no")
_BLOCK_FWD = [0]

CONVROT_GROUPSIZE = 256

#: Normalised Hadamard frame per (group size, device); the ConvRot basis.
_HADAMARD: dict[tuple[int, str], torch.Tensor] = {}


def _hadamard(group: int, device: torch.device) -> torch.Tensor:
    """Normalised Hadamard matrix, identical to comfy_kitchen's builder."""
    key = (group, str(device))
    cached = _HADAMARD.get(key)
    if cached is not None:
        return cached
    if group < 4 or (group & (group - 1)) or math.log(group, 4) % 1 != 0:
        raise ValueError(f"ConvRot group size must be a power of 4, got {group}")
    h4 = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        dtype=torch.float32,
        device=device,
    )
    h = h4
    size = 4
    while size < group:
        h = torch.kron(h, h4)
        size *= 4
    h = h / math.sqrt(group)
    _HADAMARD[key] = h
    return h


def _rotate_groups(w: torch.Tensor, h_t: torch.Tensor, group: int) -> torch.Tensor:
    """``w @ H^T`` inside every group; the same op rotates into and out of basis."""
    out_f, in_f = w.shape
    return torch.matmul(w.reshape(out_f, in_f // group, group), h_t).reshape(out_f, in_f)


def dequant_convrot(q: torch.Tensor, scale: torch.Tensor, group: int) -> torch.Tensor:
    """INT8 ConvRot rows -> fp32 weights in the original basis.

    ComfyUI's fused kernel when the backend has it; the explicit Hadamard
    product is the same math bit for bit on the eager path.
    """
    try:
        return torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype(q, scale, group, 0)
    except (AttributeError, RuntimeError) as exc:
        logging.getLogger(__name__).debug("fused convrot dequant unavailable (%r); rotating explicitly", exc)
        w = q.to(dtype=torch.float32).mul_(scale)
        return _rotate_groups(w, _hadamard(group, q.device).transpose(0, 1).contiguous(), group)


# Overflow guards from the production Star7 fp16-exact patch: the hidden stream
# residual stays fp32, while every fp16 GEMM input is pre-scaled so sm75 fp16
# cannot overflow (attention out_proj 64x, fc2 256x).
K_OUT_PROJ = 64.0
K_FC2 = 256.0


def time_shift_sigma(sigma, from_shift, to_shift):
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)


def patchify_video(latent, patch_size=(1, 2, 2)):
    b, c, t_full, h_full, w_full = latent.shape
    pt, ph, pw = patch_size
    t, h, w = t_full // pt, h_full // ph, w_full // pw
    x = latent.reshape(b, c, t, pt, h, ph, w, pw)
    x = torch.einsum("nctrhpwq->nthwcrpq", x)
    return x.reshape(b * t * h * w, c * pt * ph * pw)


def unpatchify_video(rows, t, h, w, c=24, patch_size=(1, 2, 2)):
    pt, ph, pw = patch_size
    x = rows.reshape(-1, t, h, w, c, pt, ph, pw)
    x = torch.einsum("nthwcrpq->nctrhpwq", x)
    return x.reshape(-1, c, t * pt, h * ph, w * pw)


def pad_to_patch_size(x, patch_size=(1, 2, 2)):
    pt, ph, pw = patch_size
    pad_t = -x.shape[2] % pt
    pad_h = -x.shape[3] % ph
    pad_w = -x.shape[4] % pw
    if pad_t == pad_h == pad_w == 0:
        return x
    return F.pad(x, (0, pad_w, 0, pad_h, 0, pad_t), mode="replicate")


def pack_audio(latent):
    b, c, ch, t = latent.shape
    return latent[0].permute(1, 2, 0).reshape(ch * t, c)


def unpack_audio(rows, ch=2):
    t = rows.shape[0] // ch
    return rows.reshape(ch, t, rows.shape[-1]).permute(2, 0, 1).unsqueeze(0)


def _axis_from_sqrt_area(dim, patch, sqrt_area):
    ratio = dim / sqrt_area
    n = dim // patch
    return (torch.arange(n, dtype=torch.float64) * (ratio / n) + (1.0 - ratio) / 2.0) * 32.0


def mask_row_values(mask, latent_t, lat_h, lat_w):
    m = F.pad(mask, (0, lat_w - mask.shape[-1], 0, lat_h - mask.shape[-2]), mode="replicate")
    m = m.reshape(latent_t, lat_h // 2, 2, lat_w // 2, 2).amax(dim=(2, 4))
    values = m.reshape(-1)
    if bool((values >= 1.0 - 1e-3).all()):
        return None
    return values


def _frame_grid(h, w):
    area = math.sqrt(h * w)
    hh, ww = torch.meshgrid(_axis_from_sqrt_area(h, 2, area), _axis_from_sqrt_area(w, 2, area), indexing="ij")
    return torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1), _axis_from_sqrt_area(w, 2, area)


def _video_t_spans(n):
    return [FRAME_RESCALE * FRAME_PER_TOKEN[k % 5] for k in range(n)]


def _video_t_grid(n, origin):
    spans = torch.tensor(_video_t_spans(n), dtype=torch.float64)
    return float(origin) + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def _ref_t_span(blk):
    kind = blk["kind"]
    if kind == "image":
        return 1.0
    if kind == "audio":
        return float(blk["ref_audio_t"])
    if kind in ("video", "video_audio"):
        return max(float(blk["ref_audio_t"]), sum(_video_t_spans(blk["latent_t"])))
    return 0.0


def _audio_grid(cursor, t, w_low, w_high):
    g = torch.zeros(t * 2, 3, dtype=torch.float64)
    g[:, 0] = (cursor + torch.arange(t, dtype=torch.float64)).repeat(2)
    g[:t, 2] = w_low
    g[t:, 2] = w_high
    return g


def _video_grid(vt, frame, cursor):
    g = torch.empty(vt, frame.shape[0], 3, dtype=torch.float64)
    g[:, :, 0] = _video_t_grid(vt, cursor)[:, None]
    g[:, :, 1:] = frame[None]
    return g.reshape(-1, 3)


def rope_rotation_table(angles, dtype):
    half = angles.shape[-1] // 2
    ang = angles[:, :half]
    c, s = torch.cos(ang), torch.sin(ang)
    table = torch.stack([c, -s, s, c], dim=-1).reshape(1, angles.shape[0], 1, half, 2, 2)
    return table.to(dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # fp16-stored weight, fp32 residual stream: cast like ComfyUI's ops do
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)


class Linear(nn.Module):
    """Dense linear, or the INT8 ConvRot W8A8 GEMM when the checkpoint is quantized."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool,
        dtype: torch.dtype | None = None,
        init: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=dtype))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, dtype=dtype))
        else:
            self.register_parameter("bias", None)
        self.weight_scale: torch.Tensor | None = None
        self.quant: dict[str, Any] | None = None
        if init:
            nn.init.normal_(self.weight, std=0.02)
            if self.bias is not None:
                nn.init.zeros_(self.bias)

    def load_int8(self, weight: torch.Tensor, scale: torch.Tensor, quant: dict[str, Any]) -> None:
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.weight_scale = nn.Parameter(scale.float(), requires_grad=False)
        self.quant = quant

    @property
    def is_int8(self) -> bool:
        return self.quant is not None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.quant is None:
            return F.linear(x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))
        return ck.int8_linear(
            x,
            self.weight,
            self.weight_scale,
            self.bias.to(x.dtype) if self.bias is not None else None,
            out_dtype=x.dtype,
            convrot=bool(self.quant.get("convrot")),
            convrot_groupsize=int(self.quant.get("convrot_groupsize") or CONVROT_GROUPSIZE),
        )


class TimeEmbedder(nn.Module):
    def __init__(self, freq_dim, hidden, out, dtype=torch.float32) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.proj_in = Linear(freq_dim, hidden, bias=True, dtype=dtype)
        self.proj_out = Linear(hidden, out, bias=True, dtype=dtype)

    def forward(self, t):
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        args = t.to(torch.float32)[:, None] * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.proj_out(F.silu(self.proj_in(emb)))


class Attention(nn.Module):
    def __init__(self, hidden, heads, head_dim, qk_eps, dtype=None, fp16_exact: bool = False) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.qk_eps = qk_eps
        self.fp16_exact = fp16_exact
        inner = heads * head_dim
        self.qkv_proj = Linear(hidden, inner * 3, bias=False, dtype=dtype)
        self.q_norm = RMSNorm(head_dim, qk_eps, dtype=dtype)
        self.k_norm = RMSNorm(head_dim, qk_eps, dtype=dtype)
        self.out_proj = Linear(inner, hidden, bias=False, dtype=dtype)

    def forward(self, x, rope_freqs=None):
        s = x.shape[0]
        chunk = activation_chunk()
        # Only the Star7 fp16 blocks can be sliced bit-exactly: they run Sol on
        # one contiguous fp16 q/k/v set.  The fp32 token-refiner attention falls
        # back to plain SDPA on fp32 tensors, so slicing it into fp16 buffers
        # would change the bits (measured: c<=2048 made the refiner's 3387-row
        # sequence chunk while c>=4096 left it whole, and only the former diverged).
        if chunk and chunk < s and self.fp16_exact and x.dtype == torch.float16:
            return self._forward_chunked(x, rope_freqs, chunk)
        q, k, v = self.qkv_proj(x).split(self.heads * self.head_dim, dim=-1)
        if rope_freqs is not None:
            q = q.view(1, s, self.heads, self.head_dim)
            k = k.view(1, s, self.heads, self.head_dim)
            rot = rope_freqs.shape[-3] * 2
            q, k = ck.rms_rope_split_half_(
                q,
                k,
                rope_freqs,
                self.q_norm.weight.to(q.dtype),
                self.k_norm.weight.to(k.dtype),
                epsilon=self.qk_eps,
                rot_dim=rot,
            )
            q = q[0]
            k = k[0]
        else:
            q = self.q_norm(q.view(s, self.heads, self.head_dim))
            k = self.k_norm(k.view(s, self.heads, self.head_dim))

        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.view(s, self.heads, self.head_dim).transpose(0, 1).unsqueeze(0)
        out = _sdpa(q, k, v, quantized_qkv=self.qkv_proj.is_int8)
        out = out.squeeze(0).transpose(0, 1).reshape(s, self.heads * self.head_dim)
        if self.fp16_exact:
            # Star7 out_proj wrapper: scale the fp16 input down, run the int8
            # GEMM, answer in fp32 * K
            out = self.out_proj((out / K_OUT_PROJ).to(torch.float16)).to(torch.float32).mul_(K_OUT_PROJ)
            return out
        return self.out_proj(out)

    def _forward_chunked(self, x, rope_freqs, chunk: int):
        """Star7 activation-chunked attention (same math, smaller transients).

        The projection output, the RoPE input and the out_proj input are
        row-local; only Sol needs the whole sequence, so one contiguous fp16
        q/k/v set is filled a slice at a time and the chunk-sized buffers are
        released before the next slice.  Row-local INT8 GEMMs and in-place RoPE
        give the same bits as the unchunked graph.
        """
        s = x.shape[0]
        heads, dim = self.heads, self.head_dim
        inner = heads * dim
        qa = torch.empty((1, heads, s, dim), dtype=torch.float16, device=x.device)
        ka = torch.empty_like(qa)
        va = torch.empty_like(qa)
        rot = rope_freqs.shape[-3] * 2 if rope_freqs is not None else 0
        for lo in range(0, s, chunk):
            hi = min(s, lo + chunk)
            q, k, v = self.qkv_proj(x[lo:hi]).split(inner, dim=-1)
            if rope_freqs is not None:
                q = q.view(1, hi - lo, heads, dim)
                k = k.view(1, hi - lo, heads, dim)
                freqs = rope_freqs[:, lo:hi]
                if not freqs.is_contiguous():
                    freqs = freqs.contiguous()
                q, k = ck.rms_rope_split_half_(
                    q,
                    k,
                    freqs,
                    self.q_norm.weight.to(q.dtype),
                    self.k_norm.weight.to(k.dtype),
                    epsilon=self.qk_eps,
                    rot_dim=rot,
                )
                q, k = q[0], k[0]
            else:
                q = self.q_norm(q.view(hi - lo, heads, dim))
                k = self.k_norm(k.view(hi - lo, heads, dim))
            qa[0, :, lo:hi] = q.transpose(0, 1)
            ka[0, :, lo:hi] = k.transpose(0, 1)
            va[0, :, lo:hi] = v.view(hi - lo, heads, dim).transpose(0, 1)
        out = _sdpa(qa, ka, va, quantized_qkv=self.qkv_proj.is_int8)
        out = out.squeeze(0).transpose(0, 1).reshape(s, inner)
        hidden = self.out_proj.out_features
        res = torch.empty((s, hidden), dtype=torch.float32, device=x.device)
        for lo in range(0, s, chunk):
            hi = min(s, lo + chunk)
            res[lo:hi] = self.out_proj(
                (out[lo:hi] / K_OUT_PROJ).to(torch.float16)).to(torch.float32).mul_(K_OUT_PROJ)
        return res


# Below this length the int8 quantizer costs more than the int8 GEMM saves.
# Measured on the T10 against fp16 SDPA: 1.05k tokens 0.44x, 8.2k 3.1x, 25.5k 3.5x.
INT8_ATTENTION_MIN_SEQ = 2048

# Audio-token range of the packed sequence while the main DiT blocks run. Sol
# keeps those key blocks exact, matching the production H3 star7 graph. The
# range belongs to the forward in flight, and replicas forward concurrently on
# their own executor threads, so it is thread-local, not process-global.
_SOL_STATE = threading.local()
_SOL_LOGGED: set[tuple[int, int]] = set()
SOL_MIN_SEQ = 64


def _sol_sink() -> tuple[int, int] | None:
    return getattr(_SOL_STATE, "sink", None)


def _set_sol_sink(sink: tuple[int, int] | None) -> None:
    _SOL_STATE.sink = sink


# Star7 activation chunks: the QKV projection, RoPE and out_proj input are
# row-local, so they can run a slice of tokens at a time; Sol still receives
# one contiguous fp16 q/k/v set for the whole sequence.  0 keeps the unchunked
# graph.  The window solve picks the value per forward on the forwarding
# thread, which is why it is thread-local (replicas forward concurrently).
_CHUNK_STATE = threading.local()


def set_activation_chunk(rows: int | None) -> None:
    _CHUNK_STATE.rows = max(0, int(rows or 0))


def activation_chunk() -> int:
    return int(getattr(_CHUNK_STATE, "rows", 0) or 0)


def set_attention_backend(name: str | None) -> None:
    """Select the per-request attention backend on this thread.

    ``""`` keeps the production ladder (Sol when eligible, else Comfy Kitchen
    int8, else SDPA); ``"existing"`` skips every kernel; ``"comfy_kitchen_int8"``
    forces the int8 path and ``"sol_sm75_all_int8"`` the vendored Sol kernel
    (both fall back to SDPA where the kernel cannot run). Thread-local because
    replicas forward concurrently on their own executor threads.
    """
    _SOL_STATE.backend = name or ""


def attention_backend() -> str:
    return getattr(_SOL_STATE, "backend", "") or ""


def _plain_sdpa(q, k, v):
    if (q.device.type == "cuda" and q.dtype == torch.bfloat16
            and torch.cuda.get_device_capability(q.device)[0] < 8):
        return F.scaled_dot_product_attention(q.half(), k.half(), v.half()).to(torch.bfloat16)
    return F.scaled_dot_product_attention(q, k, v)


def _log_sol_shape(q, sink) -> None:
    key = (q.shape[-2], q.shape[1])
    if key in _SOL_LOGGED:
        return
    _SOL_LOGGED.add(key)
    logging.getLogger("h3svc.dit").info(
        "Sol all-int8 attention: L=%d heads=%d head_dim=%d audio_sink=%d..%d",
        key[0], key[1], q.shape[-1], sink[0], sink[0] + sink[1],
    )


def _sol_eligible(q, k, v, quantized_qkv: bool) -> bool:
    return (
        quantized_qkv
        and _sol_sink() is not None
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.device.type == "cuda"
        and q.shape[-1] == sol_sm75.HEAD_DIM
        and q.shape == k.shape
        and q.shape == v.shape
        and q.shape[-2] >= SOL_MIN_SEQ
    )


def _sdpa(q, k, v, *, quantized_qkv: bool):
    # Sol Q64/K64 all-int8 is what the production star7 graph runs: selected key
    # blocks exact, the rest through per-block centroids, one FP32 online
    # softmax. Production activations are fp16; bf16 is kept for sm80+ hosts.
    backend = attention_backend()
    if backend == "existing" or q.device.type != "cuda" \
            or q.dtype not in (torch.float16, torch.bfloat16):
        return _plain_sdpa(q, k, v)
    if backend == "comfy_kitchen_int8":
        if quantized_qkv and ck.int8_attention_is_available(q.device):
            return ck.int8_attention(q, k, v)
        return _plain_sdpa(q, k, v)
    sink = _sol_sink()
    if sink is not None and _sol_eligible(q, k, v, quantized_qkv) and sol_sm75.available()[0]:
        start, tokens = sink
        _log_sol_shape(q, sink)
        out = sol_sm75.run(
            q.half().contiguous(), k.half().contiguous(), v.half().contiguous(),
            tau=sol_sm75.DEFAULT_TAU, sink_start=start, sink_tokens=tokens,
        )
        return out.to(q.dtype)
    if (quantized_qkv and q.shape[-2] >= INT8_ATTENTION_MIN_SEQ
            and ck.int8_attention_is_available(q.device)):
        return ck.int8_attention(q, k, v)
    return _plain_sdpa(q, k, v)


def _swiglu(x):
    gate, up = x.chunk(2, dim=-1)
    return F.silu(gate) * up


# The fp16-exact SwiGLU keeps three fp32 [rows, ffn] temporaries alive at once;
# at the 209-frame second pass (~65k packed tokens) that is ~11 GB on top of the
# fp16 fc1 output, which does not fit a 16 GB card. Both int8 GEMMs quantize per
# row and the SwiGLU math is row-local, so rows can be processed in blocks with
# bit-identical results.
MLP_CHUNK_ROWS = 8192


class MLP(nn.Module):
    def __init__(self, hidden, ffn, dtype=None, fp16_exact: bool = False) -> None:
        super().__init__()
        self.fc1 = Linear(hidden, ffn * 2, bias=False, dtype=dtype)
        self.fc2 = Linear(ffn, hidden, bias=False, dtype=dtype)
        self.fp16_exact = fp16_exact

    def forward(self, x):
        if not self.fp16_exact or x.dtype != torch.float16:
            return self.fc2(_swiglu(self.fc1(x)))
        rows = x.shape[0]
        chunk = min(MLP_CHUNK_ROWS, activation_chunk() or MLP_CHUNK_ROWS)
        if rows <= chunk:
            return self._forward_fp16(x)
        out = torch.empty(rows, self.fc2.out_features, dtype=torch.float32, device=x.device)
        for start in range(0, rows, chunk):
            out[start:start + chunk] = self._forward_fp16(x[start:start + chunk])
        return out

    def _forward_fp16(self, x):
        # Star7 MLP wrapper: SwiGLU stays fp32, fc2 input is scaled by 1/256 so
        # the fp16 GEMM cannot overflow; the result comes back in fp32.
        gate, up = self.fc1(x).chunk(2, dim=-1)
        activated = F.silu(gate.to(torch.float32)).mul_(up.to(torch.float32))
        return self.fc2((activated / K_FC2).to(torch.float16)).to(torch.float32).mul_(K_FC2)


class AdalnProj(nn.Module):
    def __init__(self, t_dim, hidden, expand, modalities, apply_silu=True, dtype=None) -> None:
        super().__init__()
        self.expand = expand
        self.modalities = modalities
        self.hidden = hidden
        self.apply_silu = apply_silu
        self.linear = Linear(t_dim, expand * hidden * modalities, bias=True, dtype=dtype)

    def forward(self, t_emb):
        x = self.linear(F.silu(t_emb) if self.apply_silu else t_emb)
        x = x.view(x.shape[0] * self.modalities, self.expand * self.hidden)
        return x.chunk(self.expand, dim=-1)


class LowRankAdalnProj(nn.Module):
    """``linear_2(linear_1(silu(t_emb)))``: the H3-Tiny pruned modulation.

    Same output layout as :class:`AdalnProj`; only the projection is factored
    through a rank bottleneck (8 for the 17B students).
    """

    def __init__(self, t_dim, hidden, expand, modalities, rank, apply_silu=True, dtype=None) -> None:
        super().__init__()
        self.expand = expand
        self.modalities = modalities
        self.hidden = hidden
        self.apply_silu = apply_silu
        self.linear_1 = Linear(t_dim, int(rank), bias=True, dtype=dtype)
        self.linear_2 = Linear(int(rank), expand * hidden * modalities, bias=True, dtype=dtype)

    def forward(self, t_emb):
        x = self.linear_2(self.linear_1(F.silu(t_emb) if self.apply_silu else t_emb))
        x = x.view(x.shape[0] * self.modalities, self.expand * self.hidden)
        return x.chunk(self.expand, dim=-1)


def _mod_row(vecs, row, dtype):
    return vecs[row].to(dtype)


def _mod_scale_shift(h, shift, scale, segments):
    for a, b, row in segments:
        h[a:b].mul_(1.0 + _mod_row(scale, row, h.dtype)).add_(_mod_row(shift, row, h.dtype))
    return h


def _mod_gate(x, gate, other, segments):
    for a, b, row in segments:
        x[a:b].addcmul_(other[a:b], _mod_row(gate, row, x.dtype))
    return x


class RefinerBlock(nn.Module):
    def __init__(self, hidden, heads, head_dim, ffn, eps, qk_eps, dtype=None) -> None:
        super().__init__()
        self.norm1 = RMSNorm(hidden, eps, dtype=dtype)
        self.norm2 = RMSNorm(hidden, eps, dtype=dtype)
        self.attn = Attention(hidden, heads, head_dim, qk_eps, dtype=dtype)
        self.mlp = MLP(hidden, ffn, dtype=dtype)

    def forward(self, x):
        x = self.attn(self.norm1(x)).add_(x)
        return self.mlp(self.norm2(x)).add_(x)


class TokenRefiner(nn.Module):
    def __init__(self, num_layers, hidden, heads, head_dim, ffn, eps, qk_eps, final_eps, dtype=None) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([RefinerBlock(hidden, heads, head_dim, ffn, eps, qk_eps, dtype=dtype) for _ in range(num_layers)])
        self.final_norm = RMSNorm(hidden, final_eps, dtype=dtype)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.final_norm(x)


class DiTBlock(nn.Module):
    def __init__(self, hidden, heads, head_dim, ffn, t_dim, eps, qk_eps,
                 apply_silu=True, adaln_dtype=None, dtype=None, fp16_exact=False,
                 adaln_rank: int = 0) -> None:
        super().__init__()
        self.norm1 = RMSNorm(hidden, eps, dtype=dtype)
        self.norm2 = RMSNorm(hidden, eps, dtype=dtype)
        self.attn = Attention(hidden, heads, head_dim, qk_eps, dtype=dtype, fp16_exact=fp16_exact)
        self.mlp = MLP(hidden, ffn, dtype=dtype, fp16_exact=fp16_exact)
        if adaln_rank:
            self.adaln_proj = LowRankAdalnProj(t_dim, hidden, 6, 3, adaln_rank,
                                               apply_silu=apply_silu, dtype=adaln_dtype)
        else:
            self.adaln_proj = AdalnProj(t_dim, hidden, 6, 3, apply_silu=apply_silu, dtype=adaln_dtype)
        self.fp16_exact = fp16_exact

    def forward(self, x, t_emb, mod_segments, rope_freqs):
        if self.fp16_exact and x.dtype != torch.float32:
            x = x.to(torch.float32)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
        if self.fp16_exact:
            # Star7 block wrapper: the residual carrier stays fp32, each branch
            # enters its fp16 GEMM path and returns to fp32 before the gate.
            h = _mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments).to(torch.float16)
            x = _mod_gate(x, gate_msa, self.attn(h, rope_freqs=rope_freqs).to(torch.float32), mod_segments)
            h = _mod_scale_shift(self.norm2(x), shift_mlp, scale_mlp, mod_segments).to(torch.float16)
            return _mod_gate(x, gate_mlp, self.mlp(h).to(torch.float32), mod_segments)
        h = _mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments)
        x = _mod_gate(x, gate_msa, self.attn(h, rope_freqs=rope_freqs), mod_segments)
        h = _mod_scale_shift(self.norm2(x), shift_mlp, scale_mlp, mod_segments)
        return _mod_gate(x, gate_mlp, self.mlp(h), mod_segments)


# Star7's final-layer tile (nodes.py: "final layer has no user knob", hard-coded
# 4096).  Must match for a byte-identical head GEMM.
FINAL_CHUNK_TOKENS = 4096


class FinalLayer(nn.Module):
    def __init__(self, hidden, t_dim, video_dim, audio_dim, eps, apply_silu=True, adaln_dtype=None, dtype=None) -> None:
        super().__init__()
        self.video_dim = video_dim
        self.norm = RMSNorm(hidden, eps, dtype=dtype)
        self.adaln_proj = AdalnProj(t_dim, hidden, 2, 1, apply_silu=apply_silu, dtype=adaln_dtype)
        self.video_out = Linear(hidden, video_dim, bias=True, dtype=torch.float32)
        self.audio_out = Linear(hidden, audio_dim, bias=True, dtype=torch.float32)

    def _head(self, head, x, seg, shift, scale):
        # The director's Star7 final layer tiles the head GEMM at 4096 rows.  A
        # full-M fp32 GEMM and the M-tiled one pick different cuBLAS kernels on
        # sm75 and differ in the low bits on ~95% of elements, so the tiling has
        # to be reproduced to stay byte-identical.
        a, b, row = seg
        total = b - a
        if total <= FINAL_CHUNK_TOKENS:
            y = (self.norm(x[a:b]) * (1.0 + _mod_row(scale, row, scale.dtype))
                 + _mod_row(shift, row, shift.dtype)).to(torch.float32)
            return head(y)
        out = None
        start = a
        while start < b:
            end = min(start + FINAL_CHUNK_TOKENS, b)
            r = row
            if torch.is_tensor(row) and row.dim() > 0 and int(row.numel()) == total:
                r = row[start - a:end - a]
            y = (self.norm(x[start:end]) * (1.0 + _mod_row(scale, r, scale.dtype))
                 + _mod_row(shift, r, shift.dtype)).to(torch.float32)
            o = head(y)
            if out is None:
                out = torch.empty((total,) + tuple(o.shape[1:]), dtype=o.dtype, device=o.device)
            out[start - a:end - a].copy_(o)
            start = end
        return out

    def forward(self, x, t_emb, video_seg, audio_seg):
        shift, scale = self.adaln_proj(t_emb)
        return (self._head(self.video_out, x, video_seg, shift, scale),
                self._head(self.audio_out, x, audio_seg, shift, scale))


class PackedLayout:
    """Static packed-sequence structure for one shape/conditioning signature."""

    def __init__(self, text_len, latent_t, latent_h, latent_w, audio_t, keyframes=None, refs=None):
        frame, w_grid = _frame_grid(latent_h, latent_w)
        frame_rows = frame.shape[0]

        segments = [("text", text_len)]
        g = torch.zeros(text_len, 3, dtype=torch.float64)
        g[:, 0] = torch.arange(text_len, dtype=torch.float64)
        pos = [g]

        img_pos, img_update = [], []
        audio_pos, audio_update = [], []
        row = text_len

        target_audio_w = (float(w_grid[0]), float(w_grid[-1]))
        cursor = float(text_len)
        for blk in refs or ():
            cursor += _ref_t_span(blk)
        origin = cursor  # where the target clip starts, after every reference span

        if keyframes:
            for kf in keyframes:
                cond_t = cursor + FRAME_RESCALE * kf["resolved_frame_index"]
                video_latent = kf.get("latent")
                if video_latent is not None:
                    vt = video_latent.shape[2]
                    n = vt * frame_rows
                    segments.append(("cond", n))
                    pos.append(_video_grid(vt, frame, cond_t))
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                audio_latent = kf.get("audio_latent")
                if audio_latent is not None:
                    rt = audio_latent.shape[-1]
                    segments.append(("cond_audio", rt * 2))
                    pos.append(_audio_grid(cond_t, rt, *target_audio_w))
                    audio_pos.append(torch.arange(row, row + rt * 2))
                    audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                    row += rt * 2

        if refs:
            cursor = float(text_len)
            for blk in refs:
                kind = blk["kind"]
                if kind == "image":
                    r_frame, _ = _frame_grid(blk["latent_h"], blk["latent_w"])
                    n = r_frame.shape[0]
                    g = torch.empty(n, 3, dtype=torch.float64)
                    g[:, 0] = cursor
                    g[:, 1:] = r_frame
                    segments.append(("ref_img", n))
                    pos.append(g)
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                    cursor += 1.0
                elif kind == "audio":
                    rt = blk["ref_audio_t"]
                    if rt > 0:
                        # guide-mode context audio ends with the video pin;
                        # the director's layout patch moves the slot there
                        end_frame = blk.get("end_frame")
                        start = cursor
                        if end_frame is not None:
                            start = origin + FRAME_RESCALE * float(end_frame) - float(rt)
                        segments.append(("ref_audio", rt * 2))
                        pos.append(_audio_grid(start, rt, *target_audio_w))
                        audio_pos.append(torch.arange(row, row + rt * 2))
                        audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                        row += rt * 2
                    cursor += float(rt)
                elif kind in ("video", "video_audio"):
                    rt = blk["ref_audio_t"]
                    vt = blk["latent_t"]
                    r_frame, r_w_grid = _frame_grid(blk["latent_h"], blk["latent_w"])
                    if rt > 0:
                        segments.append(("ref_audio", rt * 2))
                        pos.append(_audio_grid(cursor, rt, float(r_w_grid[0]), float(r_w_grid[-1])))
                        audio_pos.append(torch.arange(row, row + rt * 2))
                        audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                        row += rt * 2
                    n = vt * r_frame.shape[0]
                    segments.append(("ref_img", n))
                    pos.append(_video_grid(vt, r_frame, cursor))
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                    cursor += max(float(rt), sum(_video_t_spans(vt)))

        segments.append(("audio", audio_t * 2))
        pos.append(_audio_grid(cursor, audio_t, *target_audio_w))
        audio_pos.append(torch.arange(row, row + audio_t * 2))
        audio_update.append(torch.ones(audio_t * 2, dtype=torch.bool))
        row += audio_t * 2

        n_video = latent_t * frame_rows
        segments.append(("video", n_video))
        pos.append(_video_grid(latent_t, frame, cursor))
        img_pos.append(torch.arange(row, row + n_video))
        img_update.append(torch.ones(n_video, dtype=torch.bool))
        row += n_video

        self.seq_len = row
        self.position_ids = torch.cat(pos)
        self.img_pos = torch.cat(img_pos)
        self.img_update = torch.cat(img_update)
        self.audio_pos = torch.cat(audio_pos)
        self.audio_update = torch.cat(audio_update)
        self.signature = (text_len, latent_t, latent_h, latent_w, audio_t)

        seg_abs = []
        off = 0
        for kind, n in segments:
            seg_abs.append((off, off + n, kind))
            off += n
        self.segments = seg_abs


class MiniMaxH3Model(nn.Module):
    def __init__(
        self,
        hidden_size=5376,
        num_layers=50,
        token_refiner_num_layers=2,
        num_attention_heads=56,
        attention_head_dim=128,
        ffn_hidden_size=14336,
        latents_dim=24,
        audio_latents_dim=32,
        patch_size=(1, 2, 2),
        text_dim=5120,
        timestep_input_dim=256,
        time_embed_hidden_size=5376,
        time_embed_dim=2688,
        rope_inv_freq_len=16,
        norm_eps=1e-5,
        qk_norm_eps=1e-5,
        final_norm_eps=1e-5,
        sigma_shift_video=12.0,
        sigma_shift_audio=3.0,
        adaln_curve_grid=None,
        adaln_rank: int = 0,
        interval_time_embedding: bool = False,
        dtype=None,
    ) -> None:
        super().__init__()
        self.dtype = dtype
        # Star7 policy: fp16 compute keeps the packed residual carrier in fp32
        # and scales the overflow-prone GEMM inputs; bf16 (sm80+) does not.
        self.fp16_exact = dtype == torch.float16
        self.hidden_size = hidden_size
        self.patch_size = tuple(patch_size)
        self.latents_dim = latents_dim
        self.audio_latents_dim = audio_latents_dim
        self.sigma_shift_video = sigma_shift_video
        self.sigma_shift_audio = sigma_shift_audio
        self.use_adaln_curves = adaln_curve_grid is not None
        self.adaln_rank = int(adaln_rank or 0)
        self.interval_time_embedding = bool(interval_time_embedding)
        if self.use_adaln_curves and (self.adaln_rank or self.interval_time_embedding):
            raise ValueError("AdaLN curves and the low-rank / interval form are exclusive")
        curve = {"apply_silu": not self.use_adaln_curves, "adaln_dtype": torch.float32 if self.use_adaln_curves else dtype}
        video_patch_dim = latents_dim * self.patch_size[0] * self.patch_size[1] * self.patch_size[2]

        self.video_patch_proj = Linear(video_patch_dim, hidden_size, bias=True, dtype=torch.float32)
        self.audio_patch_proj = Linear(audio_latents_dim, hidden_size, bias=True, dtype=torch.float32)
        self.condition_proj = Linear(text_dim, hidden_size, bias=True, dtype=dtype)
        if self.use_adaln_curves:
            self.register_buffer("adaln_t_table", torch.zeros(adaln_curve_grid, time_embed_dim, dtype=torch.float32))
        else:
            self.time_embedder = TimeEmbedder(timestep_input_dim, time_embed_hidden_size, time_embed_dim)
            if self.interval_time_embedding:
                # few-step students embed the step's endpoint too:
                # emb(t) + emb_r(r - t), r = the sampler's next sigma
                self.r_time_embedder = TimeEmbedder(timestep_input_dim, time_embed_hidden_size, time_embed_dim)
        self.rope = nn.Module()
        self.rope.register_buffer("inv_freq", torch.zeros(rope_inv_freq_len, dtype=torch.float32))
        self.token_refiner = TokenRefiner(
            token_refiner_num_layers, hidden_size, num_attention_heads, attention_head_dim, ffn_hidden_size,
            norm_eps, qk_norm_eps, final_norm_eps, dtype=dtype,
        )
        self.blocks = nn.ModuleList(
            [
                DiTBlock(hidden_size, num_attention_heads, attention_head_dim, ffn_hidden_size,
                         time_embed_dim, norm_eps, qk_norm_eps, dtype=dtype, fp16_exact=self.fp16_exact,
                         adaln_rank=self.adaln_rank, **curve)
                for _ in range(num_layers)
            ]
        )
        self.final_layer = FinalLayer(hidden_size, time_embed_dim, video_patch_dim, audio_latents_dim, final_norm_eps,
                                      dtype=dtype, **curve)

    def rope_freqs(self, position_ids, device):
        pos = position_ids.to(torch.float32).to(device)
        inv = self.rope.inv_freq.to(device)
        per_axis = pos.unsqueeze(-1) * inv.view(1, 1, -1)
        t_f, h_f, w_f = per_axis.unbind(dim=1)
        half = torch.cat((t_f, h_f, w_f), dim=-1)
        return torch.cat((half, half), dim=-1)

    def _cond_video_rows(self, payload, device):
        rows = []
        aug = payload.get("visual_cond_noise_aug", VISUAL_COND_TIMESTEP)
        seed = int(payload.get("seed", 0))
        for z in payload.get("cond_video_latents", []):
            r = patchify_video(z.to(torch.float32), self.patch_size)
            if aug < 1.0:
                gen = torch.Generator("cpu").manual_seed(seed)
                noise = torch.randn(r.shape, generator=gen, dtype=torch.float32)
                r = aug * r + (1.0 - aug) * noise.to(r.device)
            rows.append(r.to(device))
        return torch.cat(rows, dim=0) if rows else None

    def _cond_audio_rows(self, payload, device):
        rows = []
        aug = payload.get("audio_cond_noise_aug", AUDIO_COND_TIMESTEP)
        seed = int(payload.get("seed", 0)) + 1
        for z in payload.get("cond_audio_latents", []):
            r = pack_audio(z.to(torch.float32))
            if aug < 1.0:
                gen = torch.Generator("cpu").manual_seed(seed)
                noise = torch.randn(r.shape, generator=gen, dtype=torch.float32)
                r = aug * r + (1.0 - aug) * noise.to(r.device)
            rows.append(r.to(device))
        return torch.cat(rows, dim=0) if rows else None

    def _embed_and_pack(self, video_x, audio_x, context, layout, payload):
        device = video_x.device
        # ComfyUI builds the packed carrier at ``context.dtype`` (fp16 at the
        # DiT boundary); the Star7 patch only keeps an fp32 carrier *inside*
        # block 0, whose forward upcasts its input.
        dtype = self.dtype or context.dtype
        img_update = layout.img_update.to(device)
        audio_update = layout.audio_update.to(device)
        video_rows = patchify_video(video_x.to(torch.float32), self.patch_size)
        audio_rows = pack_audio(audio_x.to(torch.float32))
        cond_video_rows = self._cond_video_rows(payload, device)
        cond_audio_rows = self._cond_audio_rows(payload, device)

        all_video_rows = video_rows
        if cond_video_rows is not None:
            all_video_rows = torch.empty(img_update.shape[0], video_rows.shape[1], dtype=torch.float32, device=device)
            all_video_rows[~img_update] = cond_video_rows
            all_video_rows[img_update] = video_rows
        all_audio_rows = audio_rows
        if cond_audio_rows is not None:
            all_audio_rows = torch.empty(audio_update.shape[0], audio_rows.shape[1], dtype=torch.float32, device=device)
            all_audio_rows[~audio_update] = cond_audio_rows
            all_audio_rows[audio_update] = audio_rows

        video_embed = self.video_patch_proj(all_video_rows).to(dtype)
        audio_embed = self.audio_patch_proj(all_audio_rows).to(dtype)
        text_states = context[0] if context.dim() == 3 else context
        text_states = text_states.float()
        if _probe.enabled():
            _probe.mark("PRE in", _probe.fp("cond", context))
        if text_states.shape[-1] != self.hidden_size:
            # ComfyUI's MiniMaxH3.extra_conds preprocesses the text embeds at the
            # inference dtype and the Star7 patch then casts the condition_proj
            # input to fp32: the raw tower states reach ~7.4e4, beyond fp16's
            # 65504 range. The refiner runs fp32 activations on fp16 weights.
            text_states = self.token_refiner(self.condition_proj(text_states))
        text_states = text_states.to(dtype)
        if _probe.enabled():
            _probe.mark("PRE out", _probe.fp("ctx", text_states))

        h = torch.empty(layout.seq_len, self.hidden_size, dtype=dtype, device=device)
        voff = aoff = 0
        for a, b, kind in layout.segments:
            n = b - a
            if kind == "text":
                h[a:b] = text_states
            elif kind in ("cond", "ref_img", "video"):
                h[a:b] = video_embed[voff:voff + n]
                voff += n
            else:
                h[a:b] = audio_embed[aoff:aoff + n]
                aoff += n
        return h

    def forward(
        self,
        video_x,
        audio_x,
        sigma,
        context,
        payload=None,
        denoise_mask=None,
        audio_denoise_mask=None,
        block_hook=None,
    ):
        """Return (video_velocity, audio_velocity), each in its stream's native units.

        ``block_hook(i, block)`` runs before block ``i`` executes; the offload
        runtime uses it to materialize weights just in time.
        """
        payload = dict(payload or {})
        if _BLOCK_PROBE:
            _BLOCK_FWD[0] += 1
        compute_dtype = self.dtype or context.dtype
        if self.fp16_exact:
            # ComfyUI's model_base casts the latents and the conditioning to the
            # compute dtype before the DiT; that fp16 round-trip is part of the
            # reference numerics (the packed carrier, the rope table and the
            # returned velocities all live at fp16 there).
            video_x = video_x.to(torch.float16)
            audio_x = audio_x.to(torch.float16)
            context = context.to(torch.float16)
        orig_t, orig_h, orig_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
        video_x = pad_to_patch_size(video_x, self.patch_size)
        if video_x.shape[0] != 1:
            raise ValueError("MiniMax H3 supports batch size 1")
        device = video_x.device

        latent_t, lat_h, lat_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
        audio_t = audio_x.shape[-1]
        text_len = context.shape[0] if context.dim() == 2 else context.shape[1]
        layout = payload.get("layout")
        if layout is None or layout.signature != (text_len, latent_t, lat_h, lat_w, audio_t):
            layout = PackedLayout(text_len, latent_t, lat_h, lat_w, audio_t,
                                 keyframes=payload.get("keyframes"), refs=payload.get("refs"))
            payload["layout"] = layout
        if _probe.enabled():
            _probe.mark("IN", "%s | %s | %s | pay=sig%s refs=%s keyframes=%s | dm=%s adm=%s"
                        % (_probe.fp("x", (video_x, audio_x)), _probe.fp("t", sigma),
                           _probe.fp("ctx", context), layout.signature,
                           len(payload.get("refs") or ()), len(payload.get("keyframes") or ()),
                           _probe.fp("dm", denoise_mask), _probe.fp("adm", audio_denoise_mask)))

        shift_v = float(payload.get("sigma_shift_video", self.sigma_shift_video))
        shift_a = float(payload.get("sigma_shift_audio", self.sigma_shift_audio))
        sigma_v = torch.as_tensor(sigma, dtype=torch.float32).flatten()[0].clamp(min=1e-6)
        t_v = float(1.0 - sigma_v)
        t_a = float(1.0 - time_shift_sigma(sigma_v, shift_v, shift_a))
        # Few-step students predict the mean velocity over [t, r], r = the
        # sampler's next sigma: their time embedding carries emb_r(r - t).
        # Rows that are not the running streams (pinned cond rows, mask levels)
        # have no endpoint, i.e. r = t and emb_r(0), exactly like the node.
        interval_r = None
        if self.interval_time_embedding:
            next_sigma = payload.get("next_sigma")
            if next_sigma is None:
                interval_r = (t_v, t_a)
            else:
                sigma_next = torch.as_tensor(float(next_sigma), dtype=torch.float32)
                r_v = float(1.0 - sigma_next)
                r_a = float(1.0 - time_shift_sigma(sigma_next, shift_v, shift_a))
                interval_r = (r_v, r_a)
                if t_a == t_v and r_a != r_v:
                    # at sigma = 1 both streams sit at t = 0 with different
                    # endpoints; nudge audio so it gets its own embedding row
                    t_a = float(1.0 - (time_shift_sigma(sigma_v, shift_v, shift_a) - 1e-6))

        vis_aug = float(payload.get("visual_cond_noise_aug", VISUAL_COND_TIMESTEP))
        aud_aug = float(payload.get("audio_cond_noise_aug", AUDIO_COND_TIMESTEP))
        seg_t = {"text": t_v, "video": t_v, "audio": t_a,
                 "cond": max(t_v, vis_aug), "ref_img": max(t_v, vis_aug),
                 "cond_audio": max(t_a, aud_aug), "ref_audio": max(t_a, aud_aug)}

        t_pin_v = max(t_v, VISUAL_COND_TIMESTEP)
        t_pin_a = max(t_a, AUDIO_COND_TIMESTEP)
        video_rows_t = None
        audio_rows_t = None
        if denoise_mask is not None:
            m = mask_row_values(denoise_mask[0, 0].to(torch.float32), latent_t, lat_h, lat_w)
            if m is not None:
                rows_t = (1.0 - m * sigma_v.to(m.device)).clamp(max=t_pin_v)
                if rows_t.unique().numel() == 1:
                    seg_t["video"] = float(rows_t[0])
                else:
                    video_rows_t = rows_t
        if audio_denoise_mask is not None:
            m = audio_denoise_mask[0, 0].to(torch.float32).reshape(-1)
            if not bool((m >= 1.0 - 1e-3).all()):
                sigma_a = 1.0 - t_a
                rows_t = (1.0 - m * sigma_a).clamp(max=t_pin_a)
                if rows_t.unique().numel() == 1:
                    seg_t["audio"] = float(rows_t[0])
                else:
                    # the mask is per audio tick; the packed audio segment is
                    # channel-major with two rows per tick
                    audio_rows_t = rows_t.repeat(2)

        unique_t = sorted({t_v, t_a} | {seg_t[k] for _, _, k in layout.segments}
                          | (set(video_rows_t.unique().tolist()) if video_rows_t is not None else set())
                          | (set(audio_rows_t.unique().tolist()) if audio_rows_t is not None else set()))
        t_row = {t: i for i, t in enumerate(unique_t)}
        seg_tag = {"text": 1, "video": 0, "audio": 2, "cond": 0, "ref_img": 0, "cond_audio": 2, "ref_audio": 2}

        def rows_to_mod_index(rows_t, tag):
            levels = rows_t.unique()
            base = torch.tensor([t_row[v] * 3 + tag for v in levels.tolist()], dtype=torch.long, device=rows_t.device)
            return base[torch.searchsorted(levels, rows_t)]

        text_tags = payload.get("text_token_tags")
        mod_segments = []
        for a, b, kind in layout.segments:
            row_base = t_row[seg_t[kind]] * 3
            if kind == "text" and text_tags is not None:
                tags = text_tags.view(-1).tolist()
                run_start = 0
                for i in range(1, b - a + 1):
                    if i == b - a or tags[i] != tags[run_start]:
                        mod_segments.append((a + run_start, a + i, row_base + int(tags[run_start])))
                        run_start = i
            elif kind == "video" and video_rows_t is not None:
                mod_segments.append((a, b, rows_to_mod_index(video_rows_t, seg_tag[kind])))
            elif kind == "audio" and audio_rows_t is not None:
                mod_segments.append((a, b, rows_to_mod_index(audio_rows_t, seg_tag[kind])))
            else:
                mod_segments.append((a, b, row_base + seg_tag[kind]))

        h = self._embed_and_pack(video_x, audio_x, context, layout, payload)
        if _probe.enabled():
            _probe.mark("RB in", "%s | t_emb=%s | mod_seg0=%s segs=%d"
                        % (_probe.fp("h", h), unique_t,
                           mod_segments[0] if mod_segments else None, len(mod_segments)))

        t_vals = torch.tensor(unique_t, dtype=torch.float32, device=device)
        if self.use_adaln_curves:
            table = self.adaln_t_table.to(device)
            pos = t_vals.clamp(0.0, 1.0) * (table.shape[0] - 1)
            i0 = pos.floor().long().clamp(max=table.shape[0] - 2)
            t_emb = torch.lerp(table[i0], table[i0 + 1], (pos - i0).unsqueeze(1))
        else:
            # ComfyUI casts the time embed to ``context.dtype``.
            t_emb = self.time_embedder(t_vals)
            if interval_r is not None:
                r_v, r_a = interval_r
                endpoints = {t_v: r_v, t_a: r_a}
                r_vals = torch.tensor([endpoints.get(value, value) for value in unique_t],
                                      dtype=torch.float32, device=device)
                t_emb = t_emb + self.r_time_embedder(r_vals - t_vals)
            t_emb = t_emb.to(compute_dtype)

        if _BLOCK_PROBE:
            import struct as _struct
            _sb = _struct.unpack("<I", _struct.pack("<f", float(sigma_v)))[0]
            _te = t_emb.detach().float()
            _s = float(torch.sum(_te, dtype=torch.float64))
            print(f"[temb] fwd={_BLOCK_FWD[0]} sigma={float(sigma_v)!r} sbits=0x{_sb:08x} "
                  f"unique_t={unique_t!r} shape={tuple(t_emb.shape)} sum={_s:.6f} "
                  f"absmax={float(_te.abs().max()):.6f} mean={float(_te.mean()):.6f} "
                  f"std={float(_te.std()):.6f} mod_segs={mod_segments!r}", flush=True)
        rope_freqs = rope_rotation_table(self.rope_freqs(layout.position_ids, device), compute_dtype)
        aa, ab, _ = next(s for s in layout.segments if s[2] == "audio")
        _set_sol_sink((aa, ab - aa))
        try:
            for i, block in enumerate(self.blocks):
                if block_hook is not None:
                    block_hook(i, block)
                h = block(h, t_emb, mod_segments, rope_freqs)
                if _BLOCK_PROBE:
                    _s = float(torch.sum(h.detach().float(), dtype=torch.float64))
                    print(f"[blk] fwd={_BLOCK_FWD[0]} i={i} dtype={h.dtype} sum={_s:.6f}", flush=True)
        finally:
            _set_sol_sink(None)
        if _probe.enabled():
            _probe.mark("RB out", _probe.fp("h'", h))

        va, vb, _ = next(s for s in layout.segments if s[2] == "video")
        if video_rows_t is not None:
            video_seg = (va, vb, rows_to_mod_index(video_rows_t, 0) // 3)
        else:
            video_seg = (va, vb, t_row[seg_t["video"]])
        if audio_rows_t is not None:
            audio_seg = (aa, ab, rows_to_mod_index(audio_rows_t, 0) // 3)
        else:
            audio_seg = (aa, ab, t_row[seg_t["audio"]])
        v, a = self.final_layer(h, t_emb, video_seg, audio_seg)

        video_out = unpatchify_video(v, latent_t, lat_h // 2, lat_w // 2, self.latents_dim, self.patch_size)
        video_out = video_out[:, :, :orig_t, :orig_h, :orig_w]
        audio_out = unpack_audio(a)
        video_out = -video_out.to(video_x.dtype)
        audio_out = -audio_out.to(audio_x.dtype)
        if _probe.enabled():
            _probe.mark("OUT", _probe.fp("y", (video_out, audio_out)))
        # Pinned rows predict at mask*sigma, so their velocity is zeroed here --
        # before the sampler's audio_scale conversion, exactly like ComfyUI's
        # MiniMaxH3.forward (model.py:638-641).
        if denoise_mask is not None:
            video_out = video_out * denoise_mask.to(video_out.dtype)
        if audio_denoise_mask is not None:
            mask = audio_denoise_mask
            if mask.ndim == 3:
                mask = mask.reshape(1, 1, 1, -1)
            audio_out = audio_out * mask.to(audio_out.dtype)
        if _probe.enabled():
            _probe.mark("OUT", _probe.fp("y", (video_out, audio_out)))
        return video_out, audio_out
