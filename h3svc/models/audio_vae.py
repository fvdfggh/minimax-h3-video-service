"""Standalone MiniMax H3 audio VAE decoder (BigVGAN vocoder, 32 kHz stereo).

Ported from the ComfyUI reference without ``comfy.*`` imports. The checkpoint
carries plain (weight-norm folded) conv weights plus the kaiser-sinc activation
filters, so everything loads by attribute path.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def snake(x, alpha, beta):
    t = torch.sin(alpha * x)
    return t.mul_(t).mul_((beta + 1e-9).reciprocal()).add_(x)


class SnakeBeta(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.alpha = nn.Parameter(torch.empty(in_features))
        self.beta = nn.Parameter(torch.empty(in_features))

    def forward(self, x):
        alpha = torch.exp(self.alpha.to(x.dtype)).view(1, -1, 1)
        beta = torch.exp(self.beta.to(x.dtype)).view(1, -1, 1)
        return snake(x, alpha, beta)


class Snake1d(nn.Module):
    """Snake activation with per-channel alpha (encoder side)."""

    def __init__(self, channels):
        super().__init__()
        self.alpha = nn.Parameter(torch.empty(1, channels, 1))

    def forward(self, x):
        alpha = self.alpha.to(x)
        return snake(x, alpha, alpha)


def kaiser_sinc_filter1d(cutoff, half_width, kernel_size):
    even = kernel_size % 2 == 0
    half_size = kernel_size // 2
    delta_f = 4 * half_width
    a = 2.285 * (half_size - 1) * math.pi * delta_f + 7.95
    if a > 50.0:
        beta = 0.1102 * (a - 8.7)
    elif a >= 21.0:
        beta = 0.5842 * (a - 21) ** 0.4 + 0.07886 * (a - 21.0)
    else:
        beta = 0.0
    window = torch.kaiser_window(kernel_size, beta=beta, periodic=False)
    if even:
        time = torch.arange(-half_size, half_size) + 0.5
    else:
        time = torch.arange(kernel_size) - half_size
    filter_ = 2 * cutoff * window * torch.sinc(2 * cutoff * time)
    filter_ /= filter_.sum()
    return filter_.view(1, 1, kernel_size)


class UpSample1d(nn.Module):
    def __init__(self, ratio=2, kernel_size=12):
        super().__init__()
        self.ratio = ratio
        self.stride = ratio
        self.pad = kernel_size // ratio - 1
        self.pad_left = self.pad * ratio + (kernel_size - ratio) // 2
        self.pad_right = self.pad * ratio + (kernel_size - ratio + 1) // 2
        self.register_buffer(
            "filter",
            kaiser_sinc_filter1d(cutoff=0.5 / ratio, half_width=0.6 / ratio, kernel_size=kernel_size),
        )

    def forward(self, x):
        _, c, _ = x.shape
        x = F.pad(x, (self.pad, self.pad), mode="replicate")
        x = F.conv_transpose1d(x, self.filter.to(x).expand(c, -1, -1), stride=self.stride, groups=c).mul_(self.ratio)
        return x[..., self.pad_left:-self.pad_right]


class LowPassFilter1d(nn.Module):
    def __init__(self, cutoff=0.5, half_width=0.6, stride=1, kernel_size=12):
        super().__init__()
        self.pad_left = kernel_size // 2 - int(kernel_size % 2 == 0)
        self.pad_right = kernel_size // 2
        self.stride = stride
        self.register_buffer("filter", kaiser_sinc_filter1d(cutoff, half_width, kernel_size))

    def forward(self, x):
        _, c, _ = x.shape
        x = F.pad(x, (self.pad_left, self.pad_right), mode="replicate")
        return F.conv1d(x, self.filter.to(x).expand(c, -1, -1), stride=self.stride, groups=c)


class DownSample1d(nn.Module):
    def __init__(self, ratio=2, kernel_size=12):
        super().__init__()
        self.lowpass = LowPassFilter1d(cutoff=0.5 / ratio, half_width=0.6 / ratio, stride=ratio, kernel_size=kernel_size)

    def forward(self, x):
        return self.lowpass(x)


class Activation1d(nn.Module):
    def __init__(self, activation, up_ratio=2, down_ratio=2, up_kernel_size=12, down_kernel_size=12):
        super().__init__()
        self.act = activation
        self.upsample = UpSample1d(up_ratio, up_kernel_size)
        self.downsample = DownSample1d(down_ratio, down_kernel_size)

    def forward(self, x):
        return self.downsample(self.act(self.upsample(x)))


# --------------------------------------------------------------------------- #
# DAC waveform encoder (reference audio / video soundtracks)
# --------------------------------------------------------------------------- #

class ResidualUnit(nn.Module):
    def __init__(self, dim=16, dilation=1):
        super().__init__()
        pad = ((7 - 1) * dilation) // 2
        self.block = nn.Sequential(
            Snake1d(dim),
            nn.Conv1d(dim, dim, kernel_size=7, dilation=dilation, padding=pad),
            Snake1d(dim),
            nn.Conv1d(dim, dim, kernel_size=1),
        )

    def forward(self, x):
        y = self.block(x)
        pad = (x.shape[-1] - y.shape[-1]) // 2
        if pad > 0:
            x = x[..., pad:-pad]
        return y.add_(x)


class EncoderBlock(nn.Module):
    def __init__(self, dim=16, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            ResidualUnit(dim // 2, dilation=1),
            ResidualUnit(dim // 2, dilation=3),
            ResidualUnit(dim // 2, dilation=9),
            Snake1d(dim // 2),
            nn.Conv1d(dim // 2, dim, kernel_size=2 * stride, stride=stride,
                      padding=math.ceil(stride / 2)),
        )

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self, d_model=64, strides=(2, 4, 4, 5, 5), d_latent=2048):
        super().__init__()
        block = [nn.Conv1d(1, d_model, kernel_size=7, padding=3)]
        for stride in strides:
            d_model *= 2
            block.append(EncoderBlock(d_model, stride=stride))
        block.append(Snake1d(d_model))
        block.append(nn.Conv1d(d_model, d_latent, kernel_size=3, padding=1))
        self.block = nn.Sequential(*block)

    def forward(self, x):
        return self.block(x)


class GeGluMlp(nn.Module):
    def __init__(self, in_features, hidden_features):
        super().__init__()
        self.norm = nn.LayerNorm(in_features)
        self.act = nn.GELU(approximate="tanh")
        self.w0 = nn.Linear(in_features, hidden_features)
        self.w1 = nn.Linear(in_features, hidden_features)
        self.w2 = nn.Linear(hidden_features, in_features)

    def forward(self, x):
        x = self.norm(x)
        return self.w2(self.act(self.w0(x)).mul_(self.w1(x)))


class CausalAttention(nn.Module):
    """Causal self-attention that pools the heads down to the latent width."""

    def __init__(self, in_dim, out_dim, num_heads):
        super().__init__()
        self.head_dim = in_dim // num_heads
        self.num_heads = num_heads
        self.out_dim = out_dim
        self.qkv = nn.Linear(in_dim, in_dim * 3, bias=False)
        self.q_bias = nn.Parameter(torch.empty(in_dim))
        self.v_bias = nn.Parameter(torch.empty(in_dim))
        self.register_buffer("zero_k_bias", torch.empty(in_dim))
        self.proj = nn.Linear(out_dim, out_dim)

    def forward(self, x):
        batch, seq, _ = x.shape
        bias = torch.cat((self.q_bias, self.zero_k_bias, self.v_bias)).to(x)
        qkv = F.linear(x, self.qkv.weight.to(x), bias)
        q, k, v = qkv.reshape(batch, seq, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        pooled = F.adaptive_avg_pool1d(torch.mean(out, dim=1), self.out_dim)
        return self.proj(pooled)


class AttnProjection(nn.Module):
    def __init__(self, in_dim, out_dim, num_heads, mlp_ratio=2):
        super().__init__()
        self.norm1 = nn.LayerNorm(in_dim)
        self.attn = CausalAttention(in_dim, out_dim, num_heads)
        self.proj = nn.Linear(in_dim, out_dim)
        self.norm3 = nn.LayerNorm(in_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        self.mlp = GeGluMlp(in_features=out_dim, hidden_features=int(out_dim * mlp_ratio))

    def forward(self, x):
        x = self.proj(self.norm3(x)).add_(self.attn(self.norm1(x)))
        return x.add_(self.mlp(self.norm2(x)))


def get_padding(kernel_size, dilation=1):
    return int((kernel_size * dilation - dilation) / 2)


class AMPBlock1(nn.Module):
    def __init__(self, channels, kernel_size=3, dilation=(1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList(
            [nn.Conv1d(channels, channels, kernel_size, stride=1, dilation=d, padding=get_padding(kernel_size, d)) for d in dilation]
        )
        self.convs2 = nn.ModuleList(
            [nn.Conv1d(channels, channels, kernel_size, stride=1, dilation=1, padding=get_padding(kernel_size, 1)) for _ in dilation]
        )
        self.activations = nn.ModuleList(
            [Activation1d(activation=SnakeBeta(channels)) for _ in range(len(self.convs1) + len(self.convs2))]
        )

    def forward(self, x):
        acts1, acts2 = self.activations[::2], self.activations[1::2]
        for c1, c2, a1, a2 in zip(self.convs1, self.convs2, acts1, acts2):
            xt = c1(a1(x))
            xt = c2(a2(xt))
            x = xt.add_(x)
        return x


class BigVGAN(nn.Module):
    def __init__(
        self,
        num_mels=2048,
        upsample_initial_channel=1024,
        upsample_rates=(5, 5, 2, 2, 2, 2, 2),
        upsample_kernel_sizes=(9, 9, 4, 4, 4, 4, 4),
        resblock_kernel_sizes=(3, 7, 11),
        resblock_dilation_sizes=((1, 3, 5), (1, 3, 5), (1, 3, 5)),
    ):
        super().__init__()
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)

        self.conv_pre = nn.Conv1d(num_mels, upsample_initial_channel, 7, 1, padding=3)
        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            self.ups.append(
                nn.ModuleList(
                    [nn.ConvTranspose1d(upsample_initial_channel // (2 ** i), upsample_initial_channel // (2 ** (i + 1)),
                                        k, u, padding=(k - u) // 2)]
                )
            )
        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            ch = upsample_initial_channel // (2 ** (i + 1))
            for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(AMPBlock1(ch, k, d))

        self.activation_post = Activation1d(activation=SnakeBeta(ch))
        self.conv_post = nn.Conv1d(ch, 1, 7, 1, padding=3, bias=False)

    def forward(self, x):
        x = self.conv_pre(x)
        for i in range(self.num_upsamples):
            for up in self.ups[i]:
                x = up(x)
            xs = self.resblocks[i * self.num_kernels](x)
            for j in range(1, self.num_kernels):
                xs = xs + self.resblocks[i * self.num_kernels + j](x)
            x = xs.div_(self.num_kernels)
        return self.conv_post(self.activation_post(x)).clamp_(-1.0, 1.0)


class AudioVAE(nn.Module):
    """Normalized latents [B, 32, 2, T] <-> stereo waveform [B, 2, T * 800] at 32 kHz."""

    _ENCODER_PREFIXES = ("encoder.", "pre_block.", "mean_proj.")

    def __init__(self, latent_dim=2048, decoder_dim=1024, vae_latent_channels=32):
        super().__init__()
        self.sample_rate = 32000
        self.hop_length = 800
        self.samples_per_latent = self.hop_length
        self.vae_latent_channels = vae_latent_channels
        self.encoder = Encoder(64, (2, 4, 4, 5, 5), latent_dim)
        self.pre_block = AttnProjection(latent_dim, vae_latent_channels, num_heads=8)
        self.mean_proj = nn.Conv1d(vae_latent_channels, vae_latent_channels, 1)
        # present in the checkpoint, unused at inference (encode returns the mean)
        self.logs_proj = nn.Conv1d(vae_latent_channels, vae_latent_channels, 1)
        self.dec_in_proj = nn.Conv1d(vae_latent_channels, latent_dim, 1)
        self.decoder = BigVGAN(num_mels=latent_dim, upsample_initial_channel=decoder_dim)
        self.register_buffer("latents_mean", torch.empty(vae_latent_channels))
        self.register_buffer("latents_std", torch.empty(vae_latent_channels))
        # see VideoVAE: one host copy, pointer swap on the way back
        self._host_params: dict[nn.Parameter, torch.Tensor] = {}
        self._host_buffers: dict[torch.Tensor, torch.Tensor] = {}

    def capture_host(self) -> "AudioVAE":
        self._host_params = {param: param.data for param in self.parameters()}
        self._host_buffers = {buf: buf.data for buf in self.buffers()}
        return self

    def to_compute(self, device: str | torch.device) -> "AudioVAE":
        device = torch.device(device)
        for param in self.parameters():
            param.data = param.data.to(device)
        for buf in self.buffers():
            buf.data = buf.data.to(device)
        return self

    def to_host(self) -> "AudioVAE":
        for param in self.parameters():
            host = self._host_params.get(param)
            param.data = host if host is not None else param.data.to("cpu")
        for buf in self.buffers():
            host = self._host_buffers.get(buf)
            buf.data = host if host is not None else buf.data.to("cpu")
        return self

    def encoder_to_compute(self, device: str | torch.device) -> "AudioVAE":
        """Bring only the DAC encoder + its projection onto the card."""
        device = torch.device(device)
        for name, param in self.named_parameters():
            if name.startswith(self._ENCODER_PREFIXES):
                param.data = param.data.to(device=device, dtype=torch.float32)
        for name, buf in self.named_buffers():
            # pre_block's attention keeps ``zero_k_bias`` as a buffer, so the
            # encoder prefix (not just the latent stats) decides residency
            if name.startswith(self._ENCODER_PREFIXES) or name in ("latents_mean", "latents_std"):
                buf.data = buf.data.to(device=device, dtype=torch.float32)
        return self

    def encoder_to_host(self) -> "AudioVAE":
        for name, param in self.named_parameters():
            if name.startswith(self._ENCODER_PREFIXES):
                host = self._host_params.get(param)
                param.data = host if host is not None else param.data.to("cpu")
        for name, buf in self.named_buffers():
            if name.startswith(self._ENCODER_PREFIXES) or name in ("latents_mean", "latents_std"):
                host = self._host_buffers.get(buf)
                buf.data = host if host is not None else buf.data.to("cpu")
        return self

    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """Stereo waveform ``[B, 2, L]`` in [-1, 1] -> normalized latents ``[B, 32, 2, T]``.

        Zero-pads on the right to a whole 800-sample hop and returns the
        posterior mean, exactly like the reference encoder (no sampling).
        """
        batch, channels, length = waveform.shape
        right_pad = math.ceil(length / self.hop_length) * self.hop_length - length
        waveform = F.pad(waveform, (0, right_pad))
        x = waveform.reshape(batch * channels, 1, -1)
        x = self.encoder(x)
        x = self.pre_block(x.transpose(1, 2)).transpose(1, 2)
        z = self.mean_proj(x)
        mean = self.latents_mean.view(1, -1, 1).to(device=z.device, dtype=z.dtype)
        std = self.latents_std.view(1, -1, 1).to(device=z.device, dtype=z.dtype)
        z = (z - mean) / std
        return z.reshape(batch, channels, z.shape[1], z.shape[2]).permute(0, 2, 1, 3)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        b, c, s, t = z.shape
        z = z.permute(0, 2, 1, 3).reshape(b * s, c, t)
        mean = self.latents_mean.view(1, -1, 1).to(device=z.device, dtype=z.dtype)
        std = self.latents_std.view(1, -1, 1).to(device=z.device, dtype=z.dtype)
        z = z * std + mean
        x = self.decoder(self.dec_in_proj(z))
        return x.reshape(b, s, -1)


def load_audio_vae(model: AudioVAE, path: str | Path, index, device: str | torch.device = "cuda") -> dict[str, Any]:
    """Fill ``model`` from the stock audio VAE checkpoint (encoder and decoder)."""
    from safetensors import safe_open

    from .weights import assign_param as _assign
    from .weights import get_module as _get_module
    from .weights import materialize as _materialize

    prefixes = ("encoder.", "pre_block.", "mean_proj.", "decoder.", "dec_in_proj.", "latents_")
    path = Path(path)
    device = torch.device(device)
    stats = {"tensors": 0, "skipped": 0}
    with safe_open(str(path), framework="pt", device="cpu") as fh:
        for key in index.tensors:
            if not key.startswith(prefixes):
                stats["skipped"] += 1
                continue
            base, _, param = key.rpartition(".")
            owner = _get_module(model, base) if base else model
            _assign(owner, param, _materialize(fh.get_tensor(key), device, torch.float32))
            stats["tensors"] += 1
    model.to(device=device, dtype=torch.float32)
    model.eval()
    return stats
