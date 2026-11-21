"""MiniMax H3 3D latent upscaler (second pass), pure torch.

Port of the director node's ``LatentResizer3D`` (``latent_upscaler_3d.py``):
24-channel Video-VAE latents are normalized, resized by a 12+12 block 3D
residual network with a trilinear upsample in the middle, denormalized, and
handed back as an fp32 CPU tensor.

The checkpoint is fp16 and the network runs in fp16 on CUDA (what production
does); on CPU it stays fp32 because fp16 conv3d is not worth it there.

Temporal chunking is part of the numerics, not an optimization to toggle
freely: segments of 32 latent frames are processed with ``overlap`` frames of
context on both sides (``overlap`` = temporal kernel, 5) and blended with a
linear ramp, so a 197-frame clip is 7 segments. Disabling it changes the output.
"""

from __future__ import annotations

import gc
import logging
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

log = logging.getLogger(__name__)

VAE_DOWNSAMPLE = 16
#: Second-pass 1.0: 1024**2, the upscaler's own megapixel scale.
MEGAPIXEL_PIXELS = 1024 * 1024

MODE_SCALE = "scale"
MODE_MEGAPIXELS = "megapixels"
MODE_TARGET_DIMENSIONS = "target dimensions"
#: Short-edge presets, same anchor table as the director's upscaler node.
MODE_P = "p"
P_ANCHOR = {480: (864, 480), 720: (1280, 720), 1080: (1920, 1088)}


def pixels_for_p(p: float) -> int:
    """Pixel budget of a ``p`` tier (16:9 for tiers outside the anchor table)."""
    anchor = P_ANCHOR.get(int(p))
    if anchor:
        return anchor[0] * anchor[1]
    if p <= 0:
        anchor = P_ANCHOR[720]
        return anchor[0] * anchor[1]
    h = max(16, round(p / 16) * 16)
    w = max(16, round((h * 16) / 9 / 16) * 16)
    return int(w * h)

LATENTS_MEAN = [
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
]
LATENTS_STD = [
    1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
    2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
    3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523,
]

ARCH_DEFAULTS: dict[str, Any] = {
    "in_channels": 24,
    "in_blocks": 12,
    "out_blocks": 12,
    "channels": 512,
    "dropout": 0.1,
    "temporal_every": 2,
    "temporal_kernel": 5,
}


def target_final_pixels(
    w_in: int,
    h_in: int,
    mode: str = MODE_MEGAPIXELS,
    *,
    scale: float = 2.0,
    target_w: int = 1280,
    target_h: int = 720,
    megapixels: float = 1.0,
    p: float = 720,
    align: int = 32,
) -> tuple[int, int, float]:
    """Latent size -> pixel target, rounded to ``align`` then to the VAE grid.

    Returns ``(w_pixel_final, h_pixel_final, effective_scale)``; the latent
    output size is each divided by :data:`VAE_DOWNSAMPLE`. Same math as the
    director's upscaler so pre-flight VRAM planning and the real resize agree.
    """
    downsample = VAE_DOWNSAMPLE
    if mode == MODE_TARGET_DIMENSIONS:
        w_pixel_target = float(target_w)
        h_pixel_target = float(target_h)
        effective_scale = (w_pixel_target / (w_in * downsample) + h_pixel_target / (h_in * downsample)) / 2.0
    elif mode in (MODE_MEGAPIXELS, MODE_P):
        target_pixels = (float(megapixels) * MEGAPIXEL_PIXELS if mode == MODE_MEGAPIXELS
                         else float(pixels_for_p(p)))
        aspect = w_in / h_in
        h_pixel_target = (target_pixels / aspect) ** 0.5
        w_pixel_target = h_pixel_target * aspect
        effective_scale = (w_pixel_target / (w_in * downsample) + h_pixel_target / (h_in * downsample)) / 2.0
    elif mode == MODE_SCALE:
        w_pixel_target = w_in * downsample * float(scale)
        h_pixel_target = h_in * downsample * float(scale)
        effective_scale = float(scale)
    else:
        raise ValueError(f"unsupported upscale mode {mode!r}")

    alignment = max(1, int(align))
    w_aligned = round(w_pixel_target / alignment) * alignment
    h_aligned = round(h_pixel_target / alignment) * alignment
    w_final = round(w_aligned / downsample) * downsample
    h_final = round(h_aligned / downsample) * downsample
    return int(w_final), int(h_final), effective_scale


def _norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(32, channels)


def _zero_(module: nn.Module) -> nn.Module:
    for param in module.parameters():
        param.detach().zero_()
    return module


class ResBlockEmb3D(nn.Module):
    def __init__(self, channels: int, emb_channels: int, dropout: float = 0.0, out_channels: int | None = None):
        super().__init__()
        self.out_channels = out_channels or channels
        self.in_layers = nn.Sequential(
            _norm(channels), nn.SiLU(), nn.Conv3d(channels, self.out_channels, 3, padding=1))
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(emb_channels, 2 * self.out_channels))
        self.out_norm = _norm(self.out_channels)
        self.out_layers = nn.Sequential(
            nn.SiLU(), nn.Dropout(p=dropout),
            _zero_(nn.Conv3d(self.out_channels, self.out_channels, 3, padding=1)))
        self.skip = nn.Conv3d(channels, self.out_channels, 1) if self.out_channels != channels else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.in_layers(x)
        emb_out = self.emb_layers(emb).type(h.dtype)
        while emb_out.dim() < h.dim():
            emb_out = emb_out[..., None]
        scale, shift = torch.chunk(emb_out, 2, dim=1)
        h = self.out_norm(h) * (1 + scale) + shift
        h = self.out_layers(h)
        return self.skip(x) + h


class TemporalConv(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5):
        super().__init__()
        padding = kernel_size // 2
        self.norm = _norm(channels)
        self.dwconv = nn.Conv3d(channels, channels, kernel_size=(kernel_size, 1, 1),
                                padding=(padding, 0, 0), groups=channels)
        self.pwconv = nn.Conv3d(channels, channels, kernel_size=1)
        nn.init.zeros_(self.pwconv.weight)
        nn.init.zeros_(self.pwconv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.silu(h)
        h = self.dwconv(h)
        h = self.pwconv(h)
        return x + h


class LatentResizer3D(nn.Module):
    def __init__(
        self,
        in_channels: int = 24,
        in_blocks: int = 12,
        out_blocks: int = 12,
        channels: int = 512,
        dropout: float = 0.1,
        temporal_every: int = 2,
        temporal_kernel: int = 5,
    ):
        super().__init__()
        self.conv_in = nn.Conv3d(in_channels, channels, 3, padding=1)
        self.embed = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64))
        # Attention blocks in the reference are forced off by the loader for
        # this checkpoint; the graph is not built at all here.
        self.in_blocks = self._stack(in_blocks, channels, dropout, temporal_every, temporal_kernel)
        self.out_blocks = self._stack(out_blocks, channels, dropout, temporal_every, temporal_kernel)
        self.norm_out = _norm(channels)
        self.conv_out = nn.Conv3d(channels, in_channels, 3, padding=1)

    @staticmethod
    def _stack(count: int, channels: int, dropout: float, temporal_every: int,
               temporal_kernel: int) -> nn.ModuleList:
        blocks = nn.ModuleList()
        for i in range(count):
            blocks.append(ResBlockEmb3D(channels, 64, dropout))
            if temporal_every > 0 and i % temporal_every == 0:
                blocks.append(TemporalConv(channels, temporal_kernel))
        return blocks

    def temporal_kernel(self) -> int:
        for block in self.in_blocks:
            if isinstance(block, TemporalConv):
                return int(block.dwconv.weight.shape[2])
        return 0

    def forward(self, x: torch.Tensor, scale: float, target_size: tuple[int, int, int],
                chunk: int = 32, enable_chunking: bool = True) -> torch.Tensor:
        if tuple(x.shape[-3:]) == target_size:
            return x
        b, c, t = x.shape[0], x.shape[1], x.shape[2]
        overlap = self.temporal_kernel()
        if not enable_chunking or overlap <= 0 or t <= chunk:
            return self._forward_seg(x, scale, target_size)

        log.info("upscaler: temporal chunking T=%d chunks=%d overlap=%d",
                 t, (t + chunk - 1) // chunk, overlap)
        x_padded = F.pad(x, (0, 0, 0, 0, overlap, overlap), mode="replicate")
        h_out, w_out = target_size[1], target_size[2]
        out_full = torch.zeros(b, c, t, h_out, w_out, device=x.device, dtype=x.dtype)
        weight_full = torch.zeros(1, 1, t, 1, 1, device=x.device, dtype=x.dtype)

        start = 0
        while start < t:
            seg_start = start
            seg_end = min(t, start + chunk)
            out_start = max(0, seg_start - overlap)
            out_end = min(t, seg_end + overlap)
            lo = max(0, out_start - overlap)
            hi = min(t + 2 * overlap, out_end + overlap)

            seg = x_padded[:, :, lo:hi].contiguous()
            seg_out = self._forward_seg(seg, scale, (hi - lo, h_out, w_out))

            s0 = (out_start + overlap) - lo
            s1 = s0 + (out_end - out_start)
            valid_out = seg_out[:, :, s0:s1]
            n_valid = out_end - out_start

            weight = torch.ones(n_valid, device=x.device, dtype=x.dtype)
            if seg_start > out_start:
                blend = seg_start - out_start
                weight[:blend] = torch.arange(1, blend + 1, device=x.device, dtype=x.dtype) / (blend + 1)
            if out_end > seg_end:
                blend = out_end - seg_end
                weight[-blend:] = torch.arange(blend, 0, -1, device=x.device, dtype=x.dtype) / (blend + 1)

            out_full[:, :, out_start:out_end] += valid_out * weight.view(1, 1, n_valid, 1, 1)
            weight_full[:, :, out_start:out_end] += weight.view(1, 1, n_valid, 1, 1)

            start += chunk
            del seg, seg_out, valid_out

        return out_full / weight_full.clamp(min=1e-8)

    def _forward_seg(self, x: torch.Tensor, scale: float, size: tuple[int, int, int]) -> torch.Tensor:
        scale_emb = torch.tensor([scale - 1.0], dtype=x.dtype, device=x.device).unsqueeze(0)
        emb = self.embed(scale_emb)

        x = self.conv_in(x)
        for block in self.in_blocks:
            if isinstance(block, ResBlockEmb3D):
                x = block(x, emb.expand(x.shape[0], -1))
            else:
                x = block(x)

        x = F.interpolate(x, size=size, mode="trilinear", align_corners=False)

        for block in self.out_blocks:
            if isinstance(block, ResBlockEmb3D):
                x = block(x, emb.expand(x.shape[0], -1))
            else:
                x = block(x)

        x = self.norm_out(x)
        x = F.silu(x)
        return self.conv_out(x)


def _extract(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if any(key.startswith("upscaler.") for key in sd):
        return {key[len("upscaler."):]: value for key, value in sd.items() if key.startswith("upscaler.")}
    return sd


def detect_arch(sd: dict[str, torch.Tensor]) -> dict[str, Any]:
    cfg = dict(ARCH_DEFAULTS)
    conv = sd.get("conv_in.weight")
    if conv is not None:
        cfg["channels"] = int(conv.shape[0])
        cfg["in_channels"] = int(conv.shape[1])

    in_ids, out_ids, temporal = set(), set(), False
    for key in sd:
        m = re.match(r"in_blocks\.(\d+)\.in_layers\.", key)
        if m:
            in_ids.add(int(m.group(1)))
        m = re.match(r"out_blocks\.(\d+)\.in_layers\.", key)
        if m:
            out_ids.add(int(m.group(1)))
        if key.endswith("dwconv.weight"):
            temporal = True
            cfg["temporal_kernel"] = int(sd[key].shape[2])

    if in_ids:
        cfg["in_blocks"] = len(in_ids)
    if out_ids:
        cfg["out_blocks"] = len(out_ids)
    cfg["temporal_every"] = 2 if temporal else 0
    return cfg


def load_resizer(path: Path, dtype: torch.dtype) -> LatentResizer3D:
    raw = load_file(str(path), device="cpu")
    sd = _extract(raw)
    # fp8 checkpoints (if someone swaps the file) decode through fp16, as upstream
    sd = {key: value.to(torch.float16) if value.dtype == torch.float8_e4m3fn else value for key, value in sd.items()}
    cfg = detect_arch(sd)
    model = LatentResizer3D(
        in_channels=cfg["in_channels"],
        in_blocks=cfg["in_blocks"],
        out_blocks=cfg["out_blocks"],
        channels=cfg["channels"],
        dropout=cfg["dropout"],
        temporal_every=cfg["temporal_every"],
        temporal_kernel=cfg["temporal_kernel"],
    )
    model.load_state_dict(sd, strict=True)
    del raw, sd
    model = model.to(dtype=dtype).eval().requires_grad_(False)
    log.info("latent upscaler: %s params, in_blocks=%d out_blocks=%d channels=%d temporal=every %d/kernel %d",
             f"{sum(p.numel() for p in model.parameters()):,}", cfg["in_blocks"], cfg["out_blocks"],
             cfg["channels"], cfg["temporal_every"], cfg["temporal_kernel"])
    return model


class LatentUpscaler:
    """CPU-resident resizer that only visits the GPU for an upscale call."""

    def __init__(self, path: Path, device: str | torch.device, chunk: int = 32,
                 enable_temporal_chunking: bool = True) -> None:
        self.path = Path(path)
        self.device = torch.device(device)
        self.chunk = int(chunk)
        self.enable_temporal_chunking = bool(enable_temporal_chunking)
        self.compute_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self._model: LatentResizer3D | None = None
        self._norm: tuple[torch.Tensor, torch.Tensor] | None = None
        self._norm_device: torch.device | None = None

    @property
    def model(self) -> LatentResizer3D:
        if self._model is None:
            self._model = load_resizer(self.path, self.compute_dtype)
            gc.collect()
        return self._model

    def to(self, device: str | torch.device) -> "LatentUpscaler":
        self.device = torch.device(device)
        want = torch.float16 if self.device.type == "cuda" else torch.float32
        if self._model is not None:
            self._model = self._model.to(device=self.device, dtype=want)
        self.compute_dtype = want
        self._norm = None
        self._norm_device = None
        return self

    def unload(self) -> "LatentUpscaler":
        if self._model is not None:
            self._model = self._model.to("cpu")
        self._norm = None
        self._norm_device = None
        if self.device.type == "cuda":
            # empty_cache() has no device argument; scope it to this replica
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
        return self

    def release(self) -> None:
        """Drop the host copy as well; the next upscale reads the file again."""
        self._model = None
        self._norm = None
        self._norm_device = None
        gc.collect()

    def _norm_tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._norm is None or self._norm_device != self.device:
            self._norm = (
                torch.tensor(LATENTS_MEAN, dtype=self.compute_dtype, device=self.device).view(1, -1, 1, 1, 1),
                torch.tensor(LATENTS_STD, dtype=self.compute_dtype, device=self.device).view(1, -1, 1, 1, 1),
            )
            self._norm_device = self.device
        return self._norm

    def upscale(
        self,
        samples: torch.Tensor,
        *,
        mode: str = MODE_MEGAPIXELS,
        megapixels: float = 1.0,
        p: float = 720,
        align: int = 16,
        scale: float = 2.0,
        width: int = 1280,
        height: int = 720,
    ) -> torch.Tensor:
        """Upscale a 5D video latent; returns fp32 CPU, same dtype rule as input."""
        orig_dtype = samples.dtype
        was_4d = samples.dim() == 4

        w_pixel, h_pixel, effective_scale = target_final_pixels(
            samples.shape[-1], samples.shape[-2], mode, scale=scale,
            target_w=width, target_h=height, megapixels=megapixels, p=p, align=align)
        w_out = max(1, w_pixel // VAE_DOWNSAMPLE)
        h_out = max(1, h_pixel // VAE_DOWNSAMPLE)

        if effective_scale < 1.0 and (w_out < samples.shape[-1] or h_out < samples.shape[-2]):
            raise ValueError("this upscaler only supports scale >= 1.0")

        s = samples.to(device=self.device, dtype=self.compute_dtype, copy=True)
        if was_4d:
            s = s.unsqueeze(2)
        _, _, t, h_in, w_in = s.shape
        if w_out == w_in and h_out == h_in:
            return samples
        log.info("upscale latent %dx%d -> %dx%d (pixels %dx%d, scale %.4f)",
                 w_in, h_in, w_out, h_out, w_out * VAE_DOWNSAMPLE, h_out * VAE_DOWNSAMPLE, effective_scale)

        net = self.model.to(self.device)
        mean, std = self._norm_tensors()
        with torch.inference_mode():
            s_norm = (s - mean) / std
            del s
            out = net(s_norm, effective_scale, (t, h_out, w_out),
                      chunk=self.chunk, enable_chunking=self.enable_temporal_chunking)
            del s_norm
            out = out * std + mean

        if was_4d:
            out = out.squeeze(2)
        return out.to(device="cpu", dtype=orig_dtype)


__all__ = [
    "LATENTS_MEAN",
    "LATENTS_STD",
    "MEGAPIXEL_PIXELS",
    "MODE_MEGAPIXELS",
    "MODE_P",
    "MODE_SCALE",
    "MODE_TARGET_DIMENSIONS",
    "P_ANCHOR",
    "VAE_DOWNSAMPLE",
    "pixels_for_p",
    "LatentResizer3D",
    "LatentUpscaler",
    "detect_arch",
    "load_resizer",
    "target_final_pixels",
]
