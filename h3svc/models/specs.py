"""Checkpoint inventory as data: which files the service expects on disk.

Kept in the models layer (no aiohttp / pipeline imports) so weight planning and
loading can use it without pulling in the service pipeline package.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CheckpointSpec:
    key: str
    kind: str
    folder: str
    filename: str
    required: bool = True


# The filenames are the ComfyUI-era names already on disk; they are data, not code.
CHECKPOINT_SPECS: tuple[CheckpointSpec, ...] = (
    # Either DiT variant is enough to run; `dit_ready` is an any-of check.
    CheckpointSpec("dit_ref2va", "dit", "unet", "MiniMax_H3_Ref2VA_pruned_int8_convrot.safetensors", required=False),
    CheckpointSpec("dit_fl2va", "dit", "unet", "MiniMax_H3_FL2VA_pruned_int8_convrot.safetensors", required=False),
    CheckpointSpec(
        "dit_hybrid",
        "dit",
        "unet",
        "minimax_h3_hybrid_fl2va_ref2va_b20-49-int8.safetensors",
        required=False,
    ),
    # H3-Tiny pruned 17B few-step student (42 blocks, rank-8 adaLN, interval time
    # embedding); an optional extra DiT like the hybrid.
    CheckpointSpec(
        "dit_tiny_fewstep_ref2va",
        "dit",
        "unet",
        "minimax_h3_tiny_17b_fewstep_ref2va_int8_convrot.safetensors",
        required=False,
    ),
    CheckpointSpec("text_encoder", "text_encoder", "text_encoders", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"),
    CheckpointSpec("video_vae", "video_vae", "vae", "minimax_h3_video_vae_int8_convrot (2).safetensors"),
    CheckpointSpec("sol_vae", "sol_vae", "vae", "minimax_h3_sol_vae_int8_convrot.safetensors", required=False),
    CheckpointSpec("audio_vae", "audio_vae", "vae", "minimax_h3_audio_vae_fp32.safetensors"),
    CheckpointSpec(
        "latent_upscaler",
        "latent_upscaler",
        "latent_upscale_models",
        "minimax_h3_latent_upscaler_3d_fp16.safetensors",
        required=False,
    ),
)
