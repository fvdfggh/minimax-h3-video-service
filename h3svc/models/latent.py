"""H3 latent geometry: canvas/frame snapping and the empty AV latent pair."""

from __future__ import annotations

import math
from typing import Any

import torch

CANVAS_MULTIPLE = 32
BASE_SHORT_EDGE = 768
MAX_PIXELS = 768 * 1344
FPS = 24
AUDIO_LATENT_FPS = 40


def align_frame_count(n: int) -> int:
    while n % 17 != 5:
        n += 1
    return n


def video_latent_t(frame_count: int) -> int:
    return 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2


def temporal_shape(length: int) -> tuple[int, int, int]:
    frame_count = align_frame_count(max(5, int(length)))
    duration = frame_count / FPS
    return frame_count, video_latent_t(frame_count), round(duration * AUDIO_LATENT_FPS)


def adapt_canvas(width: int, height: int) -> tuple[int, int]:
    ratio = width / height
    if ratio >= 1.0:
        nom_w, nom_h = BASE_SHORT_EDGE * ratio, BASE_SHORT_EDGE
    else:
        nom_w, nom_h = BASE_SHORT_EDGE, BASE_SHORT_EDGE / ratio
    if nom_w * nom_h > MAX_PIXELS:
        s = math.sqrt(MAX_PIXELS / (nom_w * nom_h))
        nom_w, nom_h = nom_w * s, nom_h * s
    return (
        max(CANVAS_MULTIPLE, round(nom_w / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
        max(CANVAS_MULTIPLE, round(nom_h / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
    )


def empty_latents(width: int, height: int, length: int) -> dict[str, Any]:
    frame_count, latent_t, audio_t = temporal_shape(length)
    video = torch.zeros([1, 24, latent_t, height // 16, width // 16], dtype=torch.float32)
    audio = torch.zeros([1, 32, 2, audio_t], dtype=torch.float32)
    return {
        "video": video,
        "audio": audio,
        "frame_count": frame_count,
        "latent_t": latent_t,
        "audio_t": audio_t,
        "width": width,
        "height": height,
    }
