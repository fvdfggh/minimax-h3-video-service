"""Keyframes and reference materials: decode -> fit -> VAE latent.

The numerical contract follows ComfyUI's ``MiniMaxH3AddGuide`` /
``MiniMaxH3ReferenceToVideo``:

* a keyframe is one of four modes, exactly like the director's anchors:
  ``image`` (one frame), ``video`` (a clip cropped onto the model's 17k+5 grid,
  first image only below 5 frames), ``audio`` (trimmed to what is left of the
  segment's audio track) and ``text`` (a prompt-level ``[Shot N] At mm:ss.mmm``
  guide — H3 has no text latent channel);
* image/clip anchors are centre-cropped (or stretched) to the *segment canvas*,
  encoded at that canvas, and softened with the per-anchor strength;
* reference images keep their own aspect: ``match`` scales them down to the
  segment's pixel budget, anything else caps the short edge at 2048 px, both
  snapped to 32 px and their latent dims taken from the **actual** resized
  pixels (the pack and the payload must agree row for row);
* reference videos are resampled to 24 fps, fitted to the 768-short-edge /
  768*1344 canvas (snapping down to the source when it is smaller), truncated to
  the generation length and to the model's ``n % 17 == 5`` grid; their
  soundtracks (explicit or extracted from the container) and standalone audios
  are resampled to the VAE's 32 kHz stereo input;
* the prompt's ``<Picture N>`` tags decide which *images* reach the model, and
  surviving images are renumbered gap-free (videos/audios are never dropped).

Resizing is ComfyUI's ``common_upscale`` + PIL LANCZOS path down to the uint8
round-trip, so a reference image encodes bit-identically to the reference node.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Iterable

import torch

log = logging.getLogger(__name__)

CANVAS_MULTIPLE = 32
REF_IMAGE_SHORT_EDGE = 2048
#: reference-video canvas: 768 short edge, 768*1344 area cap (official node)
VIDEO_SHORT_EDGE = 768
VIDEO_MAX_PIXELS = VIDEO_SHORT_EDGE * 1344
REFERENCE_FPS = 24
AUDIO_SAMPLE_RATE = 32000
#: audio VAE hop: the encoder sees a whole number of 800-sample latent frames
AUDIO_HOP = 800
#: at/above this the anchor is pinned untouched (ComfyUI's default 0.999 write)
HARD_KEYFRAME_AUG = 0.9985

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
_VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v", ".mpg", ".mpeg"}
_AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac", ".wma"}
_MATERIAL_KEYS = {"image", "video", "audio", "text", "file", "name", "subfolder",
                  "frame_index", "noise_aug", "fit", "index"}
#: spec kind -> (accepted name keys, accepted suffixes, what the caller asked for)
_SPEC_FILES = {
    "reference": (("image", "file", "name"), _IMAGE_SUFFIXES, "a still image"),
    "reference_video": (("video", "file", "name"), _VIDEO_SUFFIXES, "a video file"),
    "reference_audio": (("audio", "file", "name"), _AUDIO_SUFFIXES, "an audio file"),
}
#: keyframe mode -> (accepted name keys, accepted suffixes, what is wanted)
_KEYFRAME_FILES = {
    "image": (("image", "file", "name"), _IMAGE_SUFFIXES, "a still image"),
    "video": (("video", "file", "name"), _VIDEO_SUFFIXES, "a video file"),
    "audio": (("audio", "file", "name"), _AUDIO_SUFFIXES, "an audio file"),
}
#: a text anchor becomes one ``[Shot N]`` prompt line; keep it to a paragraph
MAX_KEYFRAME_TEXT = 2000


# --------------------------------------------------------------------------- #
# uploaded files
# --------------------------------------------------------------------------- #

def _material_name(spec: dict[str, Any], where: str, keys: tuple[str, ...]) -> str:
    name = next((spec.get(key) for key in keys if spec.get(key)), None)
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{where} needs a {keys[0]} file name")
    return name.strip()


def _material_subfolder(spec: dict[str, Any], where: str) -> str:
    subfolder = spec.get("subfolder") or ""
    if not isinstance(subfolder, str):
        raise ValueError(f"{where}.subfolder must be a string")
    parts = Path(subfolder).parts
    if Path(subfolder).is_absolute() or ".." in parts:
        raise ValueError(f"{where}.subfolder must stay inside the upload directory")
    return subfolder


def resolve_upload(root: Path, name: str, subfolder: str = "") -> Path:
    """Resolve an uploaded file under ``root`` (no escapes, must exist)."""
    root = Path(root).resolve()
    candidate = (root / subfolder / Path(name).name).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"material path escapes the upload directory: {name}") from exc
    if not candidate.is_file():
        raise ValueError(
            f"material file not found: {name!r}"
            + (f" (subfolder {subfolder!r})" if subfolder else "")
            + "; upload it through POST /upload/image first"
        )
    return candidate


def fingerprint_file(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    stat = path.stat()
    return {"sha256": digest.hexdigest(), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _parse_keyframe(spec: dict[str, Any], root: Path, index: int) -> dict[str, Any]:
    """One keyframe spec: ``image`` / ``video`` / ``audio`` / ``text``, one only."""
    where = f"keyframe[{index}]"
    if not isinstance(spec, dict):
        raise ValueError(f"{where} must be an object")
    unknown = sorted(key for key in spec if key not in _MATERIAL_KEYS)
    if unknown:
        raise ValueError(f"{where} has unsupported field(s): {', '.join(unknown)}")
    modes = [mode for mode in (*_KEYFRAME_FILES, "text") if spec.get(mode)]
    if len(modes) != 1:
        raise ValueError(
            f"{where} needs exactly one of `image`, `video`, `audio`, `text`"
            + (f", got {', '.join(modes)}" if modes else ""))
    mode = modes[0]
    entry: dict[str, Any] = {"mode": mode}
    if mode == "text":
        text = spec["text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{where}.text must be a non-empty string")
        text = text.strip()
        if len(text) > MAX_KEYFRAME_TEXT:
            raise ValueError(f"{where}.text exceeds {MAX_KEYFRAME_TEXT} characters")
        entry["text"] = text
        entry["sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        entry["name"] = "text:" + entry["sha256"][:12]
    else:
        name_keys, suffixes, wanted = _KEYFRAME_FILES[mode]
        name = _material_name(spec, where, name_keys)
        if Path(name).suffix.lower() not in suffixes:
            raise ValueError(f"{where}.{name_keys[0]} must be {wanted}, got {name!r}")
        subfolder = _material_subfolder(spec, where)
        path = resolve_upload(root, name, subfolder)
        entry.update({
            "name": Path(name).name,
            "subfolder": subfolder,
            "path": str(path),
            **fingerprint_file(path),
        })
    frame_index = spec.get("frame_index", 0)
    if isinstance(frame_index, bool) or not isinstance(frame_index, int):
        raise ValueError(f"{where}.frame_index must be an integer")
    entry["frame_index"] = frame_index
    noise_aug = spec.get("noise_aug", 1.0)
    if isinstance(noise_aug, bool) or not isinstance(noise_aug, (int, float)) \
            or not 0.0 <= float(noise_aug) <= 1.0:
        raise ValueError(f"{where}.noise_aug must be a number in [0, 1]")
    entry["noise_aug"] = float(noise_aug)
    fit = spec.get("fit") or "center"
    if fit not in ("center", "stretch"):
        raise ValueError(f"{where}.fit must be 'center' or 'stretch'")
    entry["fit"] = "center" if fit == "center" else "disabled"
    # pack slot id (per material kind) — the director's anchor sort key is
    # ``(frame_idx, index)``; absent ids fall back to the payload position
    slot = spec.get("index")
    if slot is not None:
        if isinstance(slot, bool) or not isinstance(slot, int):
            raise ValueError(f"{where}.index must be an integer")
        entry["index"] = slot
    return entry


def parse_specs(
    specs: Iterable[dict[str, Any]] | None,
    root: Path,
    *,
    kind: str = "reference",
) -> list[dict[str, Any]]:
    """Validate upload references and attach content fingerprints.

    ``kind`` is ``keyframe`` / ``reference`` (images), ``reference_video`` or
    ``reference_audio``; a keyframe names exactly one of ``image`` / ``video`` /
    ``audio`` / ``text`` plus ``frame_index`` / ``noise_aug`` / ``fit``, while a
    reference video may name an explicit ``audio`` soundtrack next to the file.
    """
    if not specs:
        return []
    if kind == "keyframe":
        return [_parse_keyframe(spec, root, index) for index, spec in enumerate(specs)]
    if kind not in _SPEC_FILES:
        raise ValueError(f"unknown material kind {kind!r}")
    name_keys, suffixes, wanted = _SPEC_FILES[kind]
    out: list[dict[str, Any]] = []
    for index, spec in enumerate(specs):
        where = f"{kind}[{index}]"
        if not isinstance(spec, dict):
            raise ValueError(f"{where} must be an object")
        unknown = sorted(key for key in spec if key not in _MATERIAL_KEYS)
        if unknown:
            raise ValueError(f"{where} has unsupported field(s): {', '.join(unknown)}")
        name = _material_name(spec, where, name_keys)
        if Path(name).suffix.lower() not in suffixes:
            raise ValueError(f"{where}.{name_keys[0]} must be {wanted}, got {name!r}")
        subfolder = _material_subfolder(spec, where)
        path = resolve_upload(root, name, subfolder)
        entry: dict[str, Any] = {
            "name": Path(name).name,
            "subfolder": subfolder,
            "path": str(path),
            **fingerprint_file(path),
        }
        if kind == "reference_video":
            soundtrack = spec.get("audio")
            if soundtrack is not None:
                if not isinstance(soundtrack, str) or not soundtrack.strip():
                    raise ValueError(f"{where}.audio must be an audio file name")
                if Path(soundtrack).suffix.lower() not in _AUDIO_SUFFIXES:
                    raise ValueError(f"{where}.audio must be an audio file, got {soundtrack!r}")
                audio_path = resolve_upload(root, soundtrack, subfolder)
                entry["audio_name"] = Path(soundtrack).name
                entry["audio_path"] = str(audio_path)
                entry["audio_sha256"] = fingerprint_file(audio_path)["sha256"]
        out.append(entry)
    return out


# --------------------------------------------------------------------------- #
# pixels: ComfyUI's LoadImage -> common_upscale(lanczos)
# --------------------------------------------------------------------------- #

def load_image(path: str | Path) -> torch.Tensor:
    """Image file -> ``[1, H, W, 3]`` float32 in [0, 1] (RGB, raw pixels).

    The director reads references with ``Image.open(path).convert("RGB")``
    without honouring EXIF orientation, so a phone JPEG is used exactly as the
    stored raster lies — matching it is what keeps the anchor pixels identical.
    """
    import numpy as np
    from PIL import Image

    with Image.open(path) as handle:
        image = handle.convert("RGB")
        array = np.asarray(image, dtype=np.uint8)
    return torch.from_numpy(array.astype(np.float32) / 255.0).unsqueeze(0)


def _lanczos(image: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """ComfyUI's ``lanczos``: ``[B, C, H, W]`` -> quantise, PIL resize, NCHW."""
    import numpy as np
    from PIL import Image

    samples = image.movedim(1, -1)  # NHWC for PIL
    arrays = np.clip(255.0 * samples.detach().cpu().numpy(), 0, 255).astype(np.uint8)
    resized = [
        np.asarray(Image.fromarray(sample).resize((width, height), resample=Image.Resampling.LANCZOS))
        for sample in arrays
    ]
    stacked = np.stack(resized).astype(np.float32) / 255.0
    return torch.from_numpy(stacked).movedim(-1, 1).to(image.dtype)


def resize_image(image: torch.Tensor, width: int, height: int, crop: str = "disabled") -> torch.Tensor:
    """``[B, H, W, C]`` in [0, 1] -> ``[B, height, width, C]``, ComfyUI semantics."""
    width, height = int(width), int(height)
    samples = image
    # common_upscale works in [B, C, H, W]
    samples = samples.movedim(-1, 1)
    if crop == "center":
        old_width, old_height = samples.shape[-1], samples.shape[-2]
        old_aspect = old_width / old_height
        new_aspect = width / height
        x = y = 0
        if old_aspect > new_aspect:
            x = round((old_width - old_width * (new_aspect / old_aspect)) / 2)
        elif old_aspect < new_aspect:
            y = round((old_height - old_height * (old_aspect / new_aspect)) / 2)
        samples = samples.narrow(-2, y, old_height - y * 2).narrow(-1, x, old_width - x * 2)
    return _lanczos(samples, width, height).movedim(1, -1)


def to_vae_pixels(image: torch.Tensor) -> torch.Tensor:
    """``[B, H, W, C]`` in [0, 1] -> ``[B, 3, T, H, W]`` in [-1, 1]."""
    samples = image[..., :3].movedim(-1, 1) * 2.0 - 1.0
    if samples.ndim == 4:
        samples = samples.unsqueeze(2)
    return samples.contiguous()


# --------------------------------------------------------------------------- #
# prompt tags
# --------------------------------------------------------------------------- #

def referenced_indices(prompt: str, token: str) -> set[int]:
    """0-based indices the prompt names as ``<Token N>`` (official spelling)."""
    if not prompt:
        return set()
    return {
        int(match.group(1)) - 1
        for match in re.finditer(rf"<{token}\s+(\d+)\s*>", prompt, re.IGNORECASE)
        if int(match.group(1)) >= 1
    }


def filter_and_renumber(
    prompt: str,
    refs: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]], int]:
    """Keep the references ``<Picture N>`` names and renumber them gap-free.

    Same contract as the director: an un-referenced material must not influence
    the run, and the model's ``<Picture N>`` numbering has to line up with the
    payload. Tags naming a dropped material are left as typed (the model then
    surfaces them as missing).
    """
    if not refs:
        return prompt, refs, 0
    named = referenced_indices(prompt, "Picture")
    kept = [ref for index, ref in enumerate(refs) if index in named]
    dropped = len(refs) - len(kept)
    if not dropped:
        return prompt, kept, 0
    rank = {old: new for new, old in enumerate(index for index in range(len(refs)) if index in named)}

    def repl(match: re.Match[str]) -> str:
        new = rank.get(int(match.group(1)) - 1)
        return f"<Picture {new + 1}>" if new is not None else match.group(0)

    prompt = re.sub(r"<Picture\s+(\d+)\s*>", repl, prompt, flags=re.IGNORECASE)
    return prompt, kept, dropped


# --------------------------------------------------------------------------- #
# preparation (no model)
# --------------------------------------------------------------------------- #

def reference_size(
    width: int, height: int, canvas_width: int, canvas_height: int,
    ref_image_size: str,
) -> tuple[int, int]:
    """Reference-image fit, identical to the director's still-image rule.

    ``"match"`` fits the canvas area; anything else (``"max"`` after the API's
    normalisation, see ``api._ref_image_size``) is the short-edge cap — the same
    ``if match … else short_edge`` split as ``director/batch_prepare.py``.
    """
    if ref_image_size == "match":
        scale = min(1.0, ((canvas_width * canvas_height) / (width * height)) ** 0.5)
    else:
        scale = min(1.0, REF_IMAGE_SHORT_EDGE / min(width, height))
    tw = max(CANVAS_MULTIPLE, round(width * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    th = max(CANVAS_MULTIPLE, round(height * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
    return tw, th


def prepare_references(
    specs: list[dict[str, Any]],
    *,
    canvas_width: int,
    canvas_height: int,
    ref_image_size: str = "match",
) -> list[dict[str, Any]]:
    """Reference image files -> DiT blocks with their own latent grid."""
    blocks = []
    for spec in specs:
        image = load_image(spec["path"])
        height, width = int(image.shape[1]), int(image.shape[2])
        tw, th = reference_size(width, height, canvas_width, canvas_height, ref_image_size)
        resized = resize_image(image[:1], tw, th, "disabled")
        # declared dims come from the pixels the VAE actually gets (r167)
        rh, rw = int(resized.shape[1]), int(resized.shape[2])
        blocks.append({
            "kind": "image",
            "name": spec.get("name"),
            "latent_h": rh // 16,
            "latent_w": rw // 16,
            "latent": None,
            # r2v: the VAE sees the fitted canvas pixels, the Qwen vision tower
            # sees the native image (director/batch_prepare.py:486 passes
            # ``img[:1, ..., :3]``); both kept until used, then dropped
            "_image": image[:1, ..., :3],
            "_pixels": to_vae_pixels(resized),
            "_sha256": spec["sha256"],
        })
    return blocks


def _anchor_slot(spec: dict[str, Any], anchors: list[dict[str, Any]]) -> int:
    """Director fallback for the anchor sort id: the payload position."""
    slot = spec.get("index")
    return int(slot) if slot is not None else len(anchors)


def prepare_keyframes(
    specs: list[dict[str, Any]],
    *,
    canvas_width: int,
    canvas_height: int,
    frame_count: int,
    audio_t: int = 0,
    keyframe_offset: int = 0,
    fps: float = REFERENCE_FPS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Keyframe files -> anchors on the segment's sample timeline.

    ``frame_index`` counts export frames; the sample timeline starts
    ``keyframe_offset`` frames earlier (the pinned head). Returns the accepted
    anchors, the ones that fell outside the segment (dropped, not fatal), and
    the text guides (resolved to the sample timeline, appended to the prompt
    later — H3 carries text as prompt time codes, not as a latent).

    AddGuide semantics per mode: an image anchors one frame; a clip is loaded
    at the timeline's long edge at ``fps`` (the director's clip loader), its
    length is what the container says (padded with the last frame, capped by
    the room left), cropped to ``17k+5`` frames (first frame only below 5); an
    audio anchor keeps ``max_rt = floor(audio_t - FRAME_RESCALE * resolved)``
    audio-latent frames. Anchors come back sorted by ``(frame, index)`` — the
    director's ``(frame_idx, index)`` order — ties keeping payload order.
    """
    anchors: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    texts: list[dict[str, Any]] = []
    shift = max(0, int(keyframe_offset or 0))
    for spec in specs:
        resolved = int(spec["frame_index"])
        if resolved < 0:
            resolved = frame_count + resolved
        elif shift:
            resolved += shift
        if resolved < 0 or resolved >= frame_count:
            dropped.append({"name": spec["name"], "mode": spec.get("mode", "image"),
                            "frame_index": spec["frame_index"],
                            "resolved": resolved, "reason": "outside the segment"})
            continue
        mode = spec.get("mode", "image")
        aug = float(spec.get("noise_aug", 1.0))
        if mode == "text":
            texts.append({"resolved": resolved, "text": spec["text"],
                          "name": spec["name"], "sha256": spec["sha256"]})
            continue
        if mode == "audio":
            from .models.dit import FRAME_RESCALE

            max_rt = int(math.floor(int(audio_t) - FRAME_RESCALE * resolved))
            if audio_t <= 0 or max_rt < 1:
                dropped.append({"name": spec["name"], "mode": mode,
                                "frame_index": spec["frame_index"],
                                "resolved": resolved,
                                "reason": "past the end of the audio track"})
                continue
            try:
                waveform = decode_audio(spec["path"], required=True)
            except Exception as exc:  # a broken upload must not kill the run
                dropped.append({"name": spec["name"], "mode": mode,
                                "frame_index": spec["frame_index"],
                                "resolved": resolved, "reason": f"undecodable audio ({exc})"})
                continue
            anchors.append({
                "resolved_frame_index": resolved,
                "latent": None,
                "audio_latent": None,
                "_kind": "audio",
                "_sha256": spec["sha256"],
                "_waveform": waveform,
                "_max_audio_rt": max_rt,
                "_index": _anchor_slot(spec, anchors),
            })
            continue

        if mode == "video":
            room = frame_count - resolved
            # director `_keyframe_clip_frames`: the clip keeps its own length
            # (capped by the room left); metadata-less clips fall back to the room
            take = room
            clip_len = clip_frame_count(spec["path"], fps)
            if clip_len > 0:
                take = min(room, clip_len)
            try:
                raw = decode_video_frames(spec["path"], limit=take,
                                          frame_rate=fps, pad=True)
                # director's add-guide clip load: long edge first, canvas second
                raw = _resize_clip_long_edge(raw, max(int(canvas_width), int(canvas_height)))
            except Exception as exc:  # a broken upload must not kill the run
                dropped.append({"name": spec["name"], "mode": mode,
                                "frame_index": spec["frame_index"],
                                "resolved": resolved, "reason": f"undecodable clip ({exc})"})
                continue
            n = int(raw.shape[0])
            n = 1 if n < 5 else 17 * ((n - 5) // 17) + 5
            try:
                frames = _resize_frames(raw[:n], canvas_width, canvas_height, spec["fit"])
            finally:
                del raw
            anchor = {
                "resolved_frame_index": resolved,
                "image": frames[:1].float().div_(255.0),
                "latent": None,
                "_kind": "video",
                "_sha256": spec["sha256"],
                "_fit": spec["fit"],
                "_path": spec["path"],
                "_frames": frames,
                "_n_frames": n,
            }
        else:
            anchor = {
                "resolved_frame_index": resolved,
                "image": resize_image(
                    load_image(spec["path"])[:1], canvas_width, canvas_height, spec["fit"]),
                "latent": None,
                "_kind": "image",
                "_sha256": spec["sha256"],
                "_fit": spec["fit"],
            }
        if 0.0 <= aug < HARD_KEYFRAME_AUG:
            anchor["_noise_aug"] = aug
        anchor["_index"] = _anchor_slot(spec, anchors)
        anchors.append(anchor)
    # the director sorts the add-guide list by (frame_idx, pack index); the pack
    # index is per material kind, so an image and a clip on the same frame order
    # by their own slot ids, not by payload order
    anchors.sort(key=lambda anchor: (anchor["resolved_frame_index"], anchor["_index"]))
    return anchors, dropped, texts


def soften_keyframe_latent(latent: torch.Tensor, aug: float, frame_idx: int) -> torch.Tensor:
    """``aug*latent + (1-aug)*noise``, noise seeded from the frame index."""
    aug = max(0.0, min(1.0, float(aug)))
    if aug >= HARD_KEYFRAME_AUG:
        return latent
    generator = torch.Generator(device=latent.device)
    generator.manual_seed(0x5EED + int(frame_idx) * 7919)
    noise = torch.randn(latent.shape, generator=generator, device=latent.device, dtype=torch.float32)
    mixed = latent.to(torch.float32) * aug + noise * (1.0 - aug)
    return mixed.to(latent.dtype)


def anchor_pixels(image: torch.Tensor) -> torch.Tensor:
    """A prepared anchor image -> ``[1, 3, 1, H, W]`` in [-1, 1]."""
    return to_vae_pixels(image[:1])


# --------------------------------------------------------------------------- #
# reference videos and audios
# --------------------------------------------------------------------------- #

def adapt_canvas(width: int, height: int) -> tuple[int, int]:
    """768-short-edge canvas with 768*1344 area cap, per-axis round to 32."""
    ratio = width / height
    if ratio >= 1.0:
        nom_w, nom_h = VIDEO_SHORT_EDGE * ratio, VIDEO_SHORT_EDGE
    else:
        nom_w, nom_h = VIDEO_SHORT_EDGE, VIDEO_SHORT_EDGE / ratio
    if nom_w * nom_h > VIDEO_MAX_PIXELS:
        s = math.sqrt(VIDEO_MAX_PIXELS / (nom_w * nom_h))
        nom_w, nom_h = nom_w * s, nom_h * s
    return (max(CANVAS_MULTIPLE, round(nom_w / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
            max(CANVAS_MULTIPLE, round(nom_h / CANVAS_MULTIPLE) * CANVAS_MULTIPLE))


def _resample(waveform: torch.Tensor, orig_freq: int, new_freq: int) -> torch.Tensor:
    """ComfyUI's ``comfy.audio.resample``: bandlimited sinc along the last dim.

    Ported verbatim so a reference soundtrack is resampled to the VAE rate with
    the same kernel as the reference node (torchaudio's hann-windowed sinc).
    """
    import numpy as np

    if orig_freq <= 0 or new_freq <= 0:
        raise ValueError("Sample rates must be positive")
    if orig_freq == new_freq:
        return waveform
    orig_freq, new_freq = int(orig_freq), int(new_freq)
    lowpass_filter_width, rolloff = 6, 0.99
    divisor = math.gcd(orig_freq, new_freq)
    orig_freq //= divisor
    new_freq //= divisor
    base_freq = min(orig_freq, new_freq) * rolloff
    width = math.ceil(lowpass_filter_width * orig_freq / base_freq)
    idx = torch.arange(-width, width + orig_freq, dtype=waveform.dtype)[None, None] / orig_freq
    t = torch.arange(0, -new_freq, -1, dtype=waveform.dtype)[:, None, None] / new_freq + idx
    t = (t * base_freq).clamp_(-lowpass_filter_width, lowpass_filter_width)
    window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t = t * math.pi
    kernel = torch.where(t == 0, 1.0, t.sin() / t)
    kernel = kernel * (window * (base_freq / orig_freq))

    shape = waveform.shape
    length = shape[-1]
    flat = waveform.reshape(-1, length)
    flat = torch.nn.functional.pad(flat, (width, width + orig_freq))
    output = torch.nn.functional.conv1d(flat[:, None], kernel, stride=orig_freq)
    output = output.transpose(1, 2).reshape(flat.shape[0], -1)
    target = math.ceil(np.float32(new_freq * length / orig_freq))
    output = output[..., :target]
    return output.reshape(*shape[:-1], output.shape[-1])


def _audio_to_vae(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
    """Native-rate waveform -> the VAE's stereo 32 kHz input.

    Mono is replicated; extra channels are dropped; the length is centre-cropped
    to a whole 800-sample hop exactly like ``VAE.vae_encode_crop_pixels`` does
    for the audio VAE (``downscale_ratio`` 800), then the encoder zero-pads.
    """
    if waveform.shape[0] != 1:
        waveform = waveform[:1]
    channels = int(waveform.shape[1])
    if channels == 1:
        waveform = waveform.repeat(1, 2, 1)
    elif channels > 2:
        waveform = waveform[:, :2]
    waveform = waveform.float()
    if int(sample_rate) != AUDIO_SAMPLE_RATE:
        waveform = _resample(waveform, int(sample_rate), AUDIO_SAMPLE_RATE)
    length = int(waveform.shape[-1])
    if length % AUDIO_HOP:
        keep = (length // AUDIO_HOP) * AUDIO_HOP
        offset = (length % AUDIO_HOP) // 2
        waveform = waveform[..., offset:offset + keep]
    return waveform.contiguous()


def decode_video_frames(
    path: str | Path,
    limit: int | None = None,
    *,
    frame_rate: float = REFERENCE_FPS,
    pad: bool = False,
) -> torch.Tensor:
    """Video file -> RGB frames at ``frame_rate`` (timeline rate), uint8 ``[T,H,W,3]``.

    Frames are nearest-index resampled from the stream's own rate, exactly like
    the director's ``load_video_resampled`` (``round(i / frame_rate * native)``);
    only enough frames for the caller's ``limit`` are converted, so a long
    reference never materializes in full. ``pad`` fills indices past the end of
    the clip with the last decoded frame — the director's reader does the same,
    so a clip shorter than the segment still yields ``limit`` frames.
    """
    import av

    frame_rate = float(frame_rate or REFERENCE_FPS)
    cap = None if limit is None else max(1, int(limit))
    frames: list[Any] = []
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"reference video has no video stream: {path}")
        stream = container.streams.video[0]
        rate = stream.average_rate or getattr(stream, "guessed_rate", None)
        try:
            rate = float(rate) if rate else 0.0
        except (TypeError, ValueError):
            rate = 0.0
        if rate <= 0:
            rate = frame_rate
        # same expression as the director's ``round(i / frame_rate * native)``:
        # folding it into one step multiplier re-rounds the .5 ties differently
        def source_index_for(index: int) -> int:
            return int(round(index / frame_rate * rate))

        out_index = 0
        source_index = 0
        for frame in container.decode(stream):
            while source_index_for(out_index) < source_index:
                out_index += 1
            while source_index_for(out_index) == source_index:
                frames.append(frame.to_ndarray(format="rgb24"))
                out_index += 1
                if cap is not None and len(frames) >= cap:
                    break
            if cap is not None and len(frames) >= cap:
                break
            source_index += 1
    if not frames:
        raise ValueError(f"reference video decoded no frames: {path}")
    if pad and cap is not None and len(frames) < cap:
        frames.extend([frames[-1]] * (cap - len(frames)))
    import numpy as np

    return torch.from_numpy(np.stack(frames, axis=0))


def _snap_canvas_dim(value: int, stride: int = CANVAS_MULTIPLE) -> int:
    """Director ``snap_dimension``: nearest multiple of ``stride``, at least one."""
    return max(stride, int(round(value / stride)) * stride)


def clip_load_dims(source_width: int, source_height: int, long_edge: int) -> tuple[int, int]:
    """Director ``resolve_output_dimensions(mode="long_edge")`` for clip loads."""
    if source_width <= 0 or source_height <= 0:
        return CANVAS_MULTIPLE, CANVAS_MULTIPLE
    if max(source_width, source_height) <= long_edge:
        return _snap_canvas_dim(source_width), _snap_canvas_dim(source_height)
    scale = long_edge / max(source_width, source_height)
    return (_snap_canvas_dim(int(round(source_width * scale))),
            _snap_canvas_dim(int(round(source_height * scale))))


def _resize_clip_long_edge(frames: torch.Tensor, long_edge: int) -> torch.Tensor:
    """``[T, H, W, 3]`` uint8 -> the director's clip load resolution.

    The director's ``load_video_resampled`` lands a keyframe clip on the
    timeline's long edge first (BOX while shrinking, LANCZOS while enlarging)
    and only then fits it to the segment canvas. Going straight from native
    pixels to the canvas lands on different pixels whenever the material was
    not authored at the canvas size.
    """
    import numpy as np
    from PIL import Image

    height, width = int(frames.shape[1]), int(frames.shape[2])
    out_w, out_h = clip_load_dims(width, height, int(long_edge))
    if (out_w, out_h) == (width, height):
        return frames
    resample = (Image.Resampling.BOX if out_w < width or out_h < height
                else Image.Resampling.LANCZOS)
    resized = [
        np.asarray(Image.fromarray(sample).resize((out_w, out_h), resample=resample))
        for sample in frames[..., :3].numpy()
    ]
    return torch.from_numpy(np.stack(resized, axis=0))


def clip_frame_count(path: str | Path, frame_rate: float = REFERENCE_FPS) -> int:
    """Director ``_keyframe_clip_frames`` container branch: clip length on the
    timeline grid (``round(native frames * frame_rate / native fps)``).

    The pack's keyframe rows carry no frame count / duration, so the director
    ends up here too. ``0`` means the container cannot say — the caller then
    falls back to what is left of the segment (the director does the same).
    """
    import av

    frame_rate = float(frame_rate or REFERENCE_FPS)
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                return 0
            stream = container.streams.video[0]
            native = stream.average_rate or getattr(stream, "guessed_rate", None)
            try:
                native = float(native) if native else 0.0
            except (TypeError, ValueError):
                native = 0.0
            count = int(getattr(stream, "frames", 0) or 0)
            if count <= 0:
                duration = 0.0
                if getattr(stream, "duration", None):
                    duration = float(stream.duration) * float(stream.time_base)
                if duration <= 0 and getattr(container, "duration", None):
                    duration = float(container.duration) / 1_000_000.0
                if duration > 0 and native > 0:
                    count = int(round(duration * native))
            if count <= 0:
                return 0
            if native > 0 and abs(native - frame_rate) > 0.5:
                count = max(1, int(round(count * frame_rate / native)))
            return count
    except Exception:
        return 0


def decode_audio(path: str | Path, *, required: bool = False) -> torch.Tensor | None:
    """Audio file (or a video's container) -> ``[1, C, L]`` float32 at 32 kHz.

    Returns ``None`` when the file has no audio stream and ``required`` is
    false (an auto-extracted video soundtrack is optional).
    """
    import av
    import numpy as np

    chunks: list[Any] = []
    sample_rate = 0
    with av.open(str(path)) as container:
        if not container.streams.audio:
            if required:
                raise ValueError(f"reference audio has no audio stream: {path}")
            return None
        stream = container.streams.audio[0]
        sample_rate = int(stream.codec_context.sample_rate or AUDIO_SAMPLE_RATE)
        for frame in container.decode(stream):
            chunks.append(frame.to_ndarray().astype(np.float32, copy=False))
    if not chunks:
        if required:
            raise ValueError(f"reference audio decoded no samples: {path}")
        return None
    data = np.concatenate(chunks, axis=1) if len(chunks) > 1 else chunks[0]
    if data.ndim == 1:
        data = data[None, :]
    waveform = torch.from_numpy(np.ascontiguousarray(data)).unsqueeze(0)
    return _audio_to_vae(waveform, sample_rate)


def _resize_frames(
    frames: torch.Tensor, width: int, height: int, crop: str = "disabled",
) -> torch.Tensor:
    """``[T, H, W, 3]`` uint8 -> ``[T, height, width, 3]`` uint8 (LANCZOS)."""
    samples = frames[..., :3].float() / 255.0
    out = resize_image(samples, int(width), int(height), crop)
    return out.mul_(255.0).round_().clamp_(0.0, 255.0).to(torch.uint8)


def frames_to_vae_pixels(frames: torch.Tensor) -> torch.Tensor:
    """``[T, H, W, C]`` uint8 -> ``[1, 3, T, H, W]`` uint8 (converted on the card)."""
    return frames[..., :3].movedim(-1, 0).unsqueeze(0).contiguous()


def prepare_reference_videos(
    specs: list[dict[str, Any]],
    *,
    frame_count: int,
    canvas_width: int,
    canvas_height: int,
    fps: float = REFERENCE_FPS,
) -> list[dict[str, Any]]:
    """Reference video files -> decoded frames, Qwen sampling and audio tracks.

    Same geometry as the director: the clip is loaded at the timeline's long
    edge first and *then* fitted to the 768-short-edge canvas, so the loaded
    size — not the native size — decides the VAE grid (an HD clip ends at
    ~832×480, not 1344×768). It is resampled to ``frame_count`` frames at
    ``fps`` and a short clip is padded with its last frame, exactly like
    ``load_reference_video_clip``. The frames are the VAE's input (resized
    uint8); ``_qwen`` is the 2 fps sample of the long-edge frames (the director
    hands the vision tower the loaded tensor, not the canvas fit), with the
    per-block timestamps ComfyUI emits. Audio is the explicit soundtrack when
    given, else the container's own track (silently absent if there is none).
    """
    long_edge = max(int(canvas_width), int(canvas_height))
    blocks: list[dict[str, Any]] = []
    for spec in specs:
        raw = decode_video_frames(spec["path"], limit=frame_count,
                                  frame_rate=fps, pad=True)
        raw = _resize_clip_long_edge(raw, long_edge)
        height, width = int(raw.shape[1]), int(raw.shape[2])
        canvas_w, canvas_h = adapt_canvas(width, height)
        if width * height < canvas_w * canvas_h:
            canvas_w = max(CANVAS_MULTIPLE, round(width / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            canvas_h = max(CANVAS_MULTIPLE, round(height / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        n = int(raw.shape[0])
        if n > frame_count:
            n = int(frame_count)
        if n < 5:
            raise ValueError(
                f"reference video {spec['name']} has {n} frames at {fps:g} fps; "
                "H3 reference videos need at least 5 (~0.2s)")
        while n % 17 != 5:
            n -= 1
        loaded = raw[:n]
        frames = _resize_frames(loaded, canvas_w, canvas_h)

        # Qwen sees 2 fps of the long-edge load; the tokenizer repeat-pads an
        # odd sample count to whole temporal blocks
        sample_idx = list(range(0, n, REFERENCE_FPS // 2))
        qwen = loaded[sample_idx].float().div_(255.0)
        timestamps = [index / 2.0 for index in range(len(sample_idx))]
        if len(timestamps) % 2:
            qwen = torch.cat([qwen, qwen[-1:]], dim=0)
            timestamps = timestamps + [timestamps[-1]]
        del raw, loaded
        explicit = spec.get("audio_path")
        waveform = decode_audio(explicit or spec["path"], required=explicit is not None)
        blocks.append({
            "kind": "video",
            "name": spec["name"],
            "latent_h": canvas_h // 16,
            "latent_w": canvas_w // 16,
            "latent_t": None,
            "ref_audio_t": 0,
            "latent": None,
            "audio_latent": None,
            "_pixels": frames,
            "_qwen": qwen,
            "_timestamps": timestamps,
            "_waveform": waveform,
            "_sha256": spec["sha256"],
            "_audio_sha256": spec.get("audio_sha256"),
        })
    return blocks


def prepare_reference_audios(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Standalone audio files -> VAE-ready stereo waveforms."""
    blocks: list[dict[str, Any]] = []
    for spec in specs:
        waveform = decode_audio(spec["path"], required=True)
        blocks.append({
            "kind": "audio",
            "name": spec["name"],
            "ref_audio_t": 0,
            "audio_latent": None,
            "_waveform": waveform,
            "_sha256": spec["sha256"],
            "_audio_sha256": spec["sha256"],
        })
    return blocks



# --------------------------------------------------------------------------- #
# VAE encoding
# --------------------------------------------------------------------------- #

#: Global disk layer under the in-process cache (see ``h3svc.refcache``). The
#: keys are built here so probe / encode / store cannot drift apart.

def ref_disk_key(tag: dict, sha256: str, canvas_width: int, canvas_height: int,
                 ref_image_size: Any) -> str:
    from . import refcache

    return refcache.entry_key("ref", sha256, int(canvas_width), int(canvas_height),
                              str(ref_image_size), tag)


def keyframe_disk_key(tag: dict, sha256: str, canvas_width: int,
                      canvas_height: int) -> str:
    from . import refcache

    return refcache.entry_key("kf", sha256, int(canvas_width), int(canvas_height), tag)


def probe_disk(
    store: Any,
    tag: dict,
    ref_blocks: list[dict[str, Any]],
    anchors: list[dict[str, Any]],
    *,
    canvas_width: int,
    canvas_height: int,
    ref_image_size: Any,
) -> int:
    """Attach globally cached latents **before the VAE is loaded**.

    Hits are parked on ``_disk_latent`` (CPU fp32); ``encode_references`` /
    ``encode_keyframes`` move them to the encoder's device and only the misses
    ever bring the encoder onto a card.  Keyframe entries hold the *raw*
    encode: noise augmentation stays per-anchor and is applied after the load.
    """
    if store is None:
        return 0
    hits = 0
    for block in ref_blocks:
        if block.get("latent") is not None:
            continue
        key = ref_disk_key(tag, block["_sha256"], canvas_width, canvas_height,
                           ref_image_size)
        found = store.get(key)
        if found is not None:
            block["_disk_latent"] = found
            block["_disk_key"] = key
            hits += 1
    for anchor in anchors:
        if anchor.get("_kind") != "image" or anchor.get("latent") is not None:
            continue
        key = keyframe_disk_key(tag, anchor["_sha256"], canvas_width, canvas_height)
        found = store.get(key)
        if found is not None:
            anchor["_disk_latent"] = found
            anchor["_disk_key"] = key
            hits += 1
    return hits


class MaterialLatentCache:
    """Bounded per-process cache of encoded latents (CPU fp32 tensors).

    The VAE encoder costs a 361 MB weight move per residency, so a run that
    reuses the same reference across segments should only pay for the encode
    once. Latents are tiny (a 2048x2048 still is ~1.6 MB) and stay on the host;
    the sampler moves the few rows it needs each step anyway. Both the entry
    count and the total bytes are bounded, least-recently-used evicted first.
    """

    def __init__(self, capacity: int = 64, max_bytes: int = 512 << 20) -> None:
        self.capacity = max(1, int(capacity))
        self.max_bytes = max(0, int(max_bytes))
        self._items: OrderedDict[tuple, torch.Tensor] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    @staticmethod
    def _size(value: torch.Tensor) -> int:
        return int(value.numel()) * int(value.element_size())

    def configure(self, capacity: int, max_bytes: int) -> None:
        with self._lock:
            self.capacity = max(1, int(capacity))
            self.max_bytes = max(0, int(max_bytes))
            self._trim()

    def _trim(self) -> None:
        while self._items and (
            len(self._items) > self.capacity or self._bytes > self.max_bytes
        ):
            _, dropped = self._items.popitem(last=False)
            self._bytes -= self._size(dropped)

    def get(self, key: tuple) -> torch.Tensor | None:
        with self._lock:
            value = self._items.get(key)
            if value is not None:
                self._items.move_to_end(key)
            return value

    def put(self, key: tuple, value: torch.Tensor) -> None:
        size = self._size(value)
        with self._lock:
            old = self._items.pop(key, None)
            if old is not None:
                self._bytes -= self._size(old)
            self._items[key] = value
            self._items.move_to_end(key)
            self._bytes += size
            self._trim()

    def __len__(self) -> int:
        return len(self._items)

    def clear(self) -> int:
        """Drop every cached latent; returns how many entries were freed."""
        with self._lock:
            count = len(self._items)
            self._items.clear()
            self._bytes = 0
            return count


def encode_references(
    video_vae,
    blocks: list[dict[str, Any]],
    *,
    canvas_width: int,
    canvas_height: int,
    ref_image_size: str,
    cache: MaterialLatentCache | None = None,
    cache_tag: tuple = (),
    disk: Any = None,
    disk_tag: dict | None = None,
) -> int:
    """Fill ``block["latent"]`` for every reference image (encoder residency once).

    Returns the number of latents that actually had to be encoded: an image seen
    before (or probed from the global disk layer before the VAE loaded) is served
    without the encoder, and if every block hits, the encoder weights never leave
    the host at all.
    """
    pending = [block for block in blocks if block.get("latent") is None]
    if not pending:
        return 0
    todo: list[tuple[dict[str, Any], tuple]] = []
    for block in pending:
        found = block.pop("_disk_latent", None)
        if found is not None:
            block.pop("_pixels", None)
            block["latent"] = found.to(video_vae.device)
            continue
        key = (cache_tag, "ref", block["_sha256"], canvas_width, canvas_height, ref_image_size)
        hit = cache.get(key) if cache is not None else None
        if hit is not None:
            block.pop("_pixels", None)
            block["latent"] = hit.to(video_vae.device)
        else:
            todo.append((block, key))
    if not todo:
        return 0
    video_vae.encoder_to_compute()
    try:
        with torch.inference_mode():
            for block, key in todo:
                latent = video_vae.encode_native(block.pop("_pixels"))
                block["latent"] = latent
                if cache is not None:
                    cache.put(key, latent.detach().to("cpu", copy=True))
                if disk is not None and disk_tag is not None:
                    disk.put(ref_disk_key(disk_tag, block["_sha256"], canvas_width,
                                          canvas_height, ref_image_size),
                             latent, {"kind": "ref", "sha256": block["_sha256"],
                                      "canvas": [int(canvas_width), int(canvas_height)],
                                      "ref_image_size": str(ref_image_size)})
    finally:
        video_vae.encoder_to_host()
    return len(todo)


def encode_keyframes(
    video_vae,
    audio_vae,
    anchors: list[dict[str, Any]],
    *,
    canvas_width: int,
    canvas_height: int,
    cache: MaterialLatentCache | None = None,
    cache_tag: tuple = (),
    disk: Any = None,
    disk_tag: dict | None = None,
) -> int:
    """Fill ``anchor["latent"]`` / ``audio_latent`` (one residency per encoder).

    An image anchor encodes a single frame, a clip streams its frames through
    the video VAE on the model's own 17-frame clips (bit-identical to a batch
    encode), and an audio anchor encodes its whole waveform once and is then
    trimmed to ``_max_audio_rt`` — exactly the director's order, so a shared
    soundtrack is encoded once. Clip pixels are dropped once encoded.
    """
    if not anchors:
        return 0
    todo: list[tuple[dict[str, Any], tuple]] = []
    audio_todo: list[tuple[dict[str, Any], tuple]] = []
    for anchor in anchors:
        aug = anchor.get("_noise_aug")
        aug_key = None if aug is None else round(float(aug), 6)
        if anchor.get("_kind") == "audio":
            if anchor.get("audio_latent") is not None:
                anchor.pop("_waveform", None)
                continue
            key = (cache_tag, "kfa", anchor["_sha256"], int(anchor["_waveform"].shape[-1]))
            hit = cache.get(key) if cache is not None else None
            if hit is not None:
                anchor.pop("_waveform", None)
                anchor["audio_latent"] = _trim_audio_latent(
                    hit.to(video_vae.device), anchor["_max_audio_rt"])
                continue
            audio_todo.append((anchor, key))
            continue
        if anchor.get("latent") is not None:
            anchor.pop("_frames", None)
            continue
        found = anchor.pop("_disk_latent", None)
        if found is not None:
            anchor.pop("_frames", None)
            raw = found.to(video_vae.device)
            if aug is not None:
                raw = soften_keyframe_latent(
                    raw, float(aug), int(anchor["resolved_frame_index"]))
            anchor["latent"] = raw
            continue
        key = (cache_tag, "kf", anchor["_sha256"], canvas_width, canvas_height,
               anchor["resolved_frame_index"], aug_key)
        if anchor.get("_kind") == "video":
            key += ("clip", int(anchor["_n_frames"]))
        hit = cache.get(key) if cache is not None else None
        if hit is not None:
            anchor.pop("_frames", None)
            anchor["latent"] = hit.to(video_vae.device)
            continue
        todo.append((anchor, key))
    if not todo and not audio_todo:
        return 0
    encoded = 0
    try:
        if todo:
            video_vae.encoder_to_compute()
        if audio_todo:
            audio_vae.encoder_to_compute(video_vae.device)
        with torch.inference_mode():
            for anchor, key in todo:
                aug = anchor.get("_noise_aug")
                if anchor.get("_kind") == "video":
                    latent = video_vae.encode_streamed(
                        frames_to_vae_pixels(anchor.pop("_frames")), clips_per_batch=2)
                else:
                    latent = video_vae.encode_native(anchor_pixels(anchor["image"]))
                    if disk is not None and disk_tag is not None:
                        # The raw encode is what the disk layer stores; the pure
                        # noise `aug == 0` and the frame-seeded mix are applied
                        # per anchor after a load, so one upload serves them all.
                        disk.put(keyframe_disk_key(disk_tag, anchor["_sha256"],
                                                   canvas_width, canvas_height),
                                 latent, {"kind": "keyframe",
                                          "sha256": anchor["_sha256"],
                                          "canvas": [int(canvas_width), int(canvas_height)],
                                          "frame_index": int(anchor["resolved_frame_index"])})
                if aug is not None:
                    latent = soften_keyframe_latent(
                        latent, float(aug), int(anchor["resolved_frame_index"]))
                anchor["latent"] = latent
                if cache is not None:
                    cache.put(key, latent.detach().to("cpu", copy=True))
                encoded += 1
            for anchor, key in audio_todo:
                waveform = anchor.pop("_waveform").to(
                    video_vae.device, dtype=torch.float32)
                latent = audio_vae.encode(waveform)
                anchor["audio_latent"] = _trim_audio_latent(
                    latent, anchor["_max_audio_rt"])
                if cache is not None:
                    cache.put(key, latent.detach().to("cpu", copy=True))
                encoded += 1
    finally:
        if todo:
            video_vae.encoder_to_host()
        if audio_todo:
            audio_vae.encoder_to_host()
    return encoded


def _trim_audio_latent(latent: torch.Tensor, max_rt: int) -> torch.Tensor:
    """Keyframe soundtrack -> what is left of the segment's audio track."""
    if int(latent.shape[-1]) <= int(max_rt):
        return latent
    return latent[..., : int(max_rt)].clone()


def _anchor_target_latent_hw(width: int, height: int) -> tuple[int, int]:
    """Director ``_anchor_target_latent_hw``: pixel canvas -> padded latent grid."""
    h = max(1, int(height) // 16)
    w = max(1, int(width) // 16)
    return ((h + 1) // 2 * 2, (w + 1) // 2 * 2)


def refit_keyframes(
    video_vae,
    anchors: list[dict[str, Any]],
    *,
    width: int,
    height: int,
    cache: MaterialLatentCache | None = None,
    cache_tag: tuple = (),
    disk: Any = None,
    disk_tag: dict | None = None,
) -> int:
    """Re-encode the anchors at another canvas (the second pass's upscale).

    Same contract as the director's ``refit_keyframe_canvas``: an anchor whose
    latent already sits on the target grid is left untouched; an anchor that
    kept a single-frame pixel (every image anchor, and a clip cropped down to
    one frame) is re-fitted and re-encoded; a clip anchor of five frames or
    more has no kept pixels to recompute from, so it is dropped for this pass —
    the director drops it too. Audio anchors are canvas-independent.

    The pack's ``frame_rows`` follow the main latent grid, so anchors must be
    re-encoded whenever that grid changes.
    """
    if not anchors:
        return 0
    th, tw = _anchor_target_latent_hw(width, height)
    kept: list[dict[str, Any]] = []
    todo: list[tuple[dict[str, Any], tuple]] = []
    dropped = 0
    for anchor in anchors:
        kind = anchor.get("_kind", "image")
        if kind == "audio":
            kept.append(anchor)
            continue
        latent = anchor.get("latent")
        if latent is None or tuple(int(v) for v in latent.shape[-2:]) == (th, tw):
            kept.append(anchor)
            continue
        if kind == "video" and int(anchor.get("_n_frames", 0)) > 1:
            dropped += 1
            continue
        kept.append(anchor)
        aug = anchor.get("_noise_aug")
        key = (cache_tag, "kf", anchor["_sha256"], width, height,
               anchor["resolved_frame_index"],
               None if aug is None else round(float(aug), 6))
        hit = cache.get(key) if cache is not None else None
        if hit is not None:
            anchor["latent"] = hit.to(video_vae.device)
            continue
        todo.append((anchor, key))
    if dropped:
        anchors[:] = kept
        log.warning(
            "second-pass canvas %dx%d: dropped %d clip keyframe anchor(s) that "
            "kept no pixels (director: refit_keyframe_canvas)",
            int(width), int(height), dropped)
    if not todo:
        return 0
    encoded = 0
    pending: list[tuple[dict[str, Any], tuple, str | None]] = []
    # An upscaled canvas has its own disk entries, so a second pass over the
    # same upload at the same size reuses the encode without the encoder.
    for anchor, key in todo:
        disk_key = None
        raw = None
        if disk is not None and disk_tag is not None:
            disk_key = keyframe_disk_key(disk_tag, anchor["_sha256"], width, height)
            raw = disk.get(disk_key)
        if raw is None:
            pending.append((anchor, key, disk_key))
            continue
        image = resize_image(anchor["image"][:1], width, height, "center")
        anchor["image"] = image
        latent = raw.to(video_vae.device)
        aug = anchor.get("_noise_aug")
        if aug is not None:
            latent = soften_keyframe_latent(
                latent, float(aug), int(anchor["resolved_frame_index"]))
        if cache is not None:
            cache.put(key, latent.detach().to("cpu", copy=True))
        anchor["latent"] = latent
        encoded += 1
    if not pending:
        return encoded
    try:
        video_vae.encoder_to_compute()
        with torch.inference_mode():
            for anchor, key, disk_key in pending:
                image = resize_image(anchor["image"][:1], width, height, "center")
                latent = video_vae.encode_native(anchor_pixels(image))
                anchor["image"] = image
                if disk_key is not None:
                    disk.put(disk_key, latent, {
                        "kind": "keyframe", "sha256": anchor["_sha256"],
                        "canvas": [int(width), int(height)],
                        "frame_index": int(anchor["resolved_frame_index"])})
                aug = anchor.get("_noise_aug")
                if aug is not None:
                    latent = soften_keyframe_latent(
                        latent, float(aug), int(anchor["resolved_frame_index"]))
                if cache is not None:
                    cache.put(key, latent.detach().to("cpu", copy=True))
                anchor["latent"] = latent
                encoded += 1
    finally:
        video_vae.encoder_to_host()
    return encoded


def encode_reference_videos(
    video_vae,
    audio_vae,
    blocks: list[dict[str, Any]],
    *,
    cache: MaterialLatentCache | None = None,
    cache_tag: tuple = (),
) -> int:
    """Fill ``latent`` / ``latent_t`` / ``audio_latent`` for reference videos.

    One encoder residency covers every video of the clip; a cached latent is
    still served on the host so a repeated reference never touches the card.
    The frames are converted to the VAE's float input one 17-frame clip at a
    time, which keeps a 15-second reference from becoming a 1 GB card upload.
    """
    if not blocks:
        return 0
    todo: list[tuple[dict[str, Any], tuple]] = []
    for block in blocks:
        if block.get("latent") is not None:
            continue
        key = (cache_tag, "refvid", block["_sha256"], block["latent_h"], block["latent_w"],
               int(block["_pixels"].shape[0]))
        hit = cache.get(key) if cache is not None else None
        if hit is not None:
            block.pop("_pixels", None)
            block["latent"] = hit.to(video_vae.device)
            block["latent_t"] = int(hit.shape[2])
        else:
            todo.append((block, key))
    audio_todo: list[tuple[dict[str, Any], tuple]] = []
    for block in blocks:
        if block.get("_waveform") is None or block.get("audio_latent") is not None:
            continue
        key = (cache_tag, "refaud", block.get("_audio_sha256") or block["_sha256"],
               int(block["_waveform"].shape[-1]))
        hit = cache.get(key) if cache is not None else None
        if hit is not None:
            block.pop("_waveform", None)
            block["audio_latent"] = hit.to(video_vae.device)
            block["ref_audio_t"] = int(hit.shape[-1])
        else:
            audio_todo.append((block, key))
    if not todo and not audio_todo:
        return 0
    encoded = 0
    try:
        if todo:
            video_vae.encoder_to_compute()
        if audio_todo:
            audio_vae.encoder_to_compute(video_vae.device)
        with torch.inference_mode():
            for block, key in todo:
                latent = video_vae.encode_streamed(
                    frames_to_vae_pixels(block.pop("_pixels")), clips_per_batch=2)
                block["latent"] = latent
                block["latent_t"] = int(latent.shape[2])
                if cache is not None:
                    cache.put(key, latent.detach().to("cpu", copy=True))
                encoded += 1
            for block, key in audio_todo:
                waveform = block.pop("_waveform").to(video_vae.device, dtype=torch.float32)
                latent = audio_vae.encode(waveform)
                block["audio_latent"] = latent
                block["ref_audio_t"] = int(latent.shape[-1])
                if cache is not None:
                    cache.put(key, latent.detach().to("cpu", copy=True))
                encoded += 1
    finally:
        if todo:
            video_vae.encoder_to_host()
        if audio_todo:
            audio_vae.encoder_to_host()
    return encoded


def encode_reference_audios(
    audio_vae,
    blocks: list[dict[str, Any]],
    *,
    device: torch.device,
    cache: MaterialLatentCache | None = None,
    cache_tag: tuple = (),
) -> int:
    """Fill ``audio_latent`` / ``ref_audio_t`` for standalone reference audio."""
    if not blocks:
        return 0
    todo: list[tuple[dict[str, Any], tuple]] = []
    for block in blocks:
        if block.get("audio_latent") is not None:
            continue
        key = (cache_tag, "refaud", block["_audio_sha256"], int(block["_waveform"].shape[-1]))
        hit = cache.get(key) if cache is not None else None
        if hit is not None:
            block.pop("_waveform", None)
            block["audio_latent"] = hit.to(device)
            block["ref_audio_t"] = int(hit.shape[-1])
        else:
            todo.append((block, key))
    if not todo:
        return 0
    try:
        audio_vae.encoder_to_compute(device)
        with torch.inference_mode():
            for block, key in todo:
                waveform = block.pop("_waveform").to(device, dtype=torch.float32)
                latent = audio_vae.encode(waveform)
                block["audio_latent"] = latent
                block["ref_audio_t"] = int(latent.shape[-1])
                if cache is not None:
                    cache.put(key, latent.detach().to("cpu", copy=True))
    finally:
        audio_vae.encoder_to_host()
    return len(todo)


def _timecode(seconds: float) -> str:
    total_ms = int(round(max(0.0, float(seconds)) * 1000.0))
    minutes, rest = divmod(total_ms, 60000)
    secs, millis = divmod(rest, 1000)
    return f"{minutes:02d}:{secs:02d}.{millis:03d}"


def append_text_keyframes(
    prompt: str,
    texts: list[dict[str, Any]],
    *,
    fps: int = 24,
    frame_offset: int = 0,
) -> tuple[str, list[dict[str, Any]]]:
    """Text anchors -> ``[Shot N] At mm:ss.mmm, <text>`` lines on the prompt.

    H3 has no text latent channel: the official way to steer a moment with words
    is the prompt's shot time code (the director and the script stage write
    exactly this). Shot numbers continue from the prompt's own highest, and the
    time is the export timeline, not the pinned-head sample timeline.
    """
    if not texts:
        return prompt, []
    existing = [int(match.group(1)) for match in re.finditer(r"\[Shot\s+(\d+)\]", prompt,
                                                             re.IGNORECASE)]
    number = max(existing, default=0) + 1
    offset = max(0, int(frame_offset or 0))
    fps = max(1, int(fps or 24))
    lines: list[dict[str, Any]] = []
    for item in sorted(texts, key=lambda row: int(row["resolved"])):
        seconds = max(0, int(item["resolved"]) - offset) / fps
        lines.append({"frame": int(item["resolved"]), "shot": number,
                      "at": _timecode(seconds), "text": item["text"]})
        number += 1
    body = prompt.rstrip()
    block = "\n".join(line for line in (
        f"[Shot {row['shot']}] At {row['at']}, {row['text']}" for row in lines))
    return (body + "\n" + block) if body else block, lines


# --------------------------------------------------------------------------- #
# DiT payload
# --------------------------------------------------------------------------- #

def _conditioning_rows(
    keyframes: list[dict[str, Any]],
    refs: list[dict[str, Any]],
    audio_blocks: list[dict[str, Any]] = (),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[torch.Tensor], list[torch.Tensor]]:
    public_kfs: list[dict[str, Any]] = []
    for anchor in keyframes:
        latent = anchor.get("latent")
        audio = anchor.get("audio_latent")
        if latent is None and audio is None:
            continue
        row: dict[str, Any] = {"resolved_frame_index": int(anchor["resolved_frame_index"])}
        if latent is not None:
            row["latent"] = latent
        if audio is not None:
            row["audio_latent"] = audio
        public_kfs.append(row)
    cond_video = [kf["latent"] for kf in public_kfs if "latent" in kf]
    cond_audio = [kf["audio_latent"] for kf in public_kfs if "audio_latent" in kf]

    public_refs: list[dict[str, Any]] = []
    for block in refs:
        if block.get("latent") is None:
            continue
        if block["kind"] == "image":
            row = {"kind": "image", "latent_h": block["latent_h"],
                   "latent_w": block["latent_w"], "latent": block["latent"]}
        else:
            audio = block.get("audio_latent")
            row = {"kind": "video_audio" if audio is not None else "video",
                   "latent_h": block["latent_h"], "latent_w": block["latent_w"],
                   "latent_t": int(block["latent_t"]), "ref_audio_t": int(block["ref_audio_t"]),
                   "latent": block["latent"], "audio_latent": audio}
        public_refs.append(row)
        cond_video.append(row["latent"])
        if row.get("audio_latent") is not None:
            cond_audio.append(row["audio_latent"])
    for block in audio_blocks:
        if block.get("audio_latent") is None:
            continue
        row = {"kind": "audio", "ref_audio_t": int(block["ref_audio_t"]),
               "audio_latent": block["audio_latent"]}
        if block.get("end_frame") is not None:
            # guide-mode tail: the block ends with the video pin window
            row["end_frame"] = float(block["end_frame"])
        public_refs.append(row)
        cond_audio.append(block["audio_latent"])
    return public_kfs, public_refs, cond_video, cond_audio


def conditioning(
    keyframes: list[dict[str, Any]],
    refs: list[dict[str, Any]],
    audio_blocks: list[dict[str, Any]] = (),
) -> dict[str, Any]:
    """The payload subset the DiT's ``PackedLayout`` reads.

    ``cond_video_latents`` / ``cond_audio_latents`` follow the model's own
    ``_cond_latents`` order: keyframes first (in payload order), then references
    (images, videos, standalone audios) as they were requested. Public blocks
    carry no pixel tensors, so the payload can live across every sampling step.
    """
    public_kfs, public_refs, cond_video, cond_audio = _conditioning_rows(
        keyframes, refs, audio_blocks)
    payload: dict[str, Any] = {"cond_video_latents": cond_video}
    if cond_audio:
        payload["cond_audio_latents"] = cond_audio
    if public_kfs:
        payload["keyframes"] = public_kfs
    if public_refs:
        payload["refs"] = public_refs
    return payload


def append_conditioning(
    payload: dict[str, Any],
    *,
    keyframes: list[dict[str, Any]] = (),
    refs: list[dict[str, Any]] = (),
    audio_blocks: list[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Append rows to a payload already built by :func:`conditioning`.

    Continuity context arrives after the upstream publishes its x0, which is
    later than the material pass, so it cannot be part of the first build.
    """
    public_kfs, public_refs, cond_video, cond_audio = _conditioning_rows(
        list(keyframes), list(refs), list(audio_blocks))
    payload.setdefault("cond_video_latents", []).extend(cond_video)
    if cond_audio:
        payload.setdefault("cond_audio_latents", []).extend(cond_audio)
    if public_kfs:
        payload.setdefault("keyframes", []).extend(public_kfs)
    if public_refs:
        payload.setdefault("refs", []).extend(public_refs)
    return payload


def drop_keyframes(
    payload: dict[str, Any],
    predicate: Callable[[dict[str, Any]], bool],
) -> list[dict[str, Any]]:
    """Remove keyframe rows (and their cond latents) from a built payload.

    ``cond_video_latents`` / ``cond_audio_latents`` lead with one entry per
    keyframe that carries that stream, so the prefix is rebuilt in keyframe
    order and the reference entries are carried over untouched.
    """
    rows = list(payload.get("keyframes") or ())
    dropped = [row for row in rows if predicate(row)]
    if not dropped:
        return []
    keep = [row for row in rows if not predicate(row)]
    video = list(payload.get("cond_video_latents") or ())
    audio = list(payload.get("cond_audio_latents") or ())
    video_rows = [row for row in rows if row.get("latent") is not None]
    audio_rows = [row for row in rows if row.get("audio_latent") is not None]
    payload["cond_video_latents"] = (
        [row["latent"] for row in video_rows if not predicate(row)]
        + video[len(video_rows):]
    )
    if audio_rows or audio:
        merged = (
            [row["audio_latent"] for row in audio_rows if not predicate(row)]
            + audio[len(audio_rows):]
        )
        if merged:
            payload["cond_audio_latents"] = merged
        else:
            payload.pop("cond_audio_latents", None)
    payload["keyframes"] = keep
    return dropped
