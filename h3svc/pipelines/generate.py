"""Text -> synchronised video+audio: sample, decode, encode, cache.

Two entry points share one renderer:

* :func:`run_generate` renders one standalone clip (the ``generate`` job);
  the prompt goes through the Qwen3-VL tower, the packed AV latent is sampled
  with the H3 flow sampler, both VAEs decode, and the result is written as an
  H.264/AAC MP4 plus a WAV sidecar.  Finished results are content-addressed on
  disk so the same request never pays for a second render.
* :func:`render_clip` renders **one segment**: pass 1, optional latent upscale
  and second pass, then VAE decode.  The series pipeline drives it per segment
  and chains segments through :class:`h3svc.continuity.Continuation`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import wave
from pathlib import Path
from typing import Any, Callable, Sequence

import torch

from .. import diskcache, materials, media, refcache
from ..models.latent import FPS, empty_latents
from ..models.te import vision_grid, vision_tokens
from ..models.te_tokenizer import token_tags
from ..models.upscaler import target_final_pixels
from ..sampling import (
    build_sigmas,
    audio_scale,
    initial_latents,
    normalize_sampler,
    normalize_scheduler,
    prepare_noise,
    sample_av,
    simple_scheduler,
)
from ..util import atomic_write_json, monotonic
from .base import JobContext

log = logging.getLogger(__name__)

AUDIO_SAMPLE_RATE = 32000
MP4_NAME = "clip.mp4"
WAV_NAME = "audio.wav"
# 7: per-request LoRA set (merged into the DiT host tensors, so the cached
# latents are only interchangeable within one set) is part of the identity.
# 6: per-request sampler / scheduler / guidance in the pass-1 and pass-2
# identities (the schedule and the trajectory both change with them).
# 5: reference videos / soundtracks / standalone audio conditioning, typed text
# encoder presentation, and independently configurable second-pass parameters.
# Bump whenever the conditioning numerics change.
CACHE_VERSION = 7

#: Production second-pass defaults: manual sigmas ``0.85, 0.5``
#: (``[0.85, 0.5, 0.0]`` once normalized) and a fixed seed.
SECOND_PASS_SEED = 20240
SECOND_PASS_SIGMAS = (0.85, 0.5, 0.0)
#: The director's ``DEFAULT_SECOND_SIGMA_SAMPLER``: when ``second_sampler``
#: follows pass 1 but no explicit pass-2 sigmas were wired, the native second
#: pass uses euler.
SECOND_PASS_SAMPLER = "euler"


Progress = Callable[[float, str, str | None], None]


def _no_progress(fraction: float, stage: str, message: str | None) -> None:
    return None


def _no_cancel() -> None:
    return None


def material_signature(specs: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """The identity of a material list for cache keys and job metadata.

    Everything that changes the encoded latent or its placement: the file
    content (sha256, so a replaced upload invalidates), the explicit soundtrack
    of a reference video, and for keyframes the mode, the timeline slot, the
    interpolation strength and the fit. A text anchor's "content" is the text
    itself (its sha256), so editing the line invalidates a cached result.
    """
    out = []
    for spec in specs or ():
        row: dict[str, Any] = {"sha256": spec["sha256"]}
        if spec.get("audio_sha256"):
            row["audio_sha256"] = spec["audio_sha256"]
        if "frame_index" in spec:
            row["mode"] = spec.get("mode", "image")
            row["frame_index"] = int(spec["frame_index"])
            row["noise_aug"] = float(spec.get("noise_aug", 1.0))
            row["fit"] = spec.get("fit", "center")
        out.append(row)
    return out


def _pass2_schedule(pass2: dict[str, Any], shift_video: float) -> tuple[tuple[float, ...], int]:
    """Second-pass sigmas: explicit list, ``simple_scheduler(steps)``, or the default."""
    if pass2.get("sigmas") is not None:
        sigmas = tuple(float(value) for value in pass2["sigmas"])
    elif pass2.get("steps") is not None:
        sigmas = tuple(float(value) for value in simple_scheduler(int(pass2["steps"]), shift_video))
    else:
        sigmas = tuple(float(value) for value in SECOND_PASS_SIGMAS)
    return sigmas, len(sigmas) - 1


def effective_pass1(params: dict[str, Any]) -> dict[str, Any]:
    """Pass-1 sampling knobs: the top-level values, overridable by ``pass1``.

    ``pass1.sigmas`` (the director's ``use_sigmas`` + ``ManualSigmas``) replaces
    ``simple_scheduler(steps)``; N sigmas describe N-1 steps, exactly like the
    director's ``normalize_sigmas``. The key is only present when the caller
    gave one, so requests without it keep their previous cache identity.
    """
    override = params.get("pass1") or {}
    out = {}
    for name, default in (("steps", 3), ("seed", 0), ("shift_video", 12.0), ("shift_audio", 3.0)):
        value = override.get(name)
        if value is None:
            value = params.get(name)
        out[name] = default if value is None else value
    out["steps"] = int(out["steps"])
    out["seed"] = int(out["seed"])
    out["shift_video"] = float(out["shift_video"])
    out["shift_audio"] = float(out["shift_audio"])
    out["sampler"] = normalize_sampler(override.get("sampler") or params.get("sampler") or "")
    out["scheduler"] = normalize_scheduler(
        override.get("scheduler") or params.get("scheduler") or "")
    if override.get("sigmas") is not None:
        schedule = tuple(float(value) for value in override["sigmas"])
        out["sigmas"] = schedule
        out["steps"] = len(schedule) - 1
    return out


def effective_pass2(params: dict[str, Any], pass1: dict[str, Any]) -> dict[str, Any]:
    """Pass-2 sampling knobs, independent of pass 1.

    Defaults are the production constants (fixed seed, ``0.85/0.5`` schedule)
    and pass 1's flow shifts.
    """
    override = params.get("pass2") or {}
    shift_video = float(override.get("shift_video", pass1["shift_video"]))
    shift_audio = float(override.get("shift_audio", pass1["shift_audio"]))
    sigmas, steps = _pass2_schedule(override, shift_video)
    raw_sampler = override.get("sampler")
    if raw_sampler in (None, "", "跟随一采"):
        # director: follow means the pass-1 sampler when the caller wired its
        # own schedule, and the native second-pass euler otherwise
        if override.get("sigmas") is not None:
            sampler = pass1.get("sampler") or SECOND_PASS_SAMPLER
        else:
            sampler = SECOND_PASS_SAMPLER
    else:
        sampler = normalize_sampler(raw_sampler)
    return {
        "sigmas": sigmas,
        "steps": steps,
        "seed": int(override.get("seed", SECOND_PASS_SEED)),
        "shift_video": shift_video,
        "shift_audio": shift_audio,
        "sampler": sampler,
    }


def effective_params(params: dict[str, Any]) -> dict[str, Any]:
    pass1 = effective_pass1(params)
    pass2 = effective_pass2(params, pass1)
    return {
        "prompt": params["prompt"],
        "model": params.get("model") or "ref2va",
        "width": int(params.get("width") or 864),
        "height": int(params.get("height") or 480),
        "num_frames": int(params.get("num_frames") or 197),
        "fps": int(params.get("fps") or FPS),
        "steps": pass1["steps"],
        "seed": pass1["seed"],
        "shift_video": pass1["shift_video"],
        "shift_audio": pass1["shift_audio"],
        "sampler": pass1["sampler"],
        "scheduler": pass1["scheduler"],
        "guidance": (float(params["guidance"])
                     if params.get("guidance") is not None else 1.0),
        # LoRA files are merged into the host tensors; the checkpoints block
        # already fingerprints them, this is the readable record of the set
        "loras": [[Path(path).name, strength]
                  for path, strength in (params.get("loras") or [])],
        "attention_backend": params.get("attention_backend") or "",
        "run_model": params.get("run_model") or "model",
        "pass1": pass1,
        "pass2": pass2,
        "upscale": params.get("upscale"),
        "second_stage": params.get("second_stage")
                          or ("pair" if params.get("upscale") else "off"),
        "ref_image_size": params.get("ref_image_size") or "match",
        "keyframes": material_signature(params.get("keyframes")),
        "references": material_signature(params.get("references")),
        "videos": material_signature(params.get("videos")),
        "audios": material_signature(params.get("audios")),
        "reference_drops": int(params.get("reference_drops") or 0),
    }


def cache_key(
    config,
    effective: dict[str, Any],
    latents: dict[str, Any],
    fingerprints: dict[str, Any],
    dtype: torch.dtype,
) -> str:
    body = {
        "version": CACHE_VERSION,
        "params": effective,
        "frame_count": latents["frame_count"],
        "latent_video": list(latents["video"].shape),
        "latent_audio": list(latents["audio"].shape),
        # replicas share one content-addressed cache; the card index is not part
        # of the key, or moving a single-GPU deployment to another card would
        # miss every entry for no numerical reason
        "device": torch.device(config.device).type,
        # resolved dtype, not the CLI string: "auto" maps to fp16 on sm<8
        "dtype": str(dtype),
        "checkpoints": fingerprints,
    }
    raw = json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


#: Second-pass knobs that must not split the pass-1 latent cache: changing the
#: upscale target or the pass-2 schedule does not change what pass 1 produced.
_PASS1_ONLY_DROP = ("pass2", "upscale", "second_stage")

#: ``pair`` and ``direct`` produce the same pass-2 latents from the same inputs,
#: so the stage flag is the one field the pass-2 identity must not carry.
_PASS2_ONLY_DROP = ("second_stage",)


def _latent_identity(
    config,
    kind: str,
    params: dict[str, Any],
    latents: dict[str, Any],
    video_shape: Any,
    audio_shape: Any,
    fingerprints: dict[str, Any],
    dtype: torch.dtype,
) -> str:
    body = {
        "version": CACHE_VERSION,
        "kind": kind,
        "params": params,
        "frame_count": latents["frame_count"],
        "latent_video": list(video_shape),
        "latent_audio": list(audio_shape),
        "device": torch.device(config.device).type,
        "dtype": str(dtype),
        "checkpoints": fingerprints,
    }
    raw = json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def base_key(
    config,
    effective: dict[str, Any],
    latents: dict[str, Any],
    fingerprints: dict[str, Any],
    dtype: torch.dtype,
) -> str:
    """Identity of the **first pass** of a clip (the input of ``direct`` mode).

    ``effective`` minus the second-pass / upscale fields: a second-pass-only run
    reuses the pass-1 latents of an earlier "pair"/"off" run with the same
    prompt, materials, canvas, pass-1 schedule and weights.
    """
    first = {key: value for key, value in effective.items() if key not in _PASS1_ONLY_DROP}
    return _latent_identity(
        config, "pass1", first, latents,
        latents["video"].shape, latents["audio"].shape, fingerprints, dtype)


def second_key(
    config,
    effective: dict[str, Any],
    latents: dict[str, Any],
    video_shape: Any,
    fingerprints: dict[str, Any],
    dtype: torch.dtype,
) -> str:
    """Identity of the **second pass** latents (the input of a future third pass).

    Everything that produced them stays in the key — pass-2 schedule, seed,
    upscale target, upscaler weights — except the stage flag, or ``pair`` and
    ``direct`` runs of the same clip would write two entries for one result.
    """
    second = {key: value for key, value in effective.items() if key not in _PASS2_ONLY_DROP}
    return _latent_identity(
        config, "pass2", second, latents,
        video_shape, latents["audio"].shape, fingerprints, dtype)


LATENT_NAME = "latent.pt"


def _latent_dir(config, key: str) -> Path:
    return config.cache_dir / "latents" / key


def _load_latent(config, key: str) -> dict[str, torch.Tensor] | None:
    """Cached stage latents for ``key``; a truncated file is dropped, not reused."""
    root = _latent_dir(config, key)
    path = root / LATENT_NAME
    # probe and load inside one lease: a sweep in another worker must not drop
    # the entry between the two
    with diskcache.lease(root):
        if not path.is_file():
            return None
        try:
            payload = torch.load(str(path), map_location="cpu", weights_only=False)
        except Exception as exc:
            log.warning("latent cache %s unreadable (%s); dropping it", key[:16], exc)
            shutil.rmtree(root, ignore_errors=True)
            return None
        if not isinstance(payload, dict) or "video" not in payload or "audio" not in payload:
            shutil.rmtree(root, ignore_errors=True)
            return None
        diskcache.touch(root)
        return payload


def _save_latent(config, key: str, video: torch.Tensor, audio: torch.Tensor,
                 meta: dict[str, Any]) -> None:
    """Persist one stage's latents as fp32 on CPU, under the stage's identity key."""
    if config.cache_max_bytes <= 0:
        return
    root = _latent_dir(config, key)
    with diskcache.lease(root):
        root.mkdir(parents=True, exist_ok=True)
        tmp = root / f".{LATENT_NAME}.{os.getpid()}.tmp"
        torch.save({"video": video.detach().to("cpu", torch.float32),
                    "audio": audio.detach().to("cpu", torch.float32)}, str(tmp))
        tmp.replace(root / LATENT_NAME)
        atomic_write_json(root / "meta.json", meta)
    diskcache.sweep(config.cache_dir, config.cache_max_bytes, keep=(root,))


def _cache_latent(ctx: JobContext, config, key: str, video: torch.Tensor,
                  audio: torch.Tensor, meta: dict[str, Any], label: str) -> bool:
    """Publish a stage latent; a read-only cache must not fail the generation."""
    try:
        _save_latent(config, key, video, audio, meta)
    except Exception as exc:
        log.warning("%s latent cache publish failed for %s: %s", label, key[:16], exc)
        ctx.log_line(f"{label} latent cache publish failed: {exc}", level="warning")
        return False
    ctx.log_line(f"{label} latents cached: {key[:16]} {tuple(video.shape)}")
    return True


def _latent_present(config, key: str) -> bool:
    return (_latent_dir(config, key) / LATENT_NAME).is_file()


def _latents_complete(config, base_id: str, second_id: str | None, stage: str) -> bool:
    """Whether a cached delivery can answer this stage without a re-render.

    ``off`` only delivers the clip — its pass-1 latent is a by-product, and an
    evicted one is not worth a whole render. ``pair`` promises both stage
    latents, so a missing one means the chain would break. ``direct`` can only
    rebuild a missing pass 2 (pass 1 is its input), so without pass 1 the
    delivered clip is the best answer.
    """
    pass1 = _latent_present(config, base_id)
    pass2 = second_id is None or _latent_present(config, second_id)
    if stage == "off":
        return True
    if stage == "direct":
        return pass2 or not pass1
    return pass1 and pass2


def _latent_report(config, base_id: str, second_id: str | None) -> dict[str, Any]:
    report: dict[str, Any] = {
        "pass1": {"key": base_id, "cached": _latent_present(config, base_id)},
    }
    if second_id is not None:
        report["pass2"] = {"key": second_id,
                           "cached": _latent_present(config, second_id)}
    return report


def _upscale_info(upscale: dict[str, Any], latents: dict[str, Any],
                  pass2: dict[str, Any]) -> dict[str, Any]:
    """The second-pass canvas + schedule block reported in job metadata."""
    w_px, h_px, eff_scale = target_final_pixels(
        latents["video"].shape[-1], latents["video"].shape[-2], upscale["mode"],
        scale=upscale["scale"], target_w=upscale["width"],
        target_h=upscale["height"], megapixels=upscale["megapixels"],
        p=upscale["p"], align=upscale["align"])
    return {
        "mode": upscale["mode"],
        "megapixels": upscale["megapixels"],
        "p": upscale["p"],
        "scale_input": upscale["scale"],
        "align": upscale["align"],
        "width": w_px,
        "height": h_px,
        "scale": round(eff_scale, 5),
        "latent": [latents["video"].shape[-3], h_px // 16, w_px // 16],
        "seed": int(pass2["seed"]),
        "sigmas": list(pass2["sigmas"]),
        "shift_video": float(pass2["shift_video"]),
        "shift_audio": float(pass2["shift_audio"]),
    }


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _publish(cache_dir: Path, files: list[Path], meta: dict[str, Any]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    for src in files:
        tmp = cache_dir / f".{src.name}.{os.getpid()}.tmp"
        shutil.copy2(src, tmp)
        os.replace(tmp, cache_dir / src.name)
    atomic_write_json(cache_dir / "meta.json", meta)


def _cache_files(cache_dir: Path) -> list[Path] | None:
    paths = [cache_dir / MP4_NAME, cache_dir / WAV_NAME]
    if all(path.is_file() and path.stat().st_size > 0 for path in paths):
        return paths
    return None


def decode_latents(
    ctx: JobContext,
    bundle: Any,
    video: torch.Tensor,
    audio: torch.Tensor,
    *,
    frame_count: int,
    progress: Progress | None = None,
    cancel: Callable[[], None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Decode a native latent pair to ``([1,3,F,H,W]`` pixels, ``[1,2,L]`` audio)."""
    progress = progress or _no_progress
    cancel = cancel or _no_cancel
    device = torch.device(bundle.config.device)
    timings: dict[str, float] = {}
    marker = monotonic()
    progress(0.86, "decode_video", "decoding video latents")

    def on_chunk(done: int, total: int) -> None:
        cancel()
        progress(0.86 + 0.08 * done / max(total, 1), "decode_video", f"chunk {done}/{total}")

    bundle.video_vae.to_compute()
    bundle.audio_vae.to_compute(device)
    try:
        with torch.inference_mode():  # VAE weights keep requires_grad=True from the loader
            frames = bundle.video_vae.decode(video, on_chunk=on_chunk)
            timings["video_decode_s"] = round(monotonic() - marker, 3)
            cancel()

            marker = monotonic()
            progress(0.95, "decode_audio", "decoding audio latents")
            waveform = bundle.audio_vae.decode(audio).detach().cpu().float()
            timings["audio_decode_s"] = round(monotonic() - marker, 3)
    finally:
        # keep the card free for the next clip's DiT forward; the host tensors
        # are the shared originals, so this is a pointer swap, not a D2H copy
        bundle.video_vae.to_host()
        bundle.audio_vae.to_host()
    if not torch.isfinite(frames).all():
        raise RuntimeError("video decode produced non-finite frames; refusing to encode")
    if not torch.isfinite(waveform).all():
        raise RuntimeError("audio decode produced a non-finite waveform; refusing to encode")
    if int(frames.shape[2]) != int(frame_count):
        raise RuntimeError(
            f"video decode produced {int(frames.shape[2])} frames, latent declares {frame_count}"
        )
    ctx.log_line(
        f"decoded: frames {tuple(frames.shape)} in "
        f"[{float(frames.min()):.3f}, {float(frames.max()):.3f}], "
        f"audio {waveform.shape[-1] / AUDIO_SAMPLE_RATE:.3f}s "
        f"absmax {float(waveform.abs().max()):.4f}"
    )
    return frames, waveform, timings


def _te_materials(
    model: str,
    images: list[dict[str, Any]],
    videos: list[dict[str, Any]],
    audios: list[dict[str, Any]],
    anchors: list[dict[str, Any]],
    frame_count: int,
) -> tuple[list[dict], list[tuple[tuple, torch.Tensor, str]]]:
    """Presentation items and the pixels the tower sees, in request order.

    ref2va splices every image and every reference video (2 fps frame pairs,
    timestamped) in; fl2va shows the first- and last-frame keyframes. Anchors
    anywhere else are guides for the DiT only (AddGuide semantics). Keys carry
    the content hash and the exact block geometry, so a cached ViT output is
    only reused for identical pixels.
    """
    if model == "fl2va":
        wanted = [0] if frame_count <= 1 else [0, frame_count - 1]
        te_items: list[tuple[tuple, torch.Tensor, str]] = []
        for resolved in wanted:
            for anchor in anchors:
                if int(anchor["resolved_frame_index"]) != resolved:
                    continue
                if anchor.get("image") is None:  # an audio anchor has no pixels
                    continue
                image = anchor["image"]
                key = ("kf", anchor["_sha256"], anchor.get("_fit", "center"),
                       int(image.shape[1]), int(image.shape[2]))
                te_items.append((key, image, "image"))
                break
        items = [{"type": "image", "vision": 1, "timestamps": []} for _ in te_items]
        return items, te_items

    from ..models.te_tokenizer import presentation_items

    te_items: list[tuple[tuple, torch.Tensor, str]] = []
    for block in images:
        image = block["_image"]
        te_items.append(
            (("ref", block["_sha256"], int(image.shape[1]), int(image.shape[2])), image, "image"))
    video_desc = []
    for block in videos:
        video_desc.append((block["_timestamps"], block.get("audio_latent") is not None))
        qwen = block["_qwen"]
        height, width = int(qwen.shape[1]), int(qwen.shape[2])
        for k in range(0, int(qwen.shape[0]), 2):
            te_items.append(
                (("vid", block["_sha256"], k, height, width), qwen[k:k + 2], "video"))
    items = presentation_items(len(images), video_desc, len(audios))
    return items, te_items


def _anchor_meta(anchor: dict[str, Any]) -> dict[str, Any]:
    """Job metadata for one keyframe anchor (an audio anchor has no video row)."""
    row: dict[str, Any] = {"frame": int(anchor["resolved_frame_index"]),
                           "mode": anchor.get("_kind", "image")}
    latent = anchor.get("latent")
    if latent is not None:
        row["latent"] = [int(latent.shape[-2]), int(latent.shape[-1])]
        if anchor.get("_kind") == "video":
            row["latent_t"] = int(latent.shape[2])
    audio = anchor.get("audio_latent")
    if audio is not None:
        row["audio_t"] = int(audio.shape[-1])
    return row


def render_clip(
    ctx: JobContext,
    runtime: Any,
    *,
    prompt: str,
    latents: dict[str, Any],
    model: str = "ref2va",
    steps: int = 3,
    sigmas: Sequence[float] | None = None,
    seed: int = 0,
    shift_video: float = 12.0,
    shift_audio: float = 3.0,
    sampler: str = "res_multistep",
    scheduler: str = "simple",
    guidance: float = 1.0,
    loras: Any = None,
    attention_backend: str = "",
    upscale: dict[str, Any] | None = None,
    base_latents: dict[str, torch.Tensor] | None = None,
    keyframes: list[dict[str, Any]] | None = None,
    references: list[dict[str, Any]] | None = None,
    videos: list[dict[str, Any]] | None = None,
    audios: list[dict[str, Any]] | None = None,
    ref_image_size: str | int = "match",
    keyframe_offset: int = 0,
    fps: int = FPS,
    pass2: dict[str, Any] | None = None,
    material_cache: Any = None,
    continuation_factory: Callable[[dict[str, Any], torch.Tensor], Any] | None = None,
    context_factory: Callable[[dict[str, Any]], tuple[list[dict[str, Any]],
                                                        dict[str, Any] | None] | None] | None = None,
    publish: Callable[[int, torch.Tensor, torch.Tensor], None] | None = None,
    on_pass1: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
    second_pass: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
                          tuple[Any, Callable[[int, torch.Tensor, torch.Tensor], None] | None,
                                tuple[list[dict[str, Any]], dict[str, Any] | None] | None]]
    | None = None,
    progress: Progress | None = None,
    cancel: Callable[[], None] | None = None,
    need_frames: bool = True,
) -> dict[str, Any]:
    """Sample one clip (both passes) and decode it.

    ``latents`` is an :func:`~h3svc.models.latent.empty_latents` pair for the
    **sample** length.  ``continuation_factory(latents, noise_video)`` returns the
    pass-1 :class:`Continuation` (or ``None``); ``context_factory(latents)``
    returns the pass-1 guide-mode context ``(keyframe anchors, audio ref)`` or
    ``None``.  ``second_pass(video_up, audio, noise_video, noise_audio)`` returns
    the pass-2 continuation, its x0 publisher and its own context rows.
    ``publish(step, video_native, audio_native)`` receives the
    blended pass-1 x0 each step.  All latents handed back are native.

    ``keyframes`` / ``references`` / ``videos`` / ``audios`` are validated
    material specs (uploaded files with fingerprints).  A keyframe is an
    ``image`` (one frame), a ``video`` clip (17k+5 frames), an ``audio`` anchor
    (trimmed to the rest of the track) or a ``text`` guide (appended to the
    prompt as ``[Shot N] At mm:ss.mmm``).  Keyframe ``frame_index``
    counts *export* frames, so ``keyframe_offset`` (the pinned head a continued
    segment re-draws) shifts them onto the sample timeline; negative indices
    count back from the end and are never shifted.  Anchor latents are
    re-encoded at the second pass's canvas, exactly like the director's
    ``refit_keyframe_canvas``.

    ``sigmas`` is the explicit pass-1 schedule (the director's ``ManualSigmas``
    wired into ``use_sigmas``); it replaces the ``scheduler`` schedule and
    sets the step count to ``len(sigmas) - 1``. ``sampler`` / ``scheduler`` are
    the KSampler names (director defaults ``res_multistep`` / ``simple``);
    ``guidance`` is the shared cfg both passes run with. ``loras`` is the
    resolved ``(path, strength)`` list merged into this request's DiT bundle
    (``None`` = the service default set); ``attention_backend`` selects the
    DiT attention kernel for both passes. ``pass2`` (``sigmas``
    / ``steps`` / ``seed`` / ``shift_video`` / ``shift_audio`` / ``sampler``) is
    resolved by :func:`effective_pass2`; without it the production second pass
    runs.  ``upscale`` is the API's normalized spec
    (``mode`` + its sub-keys + ``align``), one of the upscaler's four modes.
    ``base_latents`` (``second_stage='direct'``) skips pass 1 entirely: the
    pass-1 video/audio latents come from the pass-1 latent cache instead of
    being sampled, and only the upscale + second pass runs.
    """
    progress = progress or _no_progress
    cancel = cancel or _no_cancel
    pass2 = pass2 or effective_pass2({}, {"shift_video": shift_video, "shift_audio": shift_audio})
    if sigmas is not None:
        sigmas = tuple(float(value) for value in sigmas)
        # an explicit schedule carries its own step count (N sigmas = N-1 steps)
        steps = len(sigmas) - 1
    config = runtime.config
    device = torch.device(getattr(runtime, "device", config.device))
    width, height = int(latents["width"]), int(latents["height"])
    frame_count = int(latents["frame_count"])
    timings: dict[str, float] = {}
    upscale_info: dict[str, Any] | None = None
    final_width, final_height = width, height
    if upscale is not None:
        upscale_info = _upscale_info(upscale, latents, pass2)
        final_width = int(upscale_info["width"])
        final_height = int(upscale_info["height"])

    if device.type == "cuda":
        # the reported peak belongs to this clip, not to the largest one since
        # start; reset needs a live CUDA context, which a fresh thread has not
        # created yet
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)

    ctx.log_line(
        f"render: canvas={width}x{height} frames={frame_count} steps={steps} "
        f"seed={seed} shift={shift_video}/{shift_audio} "
        f"sampler={sampler}/{scheduler} guidance={guidance}"
        + (f" upscale={upscale_info['mode']} -> {final_width}x{final_height}"
           if upscale_info else "")
    )

    started = monotonic()
    marker = monotonic()

    # ---- materials: decode/prepare and probe the global latent disk before the
    # model bundle loads. Reference-image and keyframe-image latents are keyed
    # by file bytes + canvas + encoder identity, so a run that has seen the
    # uploads before needs neither the VAE checkpoint nor a residency.
    if material_cache is None:
        material_cache = getattr(runtime, "material_cache", None)
    ref_blocks: list[dict[str, Any]] = []
    video_blocks: list[dict[str, Any]] = []
    audio_blocks: list[dict[str, Any]] = []
    anchors: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    text_guides: list[dict[str, Any]] = []
    text_lines: list[dict[str, Any]] = []
    materials_meta: dict[str, Any] = {}
    encoded = {"references": 0, "videos": 0, "audios": 0, "keyframes": 0}
    ref_store = None
    disk_tag: dict[str, Any] | None = None
    disk_hits = 0
    materials_prepped = bool(references or keyframes or videos or audios)
    if materials_prepped:
        progress(0.01, "encode_materials", "preparing materials")
        ref_blocks = materials.prepare_references(
            references or [], canvas_width=width, canvas_height=height,
            ref_image_size=ref_image_size,
        )
        video_blocks = materials.prepare_reference_videos(
            videos or [], frame_count=frame_count)
        audio_blocks = materials.prepare_reference_audios(audios or [])
        anchors, dropped, text_guides = materials.prepare_keyframes(
            keyframes or [], canvas_width=width, canvas_height=height,
            frame_count=frame_count, audio_t=int(latents["audio_t"]),
            keyframe_offset=keyframe_offset,
        )
        prompt, text_lines = materials.append_text_keyframes(
            prompt, text_guides, fps=fps, frame_offset=keyframe_offset)
        if config.cache_max_bytes > 0:
            ref_store = refcache.RefLatentStore(config)
            disk_tag = refcache.encoder_tag(config)
            disk_hits = materials.probe_disk(
                ref_store, disk_tag, ref_blocks, anchors,
                canvas_width=width, canvas_height=height,
                ref_image_size=ref_image_size,
            )
        cancel()

    progress(0.02, "load", "loading models")
    bundle = runtime.get(
        model,
        on_stage=lambda message, fraction: progress(0.03 + 0.13 * fraction, "load", message),
        should_cancel=cancel,
        loras=loras,
    )
    timings["load_s"] = round(monotonic() - marker, 3)
    cancel()

    scale = audio_scale(shift_video, shift_audio)
    payload = {
        "sigma_shift_video": shift_video,
        "sigma_shift_audio": shift_audio,
        "seed": seed,
        "audio_scale": scale,
    }

    # ---- materials: one encoder residency for every remaining image ----
    cache_tag = (
        bundle.fingerprints.get("video_vae", {}).get("mtime_ns"),
        str(bundle.video_vae.dtype),
    )
    if materials_prepped:
        marker = monotonic()
        progress(0.18, "encode_materials", "encoding reference images")
        encoded["references"] = materials.encode_references(
            bundle.video_vae, ref_blocks,
            canvas_width=width, canvas_height=height, ref_image_size=ref_image_size,
            cache=material_cache, cache_tag=cache_tag,
            disk=ref_store, disk_tag=disk_tag,
        )
        cancel()
        progress(0.19, "encode_materials", "encoding reference videos")
        encoded["videos"] = materials.encode_reference_videos(
            bundle.video_vae, bundle.audio_vae, video_blocks,
            cache=material_cache, cache_tag=cache_tag,
        )
        cancel()
        progress(0.20, "encode_materials", "encoding reference audio")
        encoded["audios"] = materials.encode_reference_audios(
            bundle.audio_vae, audio_blocks, device=device,
            cache=material_cache, cache_tag=cache_tag,
        )
        cancel()
        progress(0.21, "encode_materials", "encoding keyframe anchors")
        encoded["keyframes"] = materials.encode_keyframes(
            bundle.video_vae, bundle.audio_vae, anchors,
            canvas_width=width, canvas_height=height,
            cache=material_cache, cache_tag=cache_tag,
            disk=ref_store, disk_tag=disk_tag,
        )
        cancel()
        payload.update(materials.conditioning(
            anchors, [*ref_blocks, *video_blocks], audio_blocks))
        timings["materials_s"] = round(monotonic() - marker, 3)
        for item in dropped:
            ctx.log_line(
                f"keyframe {item['name']} ({item.get('mode', 'image')}) at frame "
                f"{item['frame_index']} ({item['reason']}) skipped",
                level="warning",
            )
        materials_meta = {
            "ref_image_size": ref_image_size,
            "references": [
                {"name": block.get("name"),
                 "latent": [block["latent_h"], block["latent_w"]]}
                for block in ref_blocks
            ],
            "videos": [
                {"name": block.get("name"),
                 "latent": [int(block["latent"].shape[2]),
                            block["latent_h"], block["latent_w"]],
                 "audio": block.get("audio_latent") is not None}
                for block in video_blocks
            ],
            "audios": [
                {"name": block.get("name"),
                 "latent_t": int(block["ref_audio_t"])}
                for block in audio_blocks
            ],
            "keyframes": [_anchor_meta(anchor) for anchor in anchors],
            "text_guides": text_lines,
            "dropped": dropped,
            "encoded": encoded,
            "disk_hits": disk_hits,
        }
        ctx.log_line(
            f"materials: images {len(ref_blocks)} videos {len(video_blocks)} "
            f"audios {len(audio_blocks)} keyframes {len(anchors)}"
            + (f" + {len(text_lines)} text" if text_lines else "")
            + (f" ({len(dropped)} dropped)" if dropped else "")
            + (f", {disk_hits} latents from global disk" if disk_hits else "")
            + f" in {timings['materials_s']:.2f}s"
        )

    # ---- text encoder: raw prompt text plus the material presentation ----
    marker = monotonic()
    progress(0.22, "encode_text", "encoding prompt")
    items, te_items = _te_materials(model, ref_blocks, video_blocks, audio_blocks, anchors, frame_count)
    plan = bundle.tokenizer.plan(prompt, items)
    sizes = [vision_tokens(vision_grid(int(pixels.shape[1]), int(pixels.shape[2])))
             for _key, pixels, _kind in te_items]
    ids, spans = plan.expand(sizes)
    features: list[dict[str, Any]] = []
    vision_stats = {"encoded": 0, "cached": 0}
    if te_items:
        features, vision_stats = bundle.text_encoder.image_features(
            te_items,
            progress=lambda done, total: progress(
                0.22 + 0.02 * done / max(total, 1), "encode_text",
                f"encoding vision block {done}/{total}"),
        )
    context = bundle.text_encoder.encode_prompt(ids, spans, features)
    bundle.release_text_gpu()
    cancel()
    if spans:
        payload["text_token_tags"] = torch.tensor(token_tags(len(ids), spans), dtype=torch.long)
    for block in ref_blocks:
        # the vision tower consumed the resized pixels; the VAE latent is what
        # the pack and every sampling step need from here on
        block.pop("_image", None)
    for block in video_blocks:
        # 2 fps samples were only the tower's input; the decoded frames are gone
        # already and the latent stays
        block.pop("_qwen", None)
    timings["text_s"] = round(monotonic() - marker, 3)
    ctx.log_line(
        f"prompt tokens: {len(ids)}"
        + (f"; vision blocks {len(spans)} ({vision_stats['encoded']} encoded, "
           f"{vision_stats['cached']} cached)" if spans else "")
    )
    materials_meta["vision"] = vision_stats

    if base_latents is not None:
        # 仅二采 (``second_stage='direct'``): the pass-1 latents come from the
        # latent cache, so nothing is sampled and no continuation is built — there
        # is no pass-1 trajectory for a downstream segment to pin.
        progress(0.52, "base", "reusing cached pass-1 latents")
        base_video = base_latents["video"].to(device)
        base_audio = base_latents["audio"].to(device)
        if (tuple(base_video.shape) != tuple(latents["video"].shape)
                or tuple(base_audio.shape) != tuple(latents["audio"].shape)):
            raise RuntimeError(
                "cached pass-1 latents do not match this clip's geometry: "
                f"{tuple(base_video.shape)}/{tuple(base_audio.shape)} vs "
                f"{tuple(latents['video'].shape)}/{tuple(latents['audio'].shape)}")
        video, audio = base_video, base_audio
        ctx.log_line(
            f"base: reused pass-1 latents {tuple(base_video.shape)}, skipped sampling")
    else:
        # the same schedule sample_av would build, needed here for sigma[0]
        schedule1 = (sigmas if sigmas is not None
                     else build_sigmas(scheduler, steps, shift_video, sampler))
        # the continuation pins latents *and* noise, so both must live on the
        # compute device before the factory builds its head
        video_latent = latents["video"].to(device)
        audio_latent = latents["audio"].to(device)
        noise_video, noise_audio = prepare_noise(
            seed,
            tuple(video_latent.shape),
            tuple(audio_latent.shape),
        )
        noise_video, noise_audio = noise_video.to(device), noise_audio.to(device)
        continuation = (
            continuation_factory({"video": video_latent, "audio": audio_latent}, noise_video)
            if continuation_factory is not None else None
        )
        if context_factory is not None:
            # guide mode: the upstream x0 tail becomes conditioning keyframes,
            # so it is appended after the material pass (and after the relay
            # published its first step) but before the first forward
            context_rows = context_factory({"video": video_latent, "audio": audio_latent})
            if context_rows:
                ctx_anchors, ctx_audio = context_rows
                # director parity: the context owns the head, so a keyframe on
                # frame 0 cannot coexist with it (apply_motion_context drops it)
                dropped = materials.drop_keyframes(
                    payload, lambda kf: int(kf.get("resolved_frame_index", -1)) == 0)
                if dropped:
                    ctx.log_line(
                        f"guide: dropped {len(dropped)} keyframe(s) on the pinned head")
                materials.append_conditioning(
                    payload, keyframes=ctx_anchors,
                    audio_blocks=[ctx_audio] if ctx_audio else ())
                materials_meta["context"] = {
                    "mode": "guide",
                    "anchors": len(ctx_anchors),
                    "steps": len(ctx_anchors),
                    "audio": bool(ctx_audio),
                    "dropped_keyframes": len(dropped),
                }
                ctx.log_line(
                    f"guide: {len(ctx_anchors)} context blocks pinned"
                    + (" + audio tail" if ctx_audio else ""))
        video, audio = initial_latents(
            video_latent, audio_latent, noise_video, noise_audio,
            float(schedule1[0]), scale,
        )
        del noise_audio, noise_video, video_latent, audio_latent

        def on_step(done: int, total: int, sigma: float) -> None:
            progress(0.25 + 0.27 * done / max(total, 1), "sample",
                     f"step {done}/{total} sigma={sigma:.4f}",
                     step=done, step_total=total)

        marker = monotonic()
        with torch.inference_mode():
            # ``context`` is the raw ``[S, 5120]`` tower output; the DiT projects and
            # refines it once per forward (``_embed_and_pack``), which is what the
            # reference does with ``preprocess_text_embeds``.
            video, audio = sample_av(
                bundle.dit.forward,
                video,
                audio,
                context,
                payload,
                steps=steps,
                shift_video=shift_video,
                shift_audio=shift_audio,
                sampler=sampler,
                scheduler=scheduler,
                sigmas=schedule1 if sigmas is not None else None,
                guidance=guidance,
                attention_backend=attention_backend,
                seed=seed,
                on_step=on_step,
                should_cancel=cancel,
                inpaint=continuation,
                on_denoised=publish,
            )
        timings["sample_s"] = round(monotonic() - marker, 3)
        cancel()

        base_video = video.detach().clone()
        base_audio = audio.detach().clone()

    if on_pass1 is not None:
        # guide-mode downstream pins these exact latents; hand them over before
        # the upscale / second pass so the chain keeps moving
        on_pass1(base_video.detach().to("cpu", torch.float32),
                 base_audio.detach().to("cpu", torch.float32))

    if upscale_info is not None:
        marker = monotonic()
        progress(0.55, "upscale", "upscaling video latents")
        upscaler = runtime.upscaler()
        video_up = upscaler.upscale(
            video, mode=upscale["mode"], megapixels=upscale["megapixels"],
            p=upscale["p"], align=upscale["align"], scale=upscale["scale"],
            width=upscale["width"], height=upscale["height"])
        # the card must be free for the DiT forward and the VAEs
        upscaler.unload()
        timings["upscale_s"] = round(monotonic() - marker, 3)
        cancel()
        ctx.log_line(
            f"upscaled latent {tuple(video_up.shape[-2:])} "
            f"(pixels {final_width}x{final_height})"
        )

        if anchors:
            # The pack reserves rows on the *target* grid while the pass-1
            # latents sit on the old one; re-fit the anchors or the cond rows
            # cannot be broadcast (director: refit_keyframe_canvas).
            marker = monotonic()
            progress(0.57, "encode_materials", "re-fitting keyframes to the second-pass canvas")
            materials.refit_keyframes(
                bundle.video_vae, anchors, width=final_width, height=final_height,
                cache=material_cache, cache_tag=cache_tag,
                disk=ref_store, disk_tag=disk_tag,
            )
            timings["materials_refit_s"] = round(monotonic() - marker, 3)
            materials_meta["keyframes"] = [_anchor_meta(anchor) for anchor in anchors]
            cancel()

        # Second pass: its own seed / sigmas / shifts (production defaults are
        # the fixed 20240 seed and ``0.85, 0.5``); audio is re-noised from the
        # first pass result and sampled together with the video again.
        # the upscaler hands back a CPU latent; keep the pass-2 inputs together
        # on the compute device (the series' second pass pins them too)
        pass2_video = float(pass2["shift_video"])
        pass2_audio = float(pass2["shift_audio"])
        pass2_seed = int(pass2["seed"])
        pass2_sampler = normalize_sampler(pass2.get("sampler") or SECOND_PASS_SAMPLER)
        sigmas2 = tuple(float(value) for value in pass2["sigmas"])
        scale2 = audio_scale(pass2_video, pass2_audio)
        payload2 = {
            "sigma_shift_video": pass2_video,
            "sigma_shift_audio": pass2_audio,
            "seed": pass2_seed,
            "audio_scale": scale2,
        }
        if "text_token_tags" in payload:
            payload2["text_token_tags"] = payload["text_token_tags"]
        payload2.update(materials.conditioning(
            anchors, [*ref_blocks, *video_blocks], audio_blocks))
        video_up = video_up.to(device)
        audio_in = base_audio.to(device)
        marker = monotonic()
        progress(0.58, "sample_second", "sampling second pass")
        noise_v2, noise_a2 = prepare_noise(
            pass2_seed, tuple(video_up.shape), tuple(audio_in.shape))
        noise_v2, noise_a2 = noise_v2.to(device), noise_a2.to(device)
        cont2, publish2, context2 = (None, None, None)
        if second_pass is not None:
            cont2, publish2, context2 = second_pass(video_up, audio_in, noise_v2, noise_a2)
        if context2:
            ctx_anchors2, ctx_audio2 = context2
            dropped2 = materials.drop_keyframes(
                payload2, lambda kf: int(kf.get("resolved_frame_index", -1)) == 0)
            if dropped2:
                ctx.log_line(
                    f"guide: dropped {len(dropped2)} pass-2 keyframe(s) on the pinned head")
            materials.append_conditioning(
                payload2, keyframes=ctx_anchors2,
                audio_blocks=[ctx_audio2] if ctx_audio2 else ())
            ctx.log_line(
                f"guide: {len(ctx_anchors2)} pass-2 context blocks pinned"
                + (" + audio tail" if ctx_audio2 else ""))
        video, audio = initial_latents(
            video_up, audio_in, noise_v2, noise_a2, float(sigmas2[0]), scale2,
        )
        del video_up, noise_v2, noise_a2
        if device.type == "cuda":
            # hand the first pass's cached blocks back to this replica's driver
            # before the longer second-pass sequence asks for its own shapes
            with torch.cuda.device(device):
                torch.cuda.empty_cache()

        def on_step2(done: int, total: int, sigma: float) -> None:
            progress(0.58 + 0.26 * done / max(total, 1), "sample_second",
                     f"pass 2 step {done}/{total} sigma={sigma:.4f}",
                     step=done, step_total=total)

        with torch.inference_mode():
            video, audio = sample_av(
                bundle.dit.forward,
                video,
                audio,
                context,
                payload2,
                shift_video=pass2_video,
                shift_audio=pass2_audio,
                sampler=pass2_sampler,
                sigmas=sigmas2,
                guidance=guidance,
                attention_backend=attention_backend,
                seed=pass2_seed,
                on_step=on_step2,
                should_cancel=cancel,
                inpaint=cont2,
                on_denoised=publish2,
            )
        timings["second_pass_s"] = round(monotonic() - marker, 3)
        cancel()

    result: dict[str, Any] = {
        "video": video.detach(),
        "audio": audio.detach(),
        "base_video": base_video,
        "base_audio": base_audio,
        "upscale": upscale_info,
        "frame_count": frame_count,
        "width": final_width,
        "height": final_height,
        "timings": timings,
        "fingerprints": dict(bundle.fingerprints),
        "dtype": str(bundle.dit.dtype),
        "materials": materials_meta,
        "frames": None,
        "waveform": None,
    }
    if need_frames:
        frames, waveform, decode_timings = decode_latents(
            ctx, bundle, video, audio,
            frame_count=frame_count, progress=progress, cancel=cancel,
        )
        timings.update(decode_timings)
        result["frames"] = frames
        result["waveform"] = waveform
    result["timings_total_s"] = round(monotonic() - started, 3)
    return result


def run_generate(ctx: JobContext, params: dict[str, Any]) -> dict[str, Any]:
    config = ctx.config
    effective = effective_params(params)
    prompt = effective["prompt"]
    model = effective["model"]
    steps = effective["steps"]
    seed = effective["seed"]
    shift_video = effective["shift_video"]
    shift_audio = effective["shift_audio"]
    fps = effective["fps"]

    width, height = effective["width"], effective["height"]
    if width % 32 or height % 32:
        raise ValueError(f"canvas {width}x{height} must be a multiple of 32 on both axes")
    latents = empty_latents(width, height, effective["num_frames"])
    runtime = ctx.app_runtime

    started = monotonic()
    marker = monotonic()
    ctx.progress(1, "load", "loading models")
    bundle = runtime.get(
        model,
        on_stage=lambda message, fraction: ctx.progress(2 + 16 * fraction, "load", message),
        should_cancel=ctx.check_cancelled,
        loras=params.get("loras"),
    )
    load_s = round(monotonic() - marker, 3)
    ctx.check_cancelled()

    upscale_spec = effective["upscale"]
    second_stage = effective["second_stage"]

    fingerprints = dict(bundle.fingerprints)
    if upscale_spec is not None:
        fingerprints["latent_upscaler"] = runtime.upscaler_fingerprint()
    key = cache_key(config, effective, latents, fingerprints, bundle.dit.dtype)
    cache_dir = config.cache_dir / "results" / key
    disk_cache = config.cache_max_bytes > 0

    # The pass-1 identity is the pass-1 half of ``effective`` (no pass-2 knobs, no
    # upscale) and no upscaler fingerprint: the upscaler never touches pass 1,
    # so a changed upscale target must not strand an otherwise valid entry.
    base_fingerprints = {name: value for name, value in fingerprints.items()
                         if name != "latent_upscaler"}
    base_id = base_key(config, effective, latents, base_fingerprints, bundle.dit.dtype)
    # known before the render: the pass-2 grid is the upscale target, so the hit
    # path can tell whether a delivered clip's stage latents still exist
    upscale_info = (_upscale_info(upscale_spec, latents, effective["pass2"])
                    if upscale_spec is not None else None)
    second_id = (second_key(
        config, effective, latents,
        (1, latents["video"].shape[1], *upscale_info["latent"]),
        fingerprints, bundle.dit.dtype)
        if upscale_info is not None else None)

    if disk_cache:
        # hold the lease across the probe and the copy: a sweep in another
        # worker must not drop the entry between the two
        with diskcache.lease(cache_dir):
            cached = _cache_files(cache_dir)
            if cached is not None and _latents_complete(config, base_id, second_id,
                                                        second_stage):
                ctx.log_line(f"result cache hit {key[:16]}", level="info")
                out_dir = ctx.output_dir
                _link_or_copy(cache_dir / MP4_NAME, out_dir / MP4_NAME)
                _link_or_copy(cache_dir / WAV_NAME, out_dir / WAV_NAME)
                diskcache.touch(cache_dir)
                with wave.open(str(out_dir / WAV_NAME), "rb") as fh:
                    audio_seconds = fh.getnframes() / fh.getframerate()
                final_width = effective["width"]
                final_height = effective["height"]
                if upscale_info is not None:
                    final_width = int(upscale_info["width"])
                    final_height = int(upscale_info["height"])
                result = _result(ctx, effective, latents, key, hit=True,
                                 timings={"load_s": load_s},
                                 audio_seconds=audio_seconds,
                                 output_size=(final_width, final_height),
                                 upscale=upscale_info)
                result["meta"]["latent_cache"] = _latent_report(config, base_id, second_id)
                return result
            if cached is not None:
                # the mp4 is there but a stage latent is not: returning the hit
                # would leave 仅二采 (or a third pass) with nothing to start from
                ctx.log_line(
                    f"result cache hit {key[:16]} but its stage latents are missing; "
                    "rendering to rebuild the chain", level="info")

    base = None
    if second_stage == "direct":
        if not disk_cache:
            raise RuntimeError(
                "second_stage='direct' (仅二采) reads the pass-1 latents from the "
                "disk cache, which is disabled (--cache-none / --cache-max-gb 0)")
        base = _load_latent(config, base_id)
        if base is None:
            raise RuntimeError(
                "second_stage='direct' (仅二采) reuses the pass-1 latents of an "
                "earlier run, but none are cached for this prompt / materials / "
                f"canvas / pass-1 schedule (pass-1 key {base_id[:16]}); run the same "
                "clip once with second_stage='pair' first")
    elif second_stage == "pair" and disk_cache:
        # pass 1 is deterministic for a given seed / schedule, so an earlier
        # run's latents are the tensor this run would sample again
        base = _load_latent(config, base_id)
        if base is not None:
            ctx.log_line(
                f"reusing cached pass-1 latents {base_id[:16]}; sampling pass 2 only")

    rendered = render_clip(
        ctx,
        runtime,
        prompt=prompt,
        latents=latents,
        model=model,
        steps=steps,
        sigmas=effective["pass1"].get("sigmas"),
        seed=seed,
        shift_video=shift_video,
        shift_audio=shift_audio,
        sampler=effective["sampler"],
        scheduler=effective["scheduler"],
        guidance=effective["guidance"],
        loras=params.get("loras"),
        attention_backend=effective["attention_backend"],
        upscale=upscale_spec,
        base_latents=base,
        keyframes=params.get("keyframes") or [],
        references=params.get("references") or [],
        videos=params.get("videos") or [],
        audios=params.get("audios") or [],
        ref_image_size=effective["ref_image_size"],
        fps=fps,
        pass2=effective["pass2"],
        material_cache=getattr(runtime, "material_cache", None),
        progress=lambda fraction, stage, message, **extra: ctx.progress(
            2 + 92 * fraction, stage, message, **extra),
        cancel=ctx.check_cancelled,
    )
    timings = dict(rendered["timings"])
    timings["load_s"] = load_s
    ctx.check_cancelled()

    # Stage latents are cached by default, each under its own identity:
    #   pass 1 -> what 仅二采 (direct) starts from, and a future third pass too
    #   pass 2 -> what a future third pass starts from instead of resampling
    # They share the disk budget and are evicted LRU like the result cache.
    latent_cache: dict[str, Any] = {
        "pass1": {"key": base_id, "reused": base is not None,
                  "cached": _latent_present(config, base_id)},
    }
    if base is None and disk_cache:
        latent_cache["pass1"]["cached"] = _cache_latent(
            ctx, config, base_id, rendered["base_video"], rendered["base_audio"], {
                "key": base_id,
                "pass": 1,
                "params": {name: value for name, value in effective.items()
                           if name not in _PASS1_ONLY_DROP},
                "latents": {"video": list(rendered["base_video"].shape),
                            "audio": list(rendered["base_audio"].shape),
                            "frame_count": latents["frame_count"]},
                "checkpoints": base_fingerprints,
            }, "pass-1")
    if rendered["upscale"] is not None:
        second_id = second_key(config, effective, latents, rendered["video"].shape,
                               fingerprints, bundle.dit.dtype)
        latent_cache["pass2"] = {"key": second_id, "cached": False}
        if disk_cache:
            latent_cache["pass2"]["cached"] = _cache_latent(
                ctx, config, second_id, rendered["video"], rendered["audio"], {
                    "key": second_id,
                    "pass": 2,
                    "params": {name: value for name, value in effective.items()
                               if name not in _PASS2_ONLY_DROP},
                    "latents": {"video": list(rendered["video"].shape),
                                "audio": list(rendered["audio"].shape),
                                "frame_count": latents["frame_count"]},
                    "upscale": rendered["upscale"],
                    "checkpoints": fingerprints,
                }, "pass-2")
    # every stage latent is on disk now and the deliverable is decoded; drop the
    # card copies so the next clip starts from a clean allocator
    rendered.pop("base_video", None)
    rendered.pop("base_audio", None)
    rendered.pop("video", None)
    rendered.pop("audio", None)

    frames = rendered["frames"]
    waveform = rendered["waveform"]
    audio_seconds = waveform.shape[-1] / AUDIO_SAMPLE_RATE
    final_width, final_height = rendered["width"], rendered["height"]

    marker = monotonic()
    ctx.progress(94, "encode", "writing audio.wav")
    out_dir = ctx.output_dir
    media.write_wav(out_dir / WAV_NAME, waveform, AUDIO_SAMPLE_RATE)
    ctx.progress(96, "encode", "encoding clip.mp4")
    # the encoder consumes 8-bit RGB everywhere else (segment joins, export
    # copies); convert once here so the frame path is uint8 end to end
    frames = (frames.clamp(0.0, 1.0).mul(255.0).round()
              .to(torch.uint8).contiguous())
    media.encode_mp4(out_dir / MP4_NAME, frames, waveform, fps=fps, sample_rate=AUDIO_SAMPLE_RATE)
    timings["encode_s"] = round(monotonic() - marker, 3)
    del frames, waveform
    ctx.check_cancelled()

    timings["total_s"] = round(monotonic() - started, 3)
    result = _result(ctx, effective, latents, key, hit=False, timings=timings,
                     audio_seconds=audio_seconds, output_size=(final_width, final_height),
                     upscale=rendered["upscale"])
    result["meta"]["latent_cache"] = latent_cache
    meta = {
        "cache_key": key,
        "params": effective,
        "latents": {
            "video": (list(rendered["upscale"]["latent"]) if rendered["upscale"]
                      else list(latents["video"].shape)),
            "audio": list(latents["audio"].shape),
            "frame_count": latents["frame_count"],
            "audio_t": latents["audio_t"],
        },
        "upscale": rendered["upscale"],
        "second_stage": second_stage,
        "latent_cache": latent_cache,
        "materials": rendered["materials"],
        "checkpoints": fingerprints,
        "timings": timings,
        "files": [entry["name"] for entry in result["files"]],
    }
    if disk_cache:
        try:
            with diskcache.lease(cache_dir):
                _publish(cache_dir, [out_dir / MP4_NAME, out_dir / WAV_NAME], meta)
        except Exception as exc:  # a read-only cache must not fail the generation
            log.warning("result cache publish failed for %s: %s", key[:16], exc)
            ctx.log_line(f"result cache publish failed: {exc}", level="warning")
        else:
            diskcache.sweep(config.cache_dir, config.cache_max_bytes, keep=(cache_dir,))
    if torch.cuda.is_available():
        device = torch.device(runtime.device)
        streamer = bundle.dit.streamer.stats
        stream_info = {
            "h2d_gbps": streamer.get("h2d_gbps"),
            "h2d_bytes": streamer.get("h2d_bytes"),
            "gpu_moves": streamer.get("gpu_moves"),
            "shell_bytes": bundle.dit.stats.get("shell_bytes"),
            "shell_uploads": bundle.dit.stats.get("shell_uploads"),
        }
        meta["stream"] = stream_info
        result["meta"]["stream"] = stream_info
        ctx.log_line(
            f"peak VRAM: {torch.cuda.max_memory_allocated(device) / (1 << 30):.2f}GB, "
            f"now {torch.cuda.memory_allocated(device) / (1 << 30):.2f}GB; "
            f"H2D {streamer.get('h2d_gbps')}GB/s over {streamer.get('gpu_moves')} moves, "
            f"shell {bundle.dit.stats.get('shell_bytes', 0) / (1 << 30):.2f}GB "
            f"uploaded {bundle.dit.stats.get('shell_uploads', 0)}x"
        )
    return result


def _result(
    ctx: JobContext,
    effective: dict[str, Any],
    latents: dict[str, Any],
    key: str,
    *,
    hit: bool,
    timings: dict[str, float],
    audio_seconds: float,
    output_size: tuple[int, int],
    upscale: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out_dir = ctx.output_dir
    files = []
    for name, content_type in ((MP4_NAME, "video/mp4"), (WAV_NAME, "audio/wav")):
        path = out_dir / name
        files.append({
            "name": name,
            "subfolder": ctx.job["id"],
            "bytes": path.stat().st_size,
            "content_type": content_type,
        })
    frame_count = latents["frame_count"]
    return {
        "kind": "generate",
        "files": files,
        "meta": {
            "model": effective["model"],
            "prompt_chars": len(effective["prompt"]),
            "width": output_size[0],
            "height": output_size[1],
            "base_width": effective["width"],
            "base_height": effective["height"],
            "upscale": upscale,
            "second_stage": effective.get("second_stage") or "off",
            "frames": frame_count,
            "fps": effective["fps"],
            "duration_s": round(frame_count / effective["fps"], 3),
            "audio_s": round(audio_seconds, 3),
            "audio_sample_rate": AUDIO_SAMPLE_RATE,
            "steps": effective["steps"],
            "seed": effective["seed"],
            "shift_video": effective["shift_video"],
            "shift_audio": effective["shift_audio"],
            "pass1": effective.get("pass1"),
            "pass2": ({"sigmas": list(effective["pass2"]["sigmas"]),
                       "steps": effective["pass2"]["steps"],
                       "seed": effective["pass2"]["seed"],
                       "shift_video": effective["pass2"]["shift_video"],
                       "shift_audio": effective["pass2"]["shift_audio"]}
                      if effective.get("pass2") else None),
            "latent_video": list(upscale["latent"]) if upscale else list(latents["video"].shape),
            "latent_audio": list(latents["audio"].shape),
            "materials": {
                "keyframes": len(effective.get("keyframes") or []),
                "references": len(effective.get("references") or []),
                "videos": len(effective.get("videos") or []),
                "audios": len(effective.get("audios") or []),
                "reference_drops": int(effective.get("reference_drops") or 0),
                "ref_image_size": effective.get("ref_image_size") or "match",
            },
            "cache": {"key": key, "hit": hit},
            "timings": timings,
        },
    }
