"""Multi-segment series: chain segments through the director's continuation.

Each segment is rendered by :func:`h3svc.pipelines.generate.render_clip`.  The
geometry is the director's (``director/h3_motion_context.generation_frame_budget``):

* a standalone segment samples ``17k+5`` frames and exports all of them;
* a segment that pins the previous tail samples ``17(k+n)+5`` frames, where
  ``17n+5`` frames are the frozen head (``n = (context-5)//17``, so 22 frames
  -> 7 latent steps), and exports ``17k`` -- the head is trimmed off the decode.

Pass 1 continues from the previous segment's **pass-1** latent, pass 2 from its
**pass-2** latent (the director never mixes the two).  Finished per-segment
latents are content-addressed so a re-run only renders the segments whose
prompt or upstream changed.

Segments run as independent asyncio tasks, one per segment, and each asks
:class:`h3svc.chain.ChainScheduler` for a card.  The two director mechanisms are
mutually exclusive, exactly as in ``director/batch_phases`` and
``director/second_sampling``:

* ``guide`` (director ``apply_motion_context``) puts the upstream tail into the
  conditioning keyframe channel and runs in chain order -- its source is the
  upstream's *finished* latent, and it never also writes the latent head
  ("两个都做 = 都不做").
* ``continue`` (director ``apply_latent_continue``) writes the latent head with
  a cone mask and follows the upstream's live x0 through
  :class:`h3svc.continuity.X0Relay`, ``x0_lag`` steps behind -- the
  data-parallel wavefront that lets chain segments share cards.

The job runs in three model phases, never interleaved:

1. **text** -- every rendered prompt (and its reference materials) is encoded in
   one text-tower residency on the anchor card, then the tower is dropped. No
   DiT is resident: the job keys its cache from checkpoint *stats*
   (``ModelRuntime.identity``), because a pinned 22.7 GB tower beside an
   already-pinned 18 GB DiT fails to pin and OOMs the next sampling pass;
2. **VAE (materials)** -- every rendered segment's uploads are encoded in one
   VAE residency, again without the DiT or the text tower; ``render_clip``
   later hits the same process-wide latent cache;
3. **DiT** -- every segment samples (cards hop between chains); no decode
   worker runs, so a card never swaps between DiT streaming and VAE decode;
4. **VAE (decode)** -- only after every segment has sampled do the decode
   workers pop cards and decode; the pair is parked in host memory throughout.

The coordinator consumes the decoded segments in timeline order and writes the
MP4, so a slow early segment never stalls a fast later one from being encoded.

「选择运行」 (``indices``) is the director's ``runSelectEnabled`` + ``runSelection``:
only the checked segments sample, the timeline keeps every position, and an
unchecked segment is filled from its content-key cache (or its positional slot,
the director's ``allow_stale``) because a downstream checked segment still pins
its predecessor's latent.  The deliverable is only the checked footage — one
clip per run of timeline-adjacent checked indices, never joined across a gap —
so the first run becomes ``clip.mp4`` and the following runs ``run_02.mp4`` …
exactly like the director binding ``combined`` to the first run clip.

仅二采 (``second_stage='direct'``, the director's ``secondSample``) skips pass 1
entirely: every selected segment resamples pass 2 from its cached pass-1 latent
(positional slot when its content key moved) and upscales to the pass-2 canvas.
A selected segment's pin comes from the predecessor's **pass-2** latent — this
run's sampled latent, or the cached one for an unchecked predecessor; a first-pass
latent is never bound to a second pass (same discipline as the director).  When
the predecessor's pass-2 latent is missing and a selected segment needs it, the
run fails with that segment named instead of producing a hard cut in its place.

一采+二采 with **two weight sets** (``second.model`` / ``second.loras`` differing
from pass 1) runs as two phases inside one submission: every segment's pass 1
first (latents into their positional slots, nothing decoded), then the pass-1
checkpoints are handed back to the OS, then every segment's pass 2 from those
slots with the pass-2 set.  The service holds one weight set at any moment, the
pass-1 environment is never decoded for the deliverable, and the film is decoded
and exported once.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import logging
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import torch

from .. import diskcache, fingerprint, materials, media, seam
from ..chain import POLICY_AUTO, ChainScheduler
from ..continuity import (
    CONTINUITY_MODE_GUIDE,
    DEFAULT_X0_LAG,
    X0_LAG_FINAL,
    X0Relay,
    build_context_anchors,
    build_continuation,
    resolve_continuity_mode,
    snap_context_frames,
)
from ..models.latent import align_frame_count, empty_latents
from ..models.runtime import sol_vae
from ..models.te_tokenizer import PromptTokenizer
from ..models.upscaler import MODE_MEGAPIXELS, target_final_pixels
from ..sampling import audio_scale, build_sigmas
from ..util import atomic_write_json, monotonic
from .. import slots
from .base import JobContext
from .generate import (
    AUDIO_SAMPLE_RATE,
    MP4_NAME,
    WAV_NAME,
    _link_or_copy,
    _prepare_materials,
    _publish,
    decode_latents,
    effective_pass1,
    effective_pass2,
    finalize_text,
    material_signature,
    prepare_text_core,
    render_clip,
)

log = logging.getLogger(__name__)

#: 11: per-step head refresh on the seam — ``continue`` now writes the
#: upstream's newest x0 (step >= current) into its latent head every sampler
#: step (director r315 ``H3MG_PREFIX_REFRESH``), so clips that froze the head on
#: the cold-start snapshot are not interchangeable with new ones.
#: 9: director parity for the seam — guide pins its anchors from the upstream's
#: step-lag x0 (not its finished latent) and both modes pace every sampler step
#: against the upstream's same-step publish (``bus.wait(prev, step)``). Old
#: entries were rendered without the wavefront.
#: 8: guide is anchors-only (it no longer stacks a latent-head continuation on
#: top of the conditioning anchors).
#: 6: 「选择运行」 — a subset run's timeline identity carries ``indices``; its
#: clip covers only the checked segments, so it must not alias a full run.
#: 5: per-request LoRA set — merged into the DiT host tensors, so cached
#: segments are only interchangeable within one set.
#: 9: the director's audio post-chain — comfy VAEDecodeAudio level
#: normalization on every decode plus the body-head ring mute in the segment
#: clip; older cached clips carry raw (clipped, unmuted) audio.
SERIES_CACHE_VERSION = 11
BASE_PROGRESS = 8.0
WORK_PROGRESS = 82.0

#: cold-start takes (one per pinned segment) block up to the upstream's first
#: step; they run on their own threads so the segment can build its card and
#: DiT while it waits
_COLD_START_POOL = ThreadPoolExecutor(max_workers=8,
                                      thread_name_prefix="coldstart")

#: per-segment deliverables in the job's output dir; the segment cache keeps the
#: same two files so a warm run can skip both sampling and VAE decode
SEGMENT_MP4 = "seg_%04d.mp4"
SEGMENT_WAV = "seg_%04d.wav"
SEGMENT_CLIP = "clip.mp4"
SEGMENT_AUDIO = "audio.wav"
#: a 「选择运行」 with gaps yields one clip per run; run 1 is ``clip.mp4``
RUN_MP4 = "run_%02d.mp4"
RUN_WAV = "run_%02d.wav"


def segment_clip_names(index: int) -> tuple[str, str]:
    """Output-file names for segment ``index`` (0-based, like the export API)."""
    number = int(index) + 1
    return SEGMENT_MP4 % number, SEGMENT_WAV % number


def segment_geometry(num_frames: int, context_frames: int | float | None) -> dict[str, int]:
    """``(sample, trim, export)`` frames for one segment, director arithmetic."""
    sample0 = align_frame_count(max(5, int(num_frames)))
    if not context_frames:
        return {"sample_frames": sample0, "trim_frames": 0, "export_frames": sample0,
                "context_frames": 0}
    frames = snap_context_frames(context_frames)
    cycles = (int(frames) - 5) // 17
    if cycles < 1:
        raise ValueError(
            f"continuity: {frames} context frames carry no whole latent cycle (need >= 22)"
        )
    sample = sample0 + 17 * cycles
    trim = 17 * cycles + 5
    return {"sample_frames": sample, "trim_frames": trim,
            "export_frames": sample - trim, "context_frames": int(frames)}


def build_plan(params: dict[str, Any]) -> dict[str, Any]:
    """Resolve validated params into per-segment specs with empty latents."""
    segments = params["segments"]
    continuity = params.get("continuity") or {}
    enabled = bool(continuity.get("enabled", True)) and len(segments) > 1
    width, height = int(params["width"]), int(params["height"])
    pass1 = effective_pass1(params)
    pass2 = effective_pass2(params, pass1)
    base_seed = int(pass1["seed"])
    # 「选择运行」: ``indices`` is None for a full run (the director treats a
    # disabled switch, an empty check list and "everything checked" alike).
    raw = params.get("indices")
    picked = None if raw is None else frozenset(int(i) for i in raw)
    specs = []
    for index, row in enumerate(segments):
        # the director's jobs mix chains inside one request: a segment may set
        # ``continuity: false`` to start a new chain, and carries its own frame
        # budget (17k+5 standalone, 17k+5 visible with a pin).
        pinned = enabled and index > 0 and row.get("continuity") is not False
        row_frames = row.get("num_frames")
        geo = segment_geometry(
            int(row_frames if row_frames is not None else params["num_frames"]),
            continuity.get("context_frames") if pinned else 0,
        )
        latents = empty_latents(width, height, geo["sample_frames"])
        specs.append({
            "index": index,
            # unchecked segments keep their timeline position but never sample
            "render": picked is None or index in picked,
            "prompt": row["prompt"],
            # the director has ONE seed for the whole run (nodes/director.py
            # hands ``int(seed)`` to every segment), so an unset segment seed
            # must not drift per index or the chain diverges from segment 2 on.
            "seed": int(row["seed"]) if row.get("seed") is not None else base_seed,
            "pinned": pinned,
            "trim_frames": geo["trim_frames"],
            "export_frames": geo["export_frames"],
            "context_frames": geo["context_frames"],
            "keyframes": list(row.get("keyframes") or ()),
            "references": list(row.get("references") or ()),
            "videos": list(row.get("videos") or ()),
            "audios": list(row.get("audios") or ()),
            "reference_drops": int(row.get("reference_drops") or 0),
            "latents": latents,
        })
    return {
        "model": params.get("model") or "ref2va",
        "width": width,
        "height": height,
        "ref_image_size": params.get("ref_image_size") or "match",
        "fps": int(params.get("fps") or 24),
        "steps": pass1["steps"],
        "shift_video": pass1["shift_video"],
        "shift_audio": pass1["shift_audio"],
        "sampler": pass1["sampler"],
        "scheduler": pass1["scheduler"],
        "guidance": (float(params["guidance"])
                     if params.get("guidance") is not None else 1.0),
        # resolved (path, strength) pairs; None keeps the service default set
        # (``--lora``), the checkpoints block fingerprints whichever runs
        "loras": params.get("loras"),
        "attention_backend": params.get("attention_backend") or "",
        # job-level text encoder (one context per segment, both passes share it)
        "te_backend": params.get("te_backend") or "",
        # the independent pass-2 model config (None / "" = follow pass 1)
        "second_model": (params.get("second") or {}).get("model")
                        or params.get("model") or "ref2va",
        "second_loras": (params.get("second") or {}).get("loras"),
        "second_attention_backend": (params.get("second") or {}).get("attention_backend") or "",
        "vae": params.get("vae") or "sol",
        "pass1": pass1,
        "pass2": pass2,
        "upscale": params.get("upscale"),
        # 仅二采: skip pass 1, resample every selected segment from its cached
        # pass-1 latent (the director's secondSample one-shot)
        "direct": params.get("second_stage") == "direct",
        # None = every segment runs (see ``build_plan``)
        "indices": sorted(picked) if picked is not None else None,
        # None = every replica; [] = the director's 关闭 (one card); a list
        # restricts the scheduler -- not part of any cache key, the pixels are
        # the same whichever card produced them
        "cards": (None if params.get("pipeline_cards") is None
                  else list(params["pipeline_cards"])),
        # legacy scalar, kept for consumers that only know the megapixel mode
        "upscale_megapixels": (float(params["upscale"]["megapixels"])
                               if params.get("upscale")
                               and params["upscale"]["mode"] == MODE_MEGAPIXELS else 0.0),
        "continuity": dict(continuity),
        "enabled": enabled,
        "continuity_mode": resolve_continuity_mode(continuity.get("mode")),
        "seam_min": float(continuity.get("seam_min", 0.10)),
        "write_head": bool(continuity.get("write_head", True)),
        "audio_context_frames": int(continuity.get("audio_context_frames") or 24),
        "x0_lag": int(continuity.get("x0_lag", DEFAULT_X0_LAG)),
        "segments": specs,
    }


def _digest(body: dict[str, Any]) -> str:
    raw = json.dumps(body, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _lora_pairs(value: Any) -> list[list[Any]]:
    return [[Path(path).name, strength] for path, strength in (value or ())]


def _pair_weights_differ(plan: dict[str, Any]) -> bool:
    """Whether pass 2 of this plan names a different weight set than pass 1.

    Same rule as the API's ``_pair_weights_differ`` and
    ``slots._second_structure``: an absent ``second_loras`` follows pass 1, an
    explicit list (including ``[]``) is a set of its own, and an
    attention-kernel swap does not count.
    """
    if plan.get("upscale") is None:
        return False
    if (plan.get("second_model") or plan["model"]) != plan["model"]:
        return True
    loras2 = plan.get("second_loras")
    return loras2 is not None and _lora_pairs(loras2) != _lora_pairs(plan["loras"])


def second_plan_key(plan: dict[str, Any]) -> dict[str, Any]:
    """The pass-2 model config, but only when a second pass runs with a
    configuration that differs from pass 1.

    ``{}`` keeps every existing cache / slot identity unchanged for the normal
    run where both passes share one configuration (or only pass 1 runs).
    """
    if plan.get("upscale") is None:
        return {}
    model2 = plan.get("second_model") or plan["model"]
    loras2 = plan.get("second_loras")
    backend2 = plan.get("second_attention_backend") or ""
    differs = (model2 != plan["model"]
               or (loras2 is not None and _lora_pairs(loras2) != _lora_pairs(plan["loras"]))
               or backend2 != (plan["attention_backend"] or ""))
    if not differs:
        return {}
    out: dict[str, Any] = {"model": model2, "attention_backend": backend2,
                           "loras": None if loras2 is None else _lora_pairs(loras2)}
    return out


def _segment_key(
    config,
    plan: dict[str, Any],
    spec: dict[str, Any],
    fingerprints: dict[str, Any],
    dtype: str,
    upstream: str | None,
) -> str:
    latents = spec["latents"]
    body = {
        "version": SERIES_CACHE_VERSION,
        "kind": "series-segment",
        "prompt": spec["prompt"],
        "model": plan["model"],
        "canvas": [plan["width"], plan["height"]],
        "sample_frames": latents["frame_count"],
        "latent_video": list(latents["video"].shape),
        "latent_audio": list(latents["audio"].shape),
        "steps": plan["steps"],
        "seed": spec["seed"],
        "shift_video": plan["shift_video"],
        "shift_audio": plan["shift_audio"],
        "sampler": plan["sampler"],
        "scheduler": plan["scheduler"],
        "guidance": plan["guidance"],
        "loras": [[Path(path).name, strength]
                  for path, strength in (plan["loras"] or [])],
        "attention_backend": plan["attention_backend"],
        "te_backend": plan.get("te_backend") or "",
        "upscale": plan["upscale"],
        "pinned": spec["pinned"],
        "trim_frames": spec["trim_frames"],
        "context_frames": spec["context_frames"],
        "continuity_mode": plan["continuity_mode"] if spec["pinned"] else "off",
        "ref_image_size": plan["ref_image_size"],
        "pass1": {key: plan["pass1"][key]
                  for key in ("steps", "seed", "shift_video", "shift_audio",
                              "sigmas", "sampler", "scheduler")
                  if key in plan["pass1"]},
        "pass2": {"sigmas": list(plan["pass2"]["sigmas"]), "seed": plan["pass2"]["seed"],
                  "shift_video": plan["pass2"]["shift_video"],
                  "shift_audio": plan["pass2"]["shift_audio"],
                  "sampler": plan["pass2"]["sampler"]},
        "keyframes": material_signature(spec["keyframes"]),
        "references": material_signature(spec["references"]),
        "videos": material_signature(spec["videos"]),
        "audios": material_signature(spec["audios"]),
        "audio_context_frames": plan["audio_context_frames"] if spec["pinned"] else 0,
        "seam_min": plan["seam_min"],
        "write_head": plan["write_head"],
        "x0_lag": plan["x0_lag"] if spec["pinned"] else 0,
        "upstream": upstream,
        "device": (config.device if len(config.replica_devices) == 1
                   else torch.device(config.device).type),
        "dtype": dtype,
        "checkpoints": fingerprints,
    }
    second = second_plan_key(plan)
    if second:
        # a pass-2 config that differs from pass 1 changes the deliverable
        body["second"] = second
    if any(kf.get("mode") == "text" for kf in spec["keyframes"]):
        # text anchors are prompt time codes, so fps is part of their identity;
        # segments without them keep their historical key
        body["fps"] = plan["fps"]
    return _digest(body)


def _selection_runs(specs: list[dict[str, Any]], needed: list[int]) -> list[list[int]]:
    """Runs of timeline-adjacent rendered positions, as segment indices.

    「选择运行」 delivers only the checked footage, never joined across a gap:
    ``#3,#4,#5,#9`` is two clips.  A full run is one run -- the single-clip
    path the job took before selection existed.
    """
    runs: list[list[int]] = []
    for pos in needed:
        index = int(specs[pos]["index"])
        if runs and index == runs[-1][-1] + 1:
            runs[-1].append(index)
        else:
            runs.append([index])
    return runs


def resolve_pipeline_cards(
    selected: list[int] | None, all_cards: list[int], home: int
) -> list[int]:
    """Replicas this job may schedule on (the director's ``pipeline_cards``).

    ``None`` = every replica (the service default); a non-empty list = exactly
    those; ``[]`` = the director's ``关闭``: one card, this job's own.
    """
    if selected is None:
        return list(all_cards)
    if selected:
        return list(selected)
    return [home]


def _series_key(plan: dict[str, Any], segment_keys: list[str]) -> str:
    return _digest({
        "version": SERIES_CACHE_VERSION,
        "kind": "series",
        "segments": segment_keys,
        "fps": plan["fps"],
        # the joined clip covers only the checked segments, so the selection is
        # part of the timeline identity (None for a full run)
        "indices": plan["indices"],
    })


def _segment_dir(config, key: str) -> Path:
    return config.cache_dir / "segments" / key


def _segment_meta(config, key: str) -> dict[str, Any]:
    try:
        return json.loads((_segment_dir(config, key) / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_segment_clip(config, key: str, clip: Path, audio: Path,
                       meta_extra: dict[str, Any]) -> None:
    """Publish a finished segment next to its latents (hard link when possible)."""
    if config.cache_max_bytes <= 0:
        return
    root = _segment_dir(config, key)
    with diskcache.lease(root):
        root.mkdir(parents=True, exist_ok=True)
        _link_or_copy(clip, root / SEGMENT_CLIP)
        _link_or_copy(audio, root / SEGMENT_AUDIO)
        meta = _segment_meta(config, key)
        meta.update(meta_extra)
        atomic_write_json(root / "meta.json", meta)
    diskcache.sweep(config.cache_dir, config.cache_max_bytes, keep=(root,))


def _load_segment(config, key: str) -> tuple[dict, dict] | None:
    if config.cache_max_bytes <= 0:
        return None
    root = _segment_dir(config, key)
    base_path, final_path = root / "base.pt", root / "final.pt"
    if not (base_path.is_file() and final_path.is_file()):
        return None
    with diskcache.lease(root):
        try:
            base = torch.load(str(base_path), map_location="cpu", weights_only=False)
            final = torch.load(str(final_path), map_location="cpu", weights_only=False)
        except Exception as exc:  # a truncated cache entry must not poison the run
            log.warning("segment cache %s unreadable (%s); re-rendering", key[:16], exc)
            shutil.rmtree(root, ignore_errors=True)
            return None
    diskcache.touch(root)
    return base, final


def _save_segment(config, key: str, base: dict, final: dict, meta: dict[str, Any]) -> None:
    if config.cache_max_bytes <= 0:
        return
    root = _segment_dir(config, key)
    with diskcache.lease(root):
        root.mkdir(parents=True, exist_ok=True)
        for name, payload in (("base.pt", base), ("final.pt", final)):
            tmp = root / f".{name}.{id(payload)}.tmp"
            torch.save(payload, str(tmp))
            tmp.replace(root / name)
        atomic_write_json(root / "meta.json", meta)
    diskcache.sweep(config.cache_dir, config.cache_max_bytes, keep=(root,))


def _latent_pair(video: torch.Tensor, audio: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        "video": video.detach().to("cpu", torch.float32),
        "audio": audio.detach().to("cpu", torch.float32),
    }


def _trim(frames: torch.Tensor, waveform: torch.Tensor, trim_frames: int, fps: int):
    """Drop the frozen head; keep audio exactly as long as the remaining video."""
    if trim_frames > 0:
        frames = frames[:, :, int(trim_frames):]
        drop = int(round(int(trim_frames) / float(fps) * AUDIO_SAMPLE_RATE))
        if drop > 0 and int(waveform.shape[-1]) > drop:
            waveform = waveform[..., drop:]
    want = int(round(int(frames.shape[2]) / float(fps) * AUDIO_SAMPLE_RATE))
    if int(waveform.shape[-1]) > want:
        waveform = waveform[..., :want]
    return frames, waveform


def _decode_segment(
    ctx: JobContext,
    runtime: Any,
    latents: dict[str, torch.Tensor],
    frame_count: int,
    progress=None,
    cancel=None,
    tag: str = "",
    vae: str = "video",
    release_resident: bool = True,
    park: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Decode on the replica that was handed to the decode worker.

    Runs inside ``run_in_replica`` so the VAEs belong to that card.  A card
    that only decodes loads the VAEs alone (``runtime.vaes``), never the DiT.
    Pixels leave the card as 8-bit RGB: the writer needs uint8 anyway,
    and holding every segment's float frames would cost 4x the RAM while the
    ordered write waits for the prefix.

    ``park=False`` (the unified tail pool) leaves the decoder resident so the
    next segment on this card does not re-upload ~1.2 s of VAE weights; the
    pool parks each card once when it ends.
    """
    # a mid-chain decode hands the card straight back to sampling, so its
    # resident block window must stay: re-streaming those blocks would cost
    # every later forward on this card
    if release_resident:
        release = getattr(runtime, "release_dit_resident", None)
        if release is not None:
            release()
    bundle = runtime.vaes()
    # the cached latents live on CPU; the audio VAE does not move its input
    device = bundle.device
    frames, waveform, timings = decode_latents(
        ctx, bundle, latents["video"].to(device), latents["audio"].to(device),
        frame_count=frame_count, progress=progress, cancel=cancel, tag=tag,
        vae=vae, park=park,
    )
    with torch.inference_mode():
        # decode_latents made these inside inference_mode: no in-place updates
        # (outside the mode they raise), and out-of-place copies are free here
        pixels = frames.mul(255.0).clamp(0.0, 255.0).to(torch.uint8).cpu()
    return pixels, waveform, timings


class _BandContext:
    """A ``JobContext`` view that maps one phase's 0..100 onto a band.

    A 一采+二采 job that needs two weight sets runs the whole first pass and
    then the whole second pass in one submission; each phase has its own
    start-to-finish percent, and the job bar still only moves forward.  Every
    other attribute is the real context's (``log_line``, ``job``, ``config``,
    ``output_dir``, ``check_cancelled`` …).
    """

    __slots__ = ("_base", "_lo", "_hi", "_label")

    def __init__(self, base: JobContext, lo: float, hi: float, label: str) -> None:
        self._base = base
        self._lo = float(lo)
        self._hi = float(hi)
        self._label = label

    def progress(self, percent: float, stage: str, message: str | None = None,
                 **detail: Any) -> None:
        pct = self._lo + (self._hi - self._lo) * max(
            0.0, min(100.0, float(percent))) / 100.0
        if message:
            message = f"{self._label}：{message}"
        detail.setdefault("pass", self._label)
        self._base.progress(pct, stage, message, **detail)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


async def run_series(ctx: JobContext, params: dict[str, Any]) -> dict[str, Any]:
    """Entry point: a pair run with two weight sets is split into two phases.

    This service holds one weight set at a time, so ``second_stage='pair'``
    whose pass-2 checkpoint / LoRA differs cannot interleave the two passes
    inside one render.  It runs as 一采 for the whole film (latents to their
    slots), then 二采 for the whole film from those slots -- one submission,
    one weight set resident at any moment, one decode.  Everything else,
    including a pair run on one weight set, is the single call below.
    """
    plan = build_plan(params)
    if plan["upscale"] is not None and not plan["direct"] and _pair_weights_differ(plan):
        return await _run_pair_in_two_phases(ctx, params, plan)
    return await _run_series(ctx, params)


async def _run_pair_in_two_phases(
    ctx: JobContext, params: dict[str, Any], plan: dict[str, Any]
) -> dict[str, Any]:
    second = second_plan_key(plan) or {}
    ctx.log_line(
        "二采用另一套权重，改为一采+二采两阶段跑："
        f"一采 {plan['model']} + {len(plan['loras'] or [])} LoRA → 二采 "
        f"{second.get('model') or plan['model']} + "
        f"{len(second.get('loras') or [])} LoRA；"
        "两阶段之间释放上一套权重，整片只解一次码")
    # Pass 1: every segment, nothing decoded. ``upscale`` is dropped and
    # ``second_stage`` goes 'off': this phase must not read slots back (it is
    # what fills them) and must not sample a second pass.
    first = await _run_series(
        _BandContext(ctx, 0.0, 50.0, "一采"),
        {key: value for key, value in params.items() if key != "upscale"}
        | {"second_stage": "off"},
        pass1_only=True,
    )
    # Pass 2 is exactly 仅二采: every selected segment resamples from its
    # pass-1 slot, so the only DiT this phase builds is the pass-2 set.  The
    # encoded prompts carry over -- the text tower sees the same prompts.
    result = await _run_series(
        _BandContext(ctx, 50.0, 100.0, "二采"),
        {**params, "second_stage": "direct"},
        prepared_in=first.get("prepared"),
        second_stage="pair",
        prior_s=float((first.get("timings") or {}).get("total_s") or 0.0),
    )
    return result


async def _run_series(
    ctx: JobContext,
    params: dict[str, Any],
    *,
    pass1_only: bool = False,
    prepared_in: list[dict[str, Any] | None] | None = None,
    second_stage: str | None = None,
    prior_s: float = 0.0,
) -> dict[str, Any]:
    plan = build_plan(params)
    config = ctx.config
    disk_cache = config.cache_max_bytes > 0
    runtime = ctx.app_runtime
    manager = getattr(ctx, "manager", None)
    if manager is None:
        raise RuntimeError("the series pipeline must run through the job queue")
    home = int(getattr(ctx, "replica_index", 0))
    runtimes = list(getattr(manager, "runtimes", None) or [runtime])
    fps = plan["fps"]
    specs = plan["segments"]
    total = len(specs)
    # positions this request renders; the others only supply their cached
    # latents as the predecessor prefix of a checked segment
    needed = [pos for pos, spec in enumerate(specs) if spec["render"]]
    loop = asyncio.get_running_loop()

    all_cards = list(getattr(manager, "replica_cards", None) or [home])
    cards = resolve_pipeline_cards(plan["cards"], all_cards, home)
    token = ctx.job["id"]

    second = second_plan_key(plan)

    # 仅二采 skips pass 1 entirely, so the only DiT this job builds is the
    # pass-2 set: building the pass-1 bundle first would merge its LoRA, pin
    # its 18 GB host copy until the job ends and then switch -- two weight
    # sets touched in one job, which this service does not do.
    if plan["direct"]:
        build_model = plan["second_model"] or plan["model"]
        build_loras = (plan["loras"] if plan["second_loras"] is None
                       else plan["second_loras"])
    else:
        build_model, build_loras = plan["model"], plan["loras"]

    def pick_anchor() -> int | None:
        # ``home`` is this job's own card (the queue will not run another job
        # on it); any other card must be free and is then claimed for the job
        for card in cards:
            if card == home:
                return card
            if manager.replica_available(card, token) and manager.claim_replica(card, token):
                return card
        return None

    anchor = pick_anchor()
    while anchor is None:
        ctx.check_cancelled()
        await asyncio.sleep(0.2)
        anchor = pick_anchor()
    if plan["cards"] is not None:
        ctx.log_line(
            f"pipeline_cards: scheduling on replica(s) {cards} of {all_cards}")

    # Cache identity only: stat the checkpoints, do not read them. The prompt
    # phase below needs its own 22.7 GB pinned tower, and co-residing it with an
    # already-loaded 18 GB DiT is what produced ``pin_failures: 1`` and the
    # second run's CUDA OOM. Every card builds its DiT when it actually samples
    # (``render_clip`` -> ``runtime.get``), the director's phase order.
    identity = await manager.run_in_replica(
        anchor, lambda: runtimes[anchor].identity(plan["model"], plan["loras"]))
    ctx.check_cancelled()
    fingerprints = dict(identity.fingerprints)
    if second and (second["model"] != plan["model"]
                   or second["loras"] != _lora_pairs(plan["loras"])):
        # a different pass-2 DiT: its weights shape the deliverable too
        identity2 = await manager.run_in_replica(
            anchor,
            lambda: runtimes[anchor].identity(
                plan["second_model"],
                plan["second_loras"] if plan["second_loras"] is not None else plan["loras"]),
        )
        fingerprints["dit_second"] = identity2.fingerprints["dit"]
    if second:
        reload = (second["model"] != plan["model"]
                  or (second["loras"] is not None
                      and second["loras"] != _lora_pairs(plan["loras"])))
        ctx.log_line(
            "second pass model config: "
            f"{second['model']}"
            + (f" + {len(second['loras'] or [])} LoRA" if second["loras"] is not None else "")
            + (f" / {second['attention_backend']}" if second["attention_backend"] else "")
            + (" (仅二采: only this weight set is loaded; pass 1 comes from the slots)"
               if plan["direct"] else
               " (attention kernel only, same weights, no reload)"
               if not reload else
               " (pass-2 weights; only reachable outside 'pair')"))
    if plan["upscale"] is not None:
        fingerprints["latent_upscaler"] = runtime.upscaler_fingerprint()
    dtype = identity.dtype

    upstream: str | None = None
    segment_keys: list[str] = []
    for spec in specs:
        spec["key"] = _segment_key(config, plan, spec, fingerprints, dtype, upstream)
        segment_keys.append(spec["key"])
        upstream = spec["key"]

    series_key = _series_key(plan, segment_keys)
    # Positional pass-1 slots: a second-pass request that changed a prompt (so
    # every content key moved) can still start pass 2 from the previous render
    # of the same timeline position — the director's ``segment_slots`` + prev.
    # Pass-1 latents are pass-2-weight independent, so they live under the
    # pass-1 namespace; pass-2 slots (the only legal pins for a 仅二采 chain)
    # carry the pass-2 weight set and get their own.
    slot_scope = slots.scope_digest(plan, params.get("scope"))
    slot_scope2 = slots.scope_digest_pass2(plan, params.get("scope"))
    reuse_slots = plan["upscale"] is not None and disk_cache
    # A run always renders: the whole-series result cache is written below (so
    # 导出 can answer from it) but never probed here — clicking 运行 means
    # re-sampling, and 导出 is the path that is allowed to reuse.
    cache_dir = config.cache_dir / "results" / series_key

    scale = audio_scale(plan["shift_video"], plan["shift_audio"])
    # the continuation's x0 blends on the pass-1 schedule, explicit or the
    # sampler/scheduler pair's KSampler schedule (discard rule included)
    schedule = (tuple(plan["pass1"]["sigmas"])
                if plan["pass1"].get("sigmas") is not None
                else tuple(float(value) for value in build_sigmas(
                    plan["scheduler"], plan["steps"],
                    plan["shift_video"], plan["sampler"])))
    scale2 = audio_scale(plan["pass2"]["shift_video"], plan["pass2"]["shift_audio"])
    schedule2 = tuple(plan["pass2"]["sigmas"])
    started = monotonic()

    lag = int(plan["x0_lag"])
    if lag < 1:
        # 只保留逐步骤波前（并行）：不进入「等成品」单卡串行臂
        lag = DEFAULT_X0_LAG
    sched = ChainScheduler(
        manager,
        cards,
        home=anchor,
        token=token,
        # remaining-work estimate for LPT: a segment costs its sampled frames;
        # an unchecked one costs nothing (its task only reads the cache)
        weights=[float(spec["latents"]["frame_count"]) if spec["render"] else 0.0
                 for spec in specs],
        policy=POLICY_AUTO,
        # 段间引导只走逐步骤波前（并行），链上多段可同时在多张卡上采
        serial=False,
        should_cancel=ctx.check_cancelled,
        on_event=ctx.log_line,
    )
    sched.observe_all([spec["pinned"] for spec in specs])
    ctx.log_line(sched.describe())

    relays = [X0Relay(lag) for _ in range(total)]
    relays2 = [X0Relay(lag) for _ in range(total)] if plan["upscale"] is not None else None

    mode = plan["continuity_mode"]
    guide = bool(plan["enabled"]) and mode == CONTINUITY_MODE_GUIDE
    # Both modes are the director's wavefront, built from the same relay:
    # every sampler step waits for the upstream to have published
    # ``step + lag - 1`` x0s (``bus.wait`` + ``H3MG_X0_STEP_LAG``), then takes
    # the upstream's **newest** one (``x0_tap.take()``) -- for guide as
    # conditioning anchors (``apply_motion_context``), for continue as the
    # latent head + cone mask (``apply_latent_continue``).  ``x0_lag=成品``
    # waits for the finished latent instead (``x0_tap.wait_final``), which is
    # the bitwise-single-card arm; it serializes the chain by design.
    lag_label = ("成品（等上游跑完，串行；与单卡逐位一致）"
                 if lag == X0_LAG_FINAL else f"错开 {lag} 步")
    ctx.log_line(
        f"段间引导：guide（尾帧锚点，{lag_label} + 逐步波前）"
        if guide else
        f"段间引导：continue（锥形重绘，x0_lag={lag_label}, steps={int(plan['steps'])}，逐步波前）")

    progress_done = [0.0] * total
    last_pct = [BASE_PROGRESS]
    progress_lock = threading.Lock()
    # cards that rendered a segment: their upscalers are dropped when the job ends
    render_cards: set[int] = set()
    # segments that hold a card and have not finished yet.  Its size is the
    # job's real concurrency: three cards on one chain means three segments
    # sampling at once, and reporting a single "current segment" here is what
    # made a pipeline look serial on the 剧本台 cards.
    active_segments: set[int] = set()

    # sampling -> decode handoff, per segment: the sampler publishes its final
    # latents here; decode workers wait for the event and take them exactly once
    sampled: list[dict[str, Any] | None] = [None] * total
    sampled_evt = [asyncio.Event() for _ in range(total)]

    def report(pos: int, fraction: float, stage: str, message: str | None,
               **extra: Any) -> None:
        with progress_lock:
            progress_done[pos] = max(progress_done[pos], min(1.0, float(fraction)))
            done = sum(1 for value in progress_done if value >= 1.0)
            pct = BASE_PROGRESS + WORK_PROGRESS * (sum(progress_done) / total)
            # segments finish out of order; the job's percent must not walk back
            pct = max(last_pct[0], min(BASE_PROGRESS + WORK_PROGRESS, pct))
            last_pct[0] = pct
            # snapshot under the lock: ``active`` is only mutated by run_segment
            active = sorted(active_segments)
        ctx.progress(
            pct, f"seg {pos + 1}/{total} {stage}", message,
            segment=pos + 1, segment_total=total,
            segments_done=done, remaining_segments=total - done,
            # ``segment`` is *this* report's segment, not "the" current one:
            # several segments sample at once, so a reader that takes the max
            # of this field latches onto whichever encode happened to run last.
            active_segments=[p + 1 for p in active],
            phase=stage, stage_percent=round(100.0 * min(1.0, float(fraction)), 2),
            # 剧本台的运行卡按这个字段显示「N 帧」（此前只有段号与步数）
            frames_label=f"{int(specs[pos].get('export_frames') or 0)} 帧",
            **extra,
        )

    def close_relays(pos: int, error: BaseException | None) -> None:
        relays[pos].close(error)
        if relays2 is not None:
            relays2[pos].close(error)

    def _unselected_pair(pos: int, spec: dict[str, Any]) -> tuple[dict, dict, str]:
        """Latents for an unchecked segment: content key first, then its slot.

        The director's ``_prev_context_available`` reads the predecessor from
        disk with ``allow_stale=True``; the positional slot is h3svc's stale
        tier, so a checked segment still pins its predecessor after that
        predecessor's prompt moved.  A miss is an error, not a hard cut: the
        director degrades to no pin, but here that would render a *different*
        segment and cache it under the pinned key, which poisons later runs.
        """
        pair = _load_segment(config, spec["key"])
        if pair is not None:
            return pair[0], pair[1], "cache"
        base = slots.load(config, slot_scope, slots.STAGE_PASS1, pos)
        final = base
        if base is not None and plan["upscale"] is not None:
            final = slots.load(config, slot_scope2, slots.STAGE_PASS2, pos)
        if base is None or final is None:
            raise RuntimeError(
                f"seg {pos + 1}: not selected by 「选择运行」 and has no cached "
                f"latents ({spec['key'][:16]}). A selection run never re-renders "
                "an unchecked segment, and a checked downstream segment pins its "
                "predecessor's latent -- render the timeline once (or include "
                f"segment {pos + 1} in `indices`) before rerunning a subset"
            )
        return base, final, "slot"

    def _unselected_direct(pos: int, spec: dict[str, Any]) -> tuple[dict | None, str]:
        """Pass-2 latent of an unchecked segment in a 仅二采 run.

        Only the *second-pass* latent is a legal pin (the director never lets a
        second pass bind to a first-pass latent).  A miss is not raised here:
        the position may sit in front of no selected segment, so it becomes an
        error only if a downstream pin actually waits on it.
        """
        pair = _load_segment(config, spec["key"])
        if pair is not None:
            return pair[1], "cache"
        return slots.load(config, slot_scope2, slots.STAGE_PASS2, pos), "slot"

    async def reuse_unselected_direct(pos: int) -> dict[str, Any]:
        spec = specs[pos]
        label = f"seg {pos + 1}/{total}"
        final, source = await loop.run_in_executor(
            None, _unselected_direct, pos, spec)
        if final is not None:
            if relays2 is not None:
                relays2[pos].publish(final["video"], final["audio"])
            ctx.log_line(
                f"{label}: not selected; its pass-2 latent feeds the pin ({source})")
        elif relays2 is not None:
            relays2[pos].close(RuntimeError(
                f"seg {pos + 1}: 仅二采 (second_stage='direct') needs this "
                "segment's pass-2 latent to pin the next one, and none is cached; "
                "include it in `indices`, or render it with second_stage='pair' first"))
        if relays2 is not None:
            relays2[pos].close()
        progress_done[pos] = 1.0
        await sched.skip(pos)
        return {"index": pos, "skipped": True, "source": source if final else "missing"}

    async def reuse_unselected(pos: int) -> dict[str, Any]:
        """Fill an unchecked position from the cache; never touch a card."""
        if plan["direct"]:
            return await reuse_unselected_direct(pos)
        spec = specs[pos]
        label = f"seg {pos + 1}/{total}"
        base, final, source = await loop.run_in_executor(
            None, _unselected_pair, pos, spec)
        relays[pos].publish(base["video"], base["audio"])
        relays[pos].close()
        if relays2 is not None:
            relays2[pos].publish(final["video"], final["audio"])
            relays2[pos].close()
        progress_done[pos] = 1.0
        if disk_cache:
            # keep the positional slots warm: a later subset run must be able
            # to pin this position even after its content key moves
            await loop.run_in_executor(
                None, slots.store, config, slot_scope, slots.STAGE_PASS1, pos,
                base["video"], base["audio"], {"key": spec["key"], "reused": True})
            if plan["upscale"] is not None:
                await loop.run_in_executor(
                    None, slots.store, config, slot_scope2, slots.STAGE_PASS2, pos,
                    final["video"], final["audio"], {"key": spec["key"], "reused": True})
        await sched.skip(pos)
        ctx.log_line(f"{label}: not selected; filled from cached latents ({source})")
        return {"index": pos, "skipped": True, "source": source}

    async def run_segment(pos: int) -> dict[str, Any]:
        spec = specs[pos]
        label = f"seg {pos + 1}/{total}"
        # task creation, i.e. before this segment has a card.  On a wavefront
        # chain a segment can sit here for minutes waiting on its predecessor,
        # so anything measured from this point is *not* how long the card
        # worked -- reporting it as "rendered in" made three cards running in
        # parallel read as a serial staircase.
        marker = monotonic()
        card_marker = 0.0
        card: int | None = None
        error: BaseException | None = None
        try:
            if not spec["render"]:
                return await reuse_unselected(pos)
            # A run always samples. The segment cache below is written, never
            # read here: 导出 is the path that answers from it.
            # ★ 位置回退：内容键（含 prompt / 上游键）变了，但同一个段位上一次
            #   跑过二采 ⇒ 直接拿它的一采 latent，只跑二采。只在本次请求真的
            #   要二采（upscale 非空）时读，普通重跑依旧完整采一采。
            slot_base = None
            if reuse_slots:
                slot_base = slots.load(config, slot_scope, slots.STAGE_PASS1, pos)
                if slot_base is not None:
                    ctx.log_line(
                        f"{label}: content key changed; reusing the pass-1 latent "
                        f"of slot {slot_scope[:12]}/{pos} for the second pass",
                        level="info")
                    # no pass-1 sampling this time, so the downstream segment's
                    # continuation would otherwise wait on an empty relay
                    relays[pos].publish(slot_base["video"], slot_base["audio"])
                    relays[pos].close()
            if plan["direct"]:
                if slot_base is None:
                    raise RuntimeError(
                        f"{label}: second_stage='direct' (仅二采) resamples from this "
                        "segment's pass-1 latent, but none is cached for its timeline "
                        "position; render it with second_stage='pair' first")
                want = tuple(spec["latents"]["video"].shape)
                if tuple(slot_base["video"].shape) != want:
                    raise RuntimeError(
                        f"{label}: cached pass-1 latent {tuple(slot_base['video'].shape)} "
                        f"does not fit this segment's {want}; its frame budget changed "
                        "-- render it with second_stage='pair' first")
            # ★ Cold start — the snapshot is *taken* the moment the upstream
            #   publishes its first x0, exactly like the director's
            #   ``runner.replicate`` ("it holds no card while waiting"), so the
            #   take runs on its own thread from segment start.  The card and
            #   the DiT are then built while this segment waits, and the
            #   factories below only join the already-taken snapshot.  Taking it
            #   later (inside ``render_clip``, after this segment waited for a
            #   card) let a card-starved segment arrive when the upstream had
            #   already published step 2; the join would then pin a fresher x0
            #   than the director's and the segment could never be bit-equal
            #   (measured: seg4->seg5).
            join_fut = None
            if spec["pinned"] and pos > 0 and slot_base is None:
                def _take_join() -> tuple[Any, int]:
                    # the relay's wait is a blocking Condition wait -- it must
                    # not run on the event loop (it would starve the HTTP
                    # server while the upstream is still on its first step)
                    snap, step = relays[pos - 1].wait_step(
                        1, should_cancel=ctx.check_cancelled)
                    if snap is None:
                        raise RuntimeError(
                            f"{label}: upstream published no x0 for the join")
                    ctx.log_line(
                        f"{label}: cold-start x0 pinned at segment start "
                        f"(barrier=1, upstream publishes={step})")
                    return snap, step
                join_fut = _COLD_START_POOL.submit(_take_join)

            def join_x0() -> torch.Tensor:
                if join_fut is None:
                    raise RuntimeError(f"{label}: this segment has no upstream x0")
                return join_fut.result()[0]

            card = await sched.acquire(pos)
            render_cards.add(card)
            card_marker = monotonic()
            with progress_lock:
                active_segments.add(pos)

            def make_continuation(latents, noise_video):
                # continue only: the latent head + cone mask from the upstream's
                # live x0.  Guide is anchors-only -- the director never runs the
                # keyframe channel and the latent-head redraw together (r306:
                # two writers over one token range = ghosting / softness).
                if not spec["pinned"] or pos == 0 or guide:
                    return None
                upstream_relay = relays[pos - 1]
                # the cold start took it at segment start (see ``run_segment``);
                # blocking for it here would let the card wait move the take
                # onto a later upstream step than the director's
                snap = join_x0()
                # The director's wavefront bus carries the sampler-side x0, whose
                # audio stream is ``audio_scale`` times the saved latent; it writes
                # that straight into ``latent["samples"]`` and ComfyUI's
                # ``process_latent_in`` scales it once more.  Our relay publishes
                # the saved-latent value, so apply the one scale here: the head then
                # injects and pins exactly like the director's (verified to the last
                # bit on the seg1/seg2 pair).
                fingerprint.mark(
                    ctx.log_line, "continuation.prefix", f"seg{pos + 1}",
                    prev_video=snap[0], prev_audio=snap[1] * scale)
                continuation = build_continuation(
                    target_video=latents["video"],
                    target_audio=latents["audio"],
                    prev_video=snap[0],
                    prev_audio=snap[1] * scale,
                    noise_video=noise_video,
                    prefix_frames=spec["context_frames"],
                    audio_prefix_frames=plan["audio_context_frames"],
                    seam_min=plan["seam_min"],
                    schedule=schedule,
                    audio_scale=scale,
                    write_head=plan["write_head"],
                    relay=upstream_relay,
                )
                raw_audio, _ = continuation.audio_masks()
                fingerprint.mark(
                    ctx.log_line, "continuation.head", f"seg{pos + 1}",
                    head=continuation.video_prefix(),
                    audio_head=continuation.latent_audio[:, :, :, : continuation.audio_ticks],
                    audio_mask=raw_audio)
                return continuation

            def make_context(latents):
                # 尾帧引导 (director ``apply_motion_context``): the upstream's
                # step-``lag`` x0 supplies the conditioning anchors; the relay is
                # handed back so every forward also waits for the upstream's
                # same step (``bus.wait``) instead of running ahead serially.
                if not guide or not spec["pinned"] or pos == 0:
                    return None
                upstream_relay = relays[pos - 1]
                # same cold-start snapshot the latent-head channel would use
                snap = join_x0()
                anchors, audio_ref = build_context_anchors(
                    prev_video=snap[0],
                    prev_audio=snap[1],
                    prefix_frames=spec["context_frames"],
                    audio_prefix_frames=plan["audio_context_frames"],
                    audio_scale_value=scale,
                )
                return anchors, audio_ref, upstream_relay

            def publish_step(step, video_x0, audio_x0):
                relays[pos].publish(video_x0, audio_x0)

            def publish_step2(step, video_x0, audio_x0):
                relays2[pos].publish(video_x0, audio_x0)

            def make_second():
                if relays2 is None:
                    return None
                if guide:
                    if not spec["pinned"] or pos == 0:
                        def plain_guide(video_up, audio_in, noise_v, noise_a):
                            return None, publish_step2, None

                        return plain_guide

                    def guide_factory(video_up, audio_in, noise_v, noise_a):
                        upstream_relay = relays2[pos - 1]
                        snap = upstream_relay.wait(1, should_cancel=ctx.check_cancelled)
                        if snap is None:
                            raise RuntimeError(
                                f"{label}: upstream published no pass-2 x0")
                        anchors, audio_ref = build_context_anchors(
                            prev_video=snap[0],
                            prev_audio=snap[1],
                            prefix_frames=spec["context_frames"],
                            audio_prefix_frames=plan["audio_context_frames"],
                            audio_scale_value=scale2,
                        )
                        return None, publish_step2, (anchors, audio_ref, upstream_relay)

                    return guide_factory
                if not spec["pinned"] or pos == 0:
                    # no upstream prefix, but the next segment's pass 2 still
                    # needs this one's pass-2 x0, so keep publishing
                    def plain(video_up, audio_in, noise_v, noise_a):
                        return None, publish_step2, None

                    return plain
                upstream_relay = relays2[pos - 1]

                def factory(video_up, audio_in, noise_v, noise_a):
                    snap = upstream_relay.wait(1, should_cancel=ctx.check_cancelled)
                    if snap is None:
                        raise RuntimeError(f"{label}: upstream published no pass-2 x0")
                    cont = build_continuation(
                        target_video=video_up,
                        target_audio=audio_in,
                        prev_video=snap[0],
                        # same bus-unit convention as the pass-1 join (see above)
                        prev_audio=snap[1] * scale2,
                        noise_video=noise_v,
                        prefix_frames=spec["context_frames"],
                        audio_prefix_frames=plan["audio_context_frames"],
                        seam_min=plan["seam_min"],
                        schedule=schedule2,
                        audio_scale=scale2,
                        write_head=plan["write_head"],
                        relay=upstream_relay,
                    )
                    return cont, publish_step2, None

                return factory

            # ★ 导演台 wait_final 的时机：一采一收工就放成品快照，而不是等
            #   二采也跑完。``make_second`` 返回的工厂只在一采结束、二采开始
            #   前被调用（generate.py），二采的 x0 只写 ``relays2``，所以快照
            #   内容仍是一采成品，逐位不变；下游一采因此能与本段二采并行
            #   （导演台正是这样重叠的）。
            made_second = make_second()
            if made_second is None:
                second_pass_call = None
            else:
                def second_pass_call(video_up, audio_in, noise_v, noise_a):
                    relays[pos].close()
                    return made_second(video_up, audio_in, noise_v, noise_a)

            rendered = await manager.run_in_replica(
                card, render_clip, ctx, runtimes[card],
                prompt=spec["prompt"],
                latents=spec["latents"],
                model=plan["model"],
                steps=plan["steps"],
                sigmas=plan["pass1"].get("sigmas"),
                seed=spec["seed"],
                shift_video=plan["shift_video"],
                shift_audio=plan["shift_audio"],
                sampler=plan["sampler"],
                scheduler=plan["scheduler"],
                guidance=plan["guidance"],
                loras=plan["loras"],
                attention_backend=plan["attention_backend"],
                second_model=plan["second_model"],
                second_loras=plan["second_loras"],
                second_attention_backend=plan["second_attention_backend"],
                upscale=plan["upscale"],
                base_latents=slot_base,
                keyframes=spec["keyframes"],
                references=spec["references"],
                videos=spec["videos"],
                audios=spec["audios"],
                ref_image_size=plan["ref_image_size"],
                pass2=plan["pass2"],
                # frame_index counts export frames; the pinned head re-drawn at
                # sample frame 0 is the offset every positive anchor needs
                keyframe_offset=spec["trim_frames"],
                fps=plan["fps"],
                material_cache=runtimes[card].material_cache,
                prepared_text=prepared[pos],
                continuation_factory=make_continuation,
                context_factory=make_context,
                publish=publish_step,
                second_pass=second_pass_call,
                progress=lambda fraction, stage, message, **extra: report(
                    pos, fraction, stage, message, **extra),
                cancel=ctx.check_cancelled,
                need_frames=False,
                tag=f"seg{pos + 1}",
            )
            # one snapshot per segment, like director `x0_tap.publish`. With a
            # second pass the snapshot was already released when that pass
            # began (director wait_final); close() is idempotent, so this still
            # covers the no-upscale path and wakes a consumer still blocked on
            # the barrier -- a late `wait` takes the newest snapshot, no polling
            relays[pos].close()
            if relays2 is not None:
                relays2[pos].close()

            device = getattr(runtimes[card], "device", None)
            if device is not None and torch.cuda.is_available():
                peak = torch.cuda.max_memory_allocated(device) / (1 << 30)
                free, _total = torch.cuda.mem_get_info(device)
                ctx.log_line(
                    f"{label}: peak VRAM {peak:.2f}GB on card {card}, "
                    f"{free / (1 << 30):.2f}GB free now")
                torch.cuda.reset_peak_memory_stats(device)

            base = _latent_pair(rendered["base_video"], rendered["base_audio"])
            final = _latent_pair(rendered["video"], rendered["audio"])
            timings = dict(rendered["timings"])
            timings["total_s"] = round(monotonic() - marker, 3)
            # how long this segment actually held a card; the difference to
            # total_s is wavefront queue time, reported instead of hidden
            timings["card_s"] = round(monotonic() - card_marker, 3)
            timings["queue_s"] = round(card_marker - marker, 3)
            await loop.run_in_executor(
                None, slots.store, config, slot_scope, slots.STAGE_PASS1, pos,
                base["video"], base["audio"],
                {"key": spec["key"], "hit": False, "slot": slot_base is not None})
            if plan["upscale"] is not None:
                # a pass-2 slot is a pass-2 latent. A request that only runs
                # pass 1 (no upscale) has none to store -- writing its pass-1
                # latent here would let a later 仅二采 pin from a first pass.
                await loop.run_in_executor(
                    None, slots.store, config, slot_scope2, slots.STAGE_PASS2, pos,
                    final["video"], final["audio"],
                    {"key": spec["key"], "hit": False, "slot": slot_base is not None})
            if not pass1_only:
                # the pass-1 phase of a two-weight-set pair exists to fill the
                # pass-1 slots and writes no pair-shaped content entry
                await loop.run_in_executor(None, _save_segment, config, spec["key"], base, final, {
                    "index": spec["index"],
                    "vae": plan["vae"],
                    "prompt_chars": len(spec["prompt"]),
                    "seed": spec["seed"],
                    "pinned": spec["pinned"],
                    "trim_frames": spec["trim_frames"],
                    "sample_frames": spec["latents"]["frame_count"],
                    "export_frames": spec["export_frames"],
                    "keyframes": len(spec["keyframes"]),
                    "references": len(spec["references"]),
                    "videos": len(spec["videos"]),
                    "audios": len(spec["audios"]),
                    "reference_drops": spec["reference_drops"],
                    "materials": rendered.get("materials") or {},
                    "upscale": rendered["upscale"],
                    "timings": timings,
                })
            progress_done[pos] = 1.0
            # card_s is the honest per-card number; total_s also contains the
            # wait for the upstream segment, which is why the six of them form
            # a staircase even when all three cards run at once
            ctx.log_line(
                f"{label}: rendered in {timings['card_s']:.1f}s on card {card} "
                f"(queued {timings['queue_s']:.1f}s for the card, "
                f"{timings['total_s']:.1f}s since the segment task was created)")
            sampled[pos] = {"final": final, "card": card,
                            "slot": slot_base is not None, "timings": timings}
            sampled_evt[pos].set()
            return {"index": pos, "card": card}
        except BaseException as exc:  # relays must not strand downstream segments
            error = exc
            raise
        finally:
            # a downstream segment blocks on the relay, so closing it with the
            # failure is what wakes that waiter with the real cause
            close_relays(pos, error)
            if card is not None:
                with progress_lock:
                    active_segments.discard(pos)
                try:
                    await sched.release(pos)
                except asyncio.CancelledError:
                    pass

    # ---- prompt phase: ONE pinned text tower, one encode stream per card -----
    # Every rendered segment's prompt is encoded before any card starts
    # sampling. The 22.7 GB tower is read from disk exactly once: the anchor's
    # streamer pins the host copy, and the other pipeline cards build their own
    # tower shells that adopt those pinned pointers (no second disk read, no
    # second 25 GB host copy). The anchor reads the layers on a background
    # thread and every card starts encoding immediately, so the read overlaps
    # the encodes instead of being a 60 s prefix; a card that needs a layer the
    # reader has not reached yet claims that read itself and its peers adopt the
    # result, so all three cards work on the same picture of the tower. Per-
    # prompt numerics do not depend on the card -- the same checkpoint, the same
    # kernels.
    prepared: list[dict[str, Any] | None] = [None] * total
    #: background DiT preparation started once the tower is host-resident
    prewarm: asyncio.Future | None = None
    prewarm_started = 0.0
    #: cards this job claimed for its prompt encodes; they stay reserved for the
    #: job, so the DiT merge may use them as PCIe lanes
    prompt_cards: list[int] = []

    def _claim_prompt_cards() -> list[int]:
        claimed = [anchor]
        for card in cards:
            if card in claimed:
                continue
            if manager.replica_available(card, token) and manager.claim_replica(card, token):
                claimed.append(card)
        return claimed

    def _start_dit_preparations() -> None:
        """Start the background host read for the set this phase samples."""
        nonlocal prewarm, prewarm_started
        # the pass-2 phase reuses the pass-1 prompt encodes but still builds
        # its own DiT: same background prewarm, then the merge below overlaps
        # the materials phase
        prewarm_started = monotonic()
        prewarm = asyncio.ensure_future(loop.run_in_executor(
            None, manager.prewarm_dit, anchor, build_model, build_loras,
            ctx.check_cancelled))
        prewarm.add_done_callback(
            lambda f: None if f.cancelled() else f.exception())

    async def _encode_prompts() -> tuple[int, float]:
        # every checked position is re-sampled, so every one of them needs a
        # prompt: the segment cache is never consulted for a run
        pending = list(needed)
        if not pending:
            return 0, 0.0
        marker = monotonic()
        te_cards = _claim_prompt_cards()
        prompt_cards[:] = te_cards
        ctx.log_line(
            f"prompt phase: {len(pending)} segment(s) across {len(te_cards)} card(s) "
            f"{te_cards} from one pinned text-tower host copy")
        anchor_encoder: Any = None

        def _build_anchor() -> None:
            nonlocal anchor_encoder
            anchor_encoder = runtimes[anchor].build_text(
                on_stage=lambda message, fraction: ctx.progress(
                    1 + 4 * fraction, "encode_text", message,
                    segment_total=total, segments_done=0, remaining_segments=total,
                    phase="encode_text", stage_percent=round(100.0 * fraction, 2)),
                should_cancel=ctx.check_cancelled,
                backend=plan.get("te_backend") or None,
            )

        def _worker(card: int, positions: list[int]) -> Callable[[], None]:
            def run() -> None:
                runtime = runtimes[card]
                ctx.log_line(f"seg {','.join(str(pos + 1) for pos in positions)}: "
                             f"text encode starts on card {card}")
                if card == anchor:
                    encoder = anchor_encoder
                else:
                    # shell only: the pinned host layers come from the anchor
                    encoder = runtime.build_text(should_cancel=ctx.check_cancelled,
                                                 donor=anchor_encoder,
                                                 backend=plan.get("te_backend") or None)
                try:
                    tokenizer = PromptTokenizer(config.tokenizer_dir)
                    encoded_at = monotonic()
                    cores: list[tuple[int, dict[str, Any]]] = []
                    for pos in positions:
                        ctx.check_cancelled()
                        spec = specs[pos]
                        cores.append((pos, prepare_text_core(
                            ctx, runtime,
                            prompt=spec["prompt"],
                            latents=spec["latents"],
                            tokenizer=tokenizer,
                            references=spec["references"],
                            videos=spec["videos"],
                            audios=spec["audios"],
                            keyframes=spec["keyframes"],
                            ref_image_size=plan["ref_image_size"],
                            keyframe_offset=spec["trim_frames"],
                            fps=plan["fps"],
                            encoder=encoder,
                            progress=lambda fraction, stage, message, pos=pos: report(
                                pos, 0.02 + 0.20 * fraction, stage, message),
                            cancel=ctx.check_cancelled,
                        )))
                    # one pass over the text tower for every prompt on this card:
                    # the ~466 MB/layer stream is paid once, not once per prompt
                    contexts = encoder.encode_prompt_batch([
                        {"ids": core["ids"], "spans": core["spans"],
                         "features": core["features"]}
                        for _pos, core in cores])
                    for (pos, core), context in zip(cores, contexts):
                        prepared[pos] = finalize_text(ctx, core, context,
                                                      tag=f"seg{pos + 1}")
                        report(pos, 0.22, "encode_text", "prompt encoded")
                        ctx.log_line(
                            f"seg {pos + 1}/{total}: prompt encoded in "
                            f"{monotonic() - encoded_at:.1f}s (card {card})")
                finally:
                    # the anchor owns the one pinned host copy every other card
                    # adopts from as it reads ahead; dropping it here would
                    # strand a slower card mid-tower, so it goes at the join.
                    # The pool only detaches here; the pinned pages go back to
                    # the OS at sampling start (``flush_text_hosts``).
                    if card != anchor:
                        runtime.drop_text()
            return run

        # contiguous slices keep segments that share uploaded references on the
        # same card, so the process-wide vision cache answers the repeats
        per_card: list[list[int]] = [[] for _ in te_cards]
        for index, pos in enumerate(pending):
            per_card[index * len(te_cards) // len(pending)].append(pos)
        try:
            await manager.run_in_replica(anchor, _build_anchor)
            # the tower owns the host copy now, so the DiT shell + block read
            # (pageable, no card, no pin, no merge) can run on a background
            # thread instead of on the sampling build's critical path
            #
            # direct skips pass 1, so the first DiT every card loads is the
            # pass-2 set; prewarming the pass-1 one would read 18 GB for nothing
            _start_dit_preparations()
            results = await asyncio.gather(
                *(manager.run_in_replica(card, _worker(card, positions))
                  for card, positions in zip(te_cards, per_card) if positions),
                return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    raise result
        finally:
            # replica workers detach their own shells; the anchor's pinned copy
            # is the last one out, and this also catches the phase failing
            # before (or without) the anchor's worker ever running. The pool
            # only detaches; the host pages go back at sampling start.
            runtimes[anchor].drop_text()
        return len(pending), monotonic() - marker

    if prepared_in is not None:
        # 二采 phase of a two-weight-set pair: the prompts were encoded against
        # the same text tower in the pass-1 phase, and ``context`` is a CPU
        # tensor, so it carries over as-is.  Build this phase's DiT set in the
        # background while the materials phase runs, exactly like the encode
        # path does.
        prepared[:] = prepared_in
        prepared_count, prompt_s = len(needed), 0.0
        prompt_cards[:] = _claim_prompt_cards()
        ctx.log_line(
            f"prompt phase: reusing {prepared_count} prompt encode(s) from the "
            "first phase (same text tower, no re-encode)")
        _start_dit_preparations()
    else:
        prepared_count, prompt_s = await _encode_prompts()
    if prepared_count and prepared_in is None:
        ctx.log_line(
            f"prompt phase: {prepared_count} prompt(s) ready in {prompt_s:.1f}s "
            f"({prompt_s / prepared_count:.1f}s each)")
    if prewarm is not None:
        span = monotonic() - prewarm_started
        try:
            waited_at = monotonic()
            await prewarm
            waited = monotonic() - waited_at
            ctx.log_line(
                f"DiT prewarm: replica shell(s) + anchor host read ready in {span:.1f}s "
                f"({waited:.1f}s waited at the join; no card, no pin, no merge)")
        except BaseException as exc:
            manager.drop_prewarm()
            ctx.check_cancelled()
            ctx.log_line(
                f"DiT prewarm failed ({exc!r}); the DiT build will read blocks normally")
        prewarm = None

    # ---- DiT build overlapped with the VAE materials phase -------------------
    # The anchor's 18 GB LoRA merge is PCIe-bound (the block read itself was
    # prewarmed during the prompt encodes), while the materials phase is one
    # VAE residency on the anchor card. Starting the merge now keeps it off the
    # sampling critical path. Every block is merged on exactly one lane card
    # with the same elementwise math, so which card merges it does not change a
    # bit; the owners' `get` later returns this bundle without rebuilding.
    dit_build: asyncio.Future | None = None
    dit_build_started = monotonic()
    if prepared_count and prompt_cards:
        try:
            dit_build = asyncio.ensure_future(loop.run_in_executor(
                None, lambda: runtimes[anchor].get(
                    build_model,
                    should_cancel=ctx.check_cancelled,
                    loras=build_loras,
                    merge_devices=[runtimes[card].device for card in prompt_cards])))
            # the segment path retries the build and surfaces the real error
            dit_build.add_done_callback(
                lambda f: None if f.cancelled() else f.exception())
        except Exception:
            log.exception("could not start the DiT build off the critical path")
            dit_build = None

    # ---- materials phase: ONE VAE residency for every rendered segment ------
    # The director encodes a segment's uploads before its DiT forward; here that
    # used to happen per card, interleaved with sampling. Encode them all now
    # with only the VAE pair resident (the text tower is dropped, no DiT), and
    # ``render_clip``'s own calls hit the process-wide latent cache -- same
    # content hash, canvas and encoder tag -- so no card repeats the work.
    def _encode_materials() -> tuple[int, float]:
        todo = [pos for pos in needed
                if any(specs[pos][key]
                       for key in ("references", "videos", "audios", "keyframes"))]
        if not todo:
            return 0, 0.0
        marker = monotonic()
        anchor_runtime = runtimes[anchor]
        bundle = anchor_runtime.vaes()
        cache_tag = (bundle.fingerprints.get("video_vae", {}).get("mtime_ns"),
                     str(bundle.video_vae.dtype))
        cache = anchor_runtime.material_cache
        encoded_total = 0
        for pos in todo:
            ctx.check_cancelled()
            spec = specs[pos]
            latents = spec["latents"]
            width, height = int(latents["width"]), int(latents["height"])
            prep = _prepare_materials(
                config, prompt=spec["prompt"], references=spec["references"],
                videos=spec["videos"], audios=spec["audios"],
                keyframes=spec["keyframes"], width=width, height=height,
                frame_count=int(latents["frame_count"]),
                audio_t=int(latents["audio_t"]),
                ref_image_size=plan["ref_image_size"],
                keyframe_offset=spec["trim_frames"], fps=plan["fps"],
                progress=lambda fraction, stage, message, pos=pos: report(
                    pos, 0.18 + 0.04 * fraction, "encode_materials", message),
                cancel=ctx.check_cancelled,
            )
            if not prep["prepped"]:
                continue
            encoded = materials.encode_references(
                bundle.video_vae, prep["ref_blocks"],
                canvas_width=width, canvas_height=height,
                ref_image_size=plan["ref_image_size"],
                cache=cache, cache_tag=cache_tag,
                disk=prep["ref_store"], disk_tag=prep["disk_tag"],
            )
            encoded += materials.encode_reference_videos(
                bundle.video_vae, bundle.audio_vae, prep["video_blocks"],
                cache=cache, cache_tag=cache_tag,
            )
            encoded += materials.encode_reference_audios(
                bundle.audio_vae, prep["audio_blocks"], device=bundle.device,
                cache=cache, cache_tag=cache_tag,
            )
            encoded += materials.encode_keyframes(
                bundle.video_vae, bundle.audio_vae, prep["anchors"],
                canvas_width=width, canvas_height=height,
                cache=cache, cache_tag=cache_tag,
                disk=prep["ref_store"], disk_tag=prep["disk_tag"],
            )
            encoded_total += encoded
            report(pos, 0.22, "encode_materials",
                   f"materials encoded ({encoded} new latent(s))")
        return encoded_total, monotonic() - marker

    materials_count, materials_s = await manager.run_in_replica(
        anchor, _encode_materials)
    if materials_count:
        ctx.log_line(
            f"materials phase: {materials_count} latent(s) encoded in one VAE "
            f"residency in {materials_s:.1f}s (no text tower, no DiT)")
    if dit_build is not None:
        try:
            await dit_build
        finally:
            dit_build = None
        ctx.log_line(
            f"DiT build: anchor LoRA merge done in "
            f"{monotonic() - dit_build_started:.1f}s, overlapped with the "
            f"materials phase (lanes {prompt_cards}); sampling starts")

    # ---- the sampling window is where the idle disk and CPU go --------------
    # Nothing on the sampling critical path reads the disk: the DiT streams from
    # host, the tower is already detached. Two jobs that used to sit on the
    # tail move here, in this order (flush first so the Sol pins start from a
    # clean allocator):
    #   * the 22.7 GB ``cudaHostFree`` of the dropped text tower (~6 s), which
    #     otherwise lands in front of the LoRA merge;
    #   * the Sol decoder's 1.85 GB checkpoint read (~5 s cold), which otherwise
    #     lands on the decode queue's first pop -- the decode of an already
    #     sampled segment waits behind it.
    def _sampling_window_work() -> None:
        try:
            manager.flush_text_hosts()
        except Exception:
            log.exception("flushing the dropped text tower failed")
        if plan["vae"] != "sol":
            return
        started = monotonic()
        for rt in runtimes:
            try:
                sol_vae(rt.config)
            except Exception:
                log.exception("Sol VAE preload failed on %s", rt.config.device)
        ctx.log_line(
            f"Sol VAE host preload: {len(runtimes)} card(s) ready in "
            f"{monotonic() - started:.1f}s (sampling window, no card, no VRAM)")
    threading.Thread(target=_sampling_window_work, name="sampling-window",
                     daemon=True).start()

    seg_tasks = [asyncio.ensure_future(run_segment(pos)) for pos in range(total)]
    await sched.seal()

    out_dir = ctx.output_dir
    # decode state, one slot per segment.  The workers start as soon as the
    # scheduler is sealed; they only ever get a card the chain can no longer
    # dispatch to, and the coordinator writes the MP4 strictly in timeline
    # order, waiting for each position's frames exactly once.
    decoded: list[torch.Tensor | None] = [None] * total
    decoded_wave: list[torch.Tensor | None] = [None] * total
    decoded_timings: list[dict[str, Any] | None] = [None] * total
    decoded_info: list[dict[str, Any] | None] = [None] * total
    decode_fail: list[BaseException | None] = [None] * total
    ready = [asyncio.Event() for _ in range(total)]
    claimed: set[int] = set()
    claim_lock = asyncio.Lock()

    def _failure() -> BaseException | None:
        for task in seg_tasks:
            if task.done() and not task.cancelled() and task.exception() is not None:
                return task.exception()
        for exc in decode_fail:
            if exc is not None:
                return exc
        return None

    async def _claim_ready() -> int | None:
        async with claim_lock:
            for pos in range(total):
                if pos not in claimed and sampled_evt[pos].is_set():
                    claimed.add(pos)
                    return pos
            return None

    sampling_done = asyncio.Event()

    async def decode_worker(worker: int) -> None:
        """Decode sampled segments on cards the chain has handed off.

        Workers run during sampling too: a card is only offered once the chain
        can never dispatch another segment to it (成品 keeps all but its
        current card), so decoding there never competes with a forward.
        """
        while True:
            ctx.check_cancelled()
            pos = await _claim_ready()
            if pos is None:
                if all(task.done() for task in seg_tasks):
                    return
                await asyncio.sleep(0.05)
                continue
            result = sampled[pos]
            if result is None:          # sampling died; the coordinator raises
                return
            card = None
            try:
                while card is None:
                    ctx.check_cancelled()
                    failure = _failure()
                    if failure is not None:
                        # the finally below sets ready[pos]; leaving neither
                        # decoded nor decode_fail would make the coordinator
                        # report "decode produced no frames" and hide this
                        decode_fail[pos] = failure
                        return
                    card = await sched.pop_idle_card(
                        timeout=0.5, final_only=not sampling_done.is_set())
                frames, waveform, timing = await manager.run_in_replica(
                    card, _decode_segment, ctx, runtimes[card],
                    result["final"], int(specs[pos]["latents"]["frame_count"]),
                    lambda fraction, stage, message: report(pos, fraction, stage, message),
                    ctx.check_cancelled,
                    f"seg{pos + 1}",
                    plan["vae"],
                    release_resident=True,
                    park=False,
                )
                decoded[pos] = frames
                decoded_wave[pos] = waveform
                decoded_timings[pos] = timing
                decoded_info[pos] = {"slot": bool(result.get("slot")),
                                     "card": result.get("card"),
                                     "timings": dict(result.get("timings") or {})}
                sampled[pos] = None     # latents decoded: let them go
                ctx.log_line(f"seg {pos + 1}/{total}: decoded on card {card}")
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                decode_fail[pos] = exc
            finally:
                if card is not None:
                    try:
                        await sched.give_back_card(card)
                    except asyncio.CancelledError:
                        pass
                ready[pos].set()

    seg_paths: list[Path] = []
    seg_wavs: list[Path] = []
    segments_meta: list[dict[str, Any]] = []
    frames_total = 0
    output_size = _final_size(plan)
    decode_tasks: list[asyncio.Task] = []

    def _encode_segment(mp4: Path, wav: Path, frames: torch.Tensor,
                        waveform: torch.Tensor) -> dict[str, Any]:
        """One 8-bit encode per segment; the canvas is already final size.

        Both files are published by rename, so an export or a cache probe that
        runs while later segments are still rendering can never open a
        half-written clip.
        """
        tmp_mp4 = mp4.with_name(f".{mp4.stem}.tmp.mp4")
        tmp_wav = wav.with_name(f".{wav.stem}.tmp.wav")
        info = media.encode_mp4(tmp_mp4, frames, waveform, fps=fps,
                                sample_rate=AUDIO_SAMPLE_RATE)
        media.write_wav(tmp_wav, waveform, AUDIO_SAMPLE_RATE)
        tmp_mp4.replace(mp4)
        tmp_wav.replace(wav)
        info["name"] = mp4.name
        return info

    # ---- join as the clips arrive -------------------------------------------
    # The joined film used to be encoded only after the last segment's VAE
    # decode; feeding each published clip into a FrameJoiner lets that encode
    # overlap the rest of the sampling phase.  Same clips, same writer, same
    # bytes — only the moment the encoder starts moves.
    runs = _selection_runs(specs, needed)
    run_joiners: dict[int, media.FrameJoiner] = {}
    joiners: list[media.FrameJoiner] = []
    # the pass-1 phase of a two-weight-set pair writes no clips, so it opens
    # no join writer either (an opened-but-unfed writer must be aborted)
    if plan["enabled"] and not pass1_only:
        for number, run in enumerate(runs, start=1):
            target = out_dir / (MP4_NAME if number == 1 else RUN_MP4 % number)
            joiner = media.FrameJoiner(target, fps=fps,
                                       sample_rate=AUDIO_SAMPLE_RATE, seam=True,
                                       defer=True)
            joiners.append(joiner)
            for index in run:
                run_joiners[index] = joiner

    encoded_count = 0
    encode_task: asyncio.Task | None = None

    async def _encode_in_order() -> None:
        """Publish clips in timeline order as their decodes land.

        Runs while sampling still does: a segment decoded on a handed-off card
        is encoded immediately instead of waiting for the last forward, which
        is what keeps the x264 pass off the tail's critical path.
        """
        nonlocal encoded_count, frames_total
        for pos in range(total):
            spec = specs[pos]
            if not spec["render"]:
                # unchecked: no card, no clip, no decode — only its latents fed
                # the downstream prefix above
                continue
            while not ready[pos].is_set():
                failure = _failure()
                if failure is not None:
                    raise failure
                ctx.check_cancelled()
                try:
                    await asyncio.wait_for(ready[pos].wait(), 0.1)
                except asyncio.TimeoutError:
                    pass
            if decode_fail[pos] is not None:
                raise decode_fail[pos]
            frames, waveform = decoded[pos], decoded_wave[pos]
            info = decoded_info[pos] or {}
            decode_timing = decoded_timings[pos] or {}
            decoded[pos] = decoded_wave[pos] = decoded_timings[pos] = None
            decoded_info[pos] = None
            timings = dict(info.get("timings") or {})
            timings.update(decode_timing)
            seg_card = info.get("card")
            mp4_name, wav_name = segment_clip_names(spec["index"])
            out_mp4, out_wav = out_dir / mp4_name, out_dir / wav_name

            if frames is None:
                raise RuntimeError(f"seg {pos + 1}: decode produced no frames")
            frames, waveform = _trim(frames, waveform, spec["trim_frames"], fps)
            # feed the *decoded* pixels straight into the joined film: the
            # per-segment mp4 is lossy H.264, and re-reading it would join a
            # double-compressed copy after a full decode. ``frames`` is the
            # uint8 [1,3,F,H,W] the encoder is about to see, so ``body`` is
            # the same pixels in the joiner's [F,3,H,W] layout.
            body = frames[0].permute(1, 0, 2, 3).contiguous()
            # the director mutes the discarded-window ring where the body is
            # born (audio_export.strip_head_leftover), so the per-segment
            # clip carries it as well as every later merge
            waveform = seam.strip_head_leftover(waveform, AUDIO_SAMPLE_RATE)
            encoded = await loop.run_in_executor(
                None, _encode_segment, out_mp4, out_wav, frames, waveform)
            if (int(encoded["width"]), int(encoded["height"])) != output_size:
                raise RuntimeError(
                    f"seg {pos + 1} encoded {encoded['width']}x{encoded['height']}, "
                    f"expected {output_size[0]}x{output_size[1]}")
            segment_frames = int(encoded["frames"])
            await loop.run_in_executor(None, _save_segment_clip, config, spec["key"],
                                       out_mp4, out_wav, {
                "index": spec["index"],
                "vae": plan["vae"],
                "pinned": spec["pinned"],
                "sample_frames": int(spec["latents"]["frame_count"]),
                "trim_frames": int(spec["trim_frames"]),
                "export_frames": segment_frames,
                "seed": spec["seed"],
                "keyframes": len(spec["keyframes"]),
                "references": len(spec["references"]),
                "videos": len(spec["videos"]),
                "audios": len(spec["audios"]),
                "reference_drops": spec["reference_drops"],
                "file": mp4_name,
                "wav": wav_name,
            })
            del frames, waveform

            joiner = run_joiners.get(spec["index"])
            if joiner is not None:
                # ``body`` skips the joiner's own mp4 decode
                await loop.run_in_executor(
                    None, functools.partial(joiner.add, out_mp4, body=body))
            body = None
            seg_paths.append(out_mp4)
            seg_wavs.append(out_wav)
            frames_total += segment_frames
            segments_meta.append({
                "index": spec["index"],
                "pinned": spec["pinned"],
                "cache": "slot" if info.get("slot") else "miss",
                "card": seg_card,
                "sample_frames": int(spec["latents"]["frame_count"]),
                "trim_frames": int(spec["trim_frames"]),
                "export_frames": segment_frames,
                "seed": spec["seed"],
                "keyframes": len(spec["keyframes"]),
                "references": len(spec["references"]),
                "videos": len(spec["videos"]),
                "audios": len(spec["audios"]),
                "reference_drops": spec["reference_drops"],
                "key": spec["key"],
                "file": mp4_name,
                "wav": wav_name,
                "timings": timings,
            })
            encoded_count += 1
            # while sampling still runs, its own reports own the progress bar;
            # the encode band below is only meaningful once sampling is over
            if all(task.done() for task in seg_tasks):
                with progress_lock:
                    # encode sits between the sampling band and the join; the
                    # job percent keeps its no-backwards rule here too
                    pct = max(last_pct[0], 90.0 + 3.0 * encoded_count / max(1, len(needed)))
                    pct = min(pct, 93.0)
                    last_pct[0] = pct
                ctx.progress(
                    pct, "encode",
                    f"encoded {encoded_count}/{len(needed)} segment clip(s)",
                    segment_total=total,
                    segments_done=total, remaining_segments=0,
                    # no segment holds a card any more: publishing an empty set
                    # is what tells the reader "don't show a current segment"
                    active_segments=[],
                    phase="encode",
                    stage_percent=round(100.0 * encoded_count / max(1, len(needed)), 2),
                )
            ctx.check_cancelled()

    try:
        if pass1_only:
            # 一采 phase of a two-weight-set pair: sample every segment, write
            # the pass-1 slots, and stop. Nothing is decoded (the deliverable
            # is the second pass), so there is no decode pool, no encode, no
            # join, and no series-cache entry.
            await asyncio.gather(*seg_tasks)
            ctx.log_line(
                "pass-1 phase complete: every segment's pass-1 latent is in its slot")
            for card in sorted(render_cards):
                try:
                    runtimes[card].release_dit_resident()
                except Exception:
                    log.exception(
                        "releasing the DiT resident window on card %d failed", card)
            job_devices = [runtimes[card].device for card in sorted(render_cards)]
            freed = await loop.run_in_executor(
                None, functools.partial(manager.release_dit_hosts, job_devices))
            ctx.log_line(
                f"pass-1 weights released on {len(job_devices)} card(s) "
                f"({freed} bundle(s)); the pass-2 phase loads the other set")
            return {"kind": "series-pass1", "segment_keys": segment_keys,
                    "prepared": prepared,
                    "timings": {"total_s": round(monotonic() - started, 3)}}
        # ---- unified tail: the pool attaches to a card the moment the chain
        # releases it, while the remaining cards still sample ----
        # Decoding one segment at a time mid-chain leaves a card idle the moment
        # segments outnumber cards, and pays a VAE residency per segment. A
        # single pool keeps each card's decoder resident across its share of the
        # segments; feeding each clip to the writer as it lands moves the x264
        # pass off the tail as well.
        decode_tasks = [asyncio.ensure_future(decode_worker(i))
                        for i in range(max(1, len(sched.cards)))]
        encode_task = asyncio.ensure_future(_encode_in_order())
        await asyncio.gather(*seg_tasks)
        sampling_done.set()
        ctx.log_line("sampling phase complete: every segment sampled")
        busy = set(sched.reserved_cards)
        for card in sorted(render_cards):
            if card in busy:  # already decoding: its worker dropped the window
                continue
            try:
                runtimes[card].release_dit_resident()
            except Exception:
                log.exception("releasing the DiT resident window on card %d failed", card)
        await encode_task
        await asyncio.gather(*decode_tasks)
        ctx.log_line("decode phase complete: every segment decoded")
        # the pool is over: swap each card's resident decoder back to host RAM
        for card in sorted(render_cards):
            try:
                runtimes[card].park_vaes(plan["vae"])
            except Exception:
                log.exception("parking the VAEs on card %d failed", card)
        # Nothing downstream of sampling reads the DiT: decode, encode and join
        # touch only the parked VAE pair. Hand this job's checkpoints back to
        # the OS now instead of at job end -- a pair run with two weight sets
        # would otherwise pin ~39 GB of host RAM through the whole tail. Only
        # the cards this series rendered on: the pool spans every replica and a
        # second job may hold a DiT on one we never claimed. Runs on its own
        # thread: the ``cudaHostFree`` storm is multi-second.
        job_devices = [runtimes[card].device for card in sorted(render_cards)]
        await loop.run_in_executor(
            None, functools.partial(manager.release_dit_hosts, job_devices))
        if not seg_paths:
            raise RuntimeError("series produced no segments")
        # With continuity on the clips were already streamed into the joined
        # film while the tail was sampling; closing the video and splicing the
        # per-segment audio is all that is left.  With continuity off no frame
        # needs grading, so the clips are spliced at packet level (video copied
        # verbatim) and only the track is rebuilt.
        # 「选择运行」 joins each run of checked segments on its own and never
        # across a gap; run 1 is the job's clip, later runs get ``run_NN``.
        ctx.progress(93, "encode",
                     f"joining {len(seg_paths)} segment clip(s) into {len(runs)} run(s)",
                     segment_total=total, segments_done=total, remaining_segments=0,
                     phase="encode", stage_percent=100.0)
        info: dict[str, Any] | None = None
        joined_frames = 0
        run_files: list[str] = []
        for number, run in enumerate(runs, start=1):
            # join is its own band (93-97): grading the seam re-encodes frames,
            # so without a tick here the bar sits still between 93% and 100%
            ctx.progress(
                93.0 + 4.0 * (number - 1) / max(1, len(runs)),
                "join",
                f"joining run {number}/{len(runs)}",
                segment_total=total, segments_done=total, remaining_segments=0,
                phase="join",
                stage_percent=round(100.0 * (number - 1) / max(1, len(runs)), 2),
            )
            paths = [out_dir / segment_clip_names(index)[0] for index in run]
            wavs = [out_dir / segment_clip_names(index)[1] for index in run]
            if number == 1:
                mp4, wav = out_dir / MP4_NAME, out_dir / WAV_NAME
            else:
                mp4 = out_dir / (RUN_MP4 % number)
                wav = out_dir / (RUN_WAV % number)
            if plan["enabled"]:
                part = await loop.run_in_executor(
                    None, functools.partial(run_joiners[run[0]].finish, wavs,
                                            wav_path=wav))
                if part.get("mode") == "splice":
                    # every join was a hard cut and rewrote nothing: mux the
                    # clips' packets verbatim instead of encoding the same
                    # pixels a second time (one less lossy generation)
                    splice = functools.partial(
                        media.concat_stream_copy, paths, mp4, wavs,
                        wav_path=wav, fps=fps, sample_rate=AUDIO_SAMPLE_RATE)
                    part = await loop.run_in_executor(None, splice)
            else:
                join = functools.partial(
                    media.concat_stream_copy, paths, mp4, wavs,
                    wav_path=wav, fps=fps, sample_rate=AUDIO_SAMPLE_RATE)
                part = await loop.run_in_executor(None, join)
            joined_frames += int(part["frames"])
            if number == 1:
                info = part
            else:
                run_files.extend([mp4.name, wav.name])
        if info is None:  # pragma: no cover - needed is never empty
            raise RuntimeError("series produced no runs to join")
        if joined_frames != frames_total:
            raise RuntimeError(
                f"joined {joined_frames} frames, expected {frames_total}"
            )
        audio_seconds = int(info["audio_samples"]) / AUDIO_SAMPLE_RATE
        ctx.check_cancelled()
        ctx.progress(97, "export", "writing outputs",
                     segment_total=total, segments_done=total, remaining_segments=0,
                     phase="export", stage_percent=0.0)

        own_s = monotonic() - started
        timings = {"total_s": round(own_s + prior_s, 3)}
        if prior_s:
            # the two-phase pair: this call is the pass-2 phase, and the job's
            # wall clock is both phases together
            timings["pass1_s"] = round(prior_s, 3)
            timings["pass2_s"] = round(own_s, 3)
        result = _series_result(ctx, plan, segment_keys, series_key,
                                frames_total=frames_total, audio_seconds=audio_seconds,
                                output_size=(int(info["width"]), int(info["height"])),
                                segments_meta=segments_meta, timings=timings,
                                chains=sched.chains, slot_scope=slot_scope,
                                merge_mode=info.get("mode"),
                                runs=runs, run_files=run_files,
                                second_stage=second_stage)
        if disk_cache:
            try:
                with diskcache.lease(cache_dir):
                    _publish(cache_dir,
                             [out_dir / MP4_NAME, out_dir / WAV_NAME]
                             + [out_dir / name for name in run_files], {
                        "series_key": series_key,
                        "segments": segment_keys,
                        "indices": plan["indices"],
                        "runs": runs,
                        "params": {
                            "model": plan["model"],
                            "width": plan["width"],
                            "height": plan["height"],
                            "fps": plan["fps"],
                            "steps": plan["steps"],
                            "loras": [[Path(path).name, strength]
                                      for path, strength in (plan["loras"] or [])],
                            "attention_backend": plan["attention_backend"],
                            "second": second_plan_key(plan) or None,
                            "upscale": plan["upscale"],
                            "continuity": plan["continuity"],
                        },
                        "frames": frames_total,
                        "timings": timings,
                    })
            except Exception as exc:  # a read-only cache must not fail the job
                log.warning("series cache publish failed for %s: %s", series_key[:16], exc)
                ctx.log_line(f"series cache publish failed: {exc}", level="warning")
            else:
                diskcache.sweep(config.cache_dir, config.cache_max_bytes, keep=(cache_dir,))
        ctx.progress(100, "done", None, segment_total=total,
                     segments_done=total, remaining_segments=0,
                     phase="done", stage_percent=100.0)
        return result
    finally:
        for joiner in joiners:
            try:
                joiner.abort()   # discards a half-written join on failure
            except Exception:
                log.exception("aborting the join writer failed")
        pending = [task for task in list(seg_tasks) + list(decode_tasks)
                   + [encode_task] if task is not None]
        for task in pending:
            if not task.done():
                task.cancel()
        try:
            await asyncio.gather(*pending, return_exceptions=True)
        except asyncio.CancelledError:
            pass
        if plan["upscale"] is not None:
            for card in sorted(render_cards):
                try:
                    runtimes[card].release_upscaler()
                except Exception:
                    log.exception("releasing the upscaler on card %d failed", card)


def _final_size(plan: dict[str, Any]) -> tuple[int, int]:
    spec = plan["upscale"]
    if spec is None:
        return plan["width"], plan["height"]
    w_px, h_px, _ = target_final_pixels(
        plan["width"] // 16, plan["height"] // 16, spec["mode"],
        scale=spec["scale"], target_w=spec["width"], target_h=spec["height"],
        megapixels=spec["megapixels"], p=spec["p"], align=spec["align"])
    return w_px, h_px


def _series_result(
    ctx: JobContext,
    plan: dict[str, Any],
    segment_keys: list[str],
    series_key: str,
    *,
    frames_total: int,
    audio_seconds: float,
    output_size: tuple[int, int],
    segments_meta: list[dict[str, Any]],
    timings: dict[str, float],
    chains: list[list[int]] | None = None,
    slot_scope: str | None = None,
    merge_mode: str | None = None,
    runs: list[list[int]] | None = None,
    run_files: list[str] | None = None,
    second_stage: str | None = None,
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
    # further runs of a 「选择运行」: one clip per gap-separated checked run
    for name in run_files or ():
        if not name.endswith(".mp4"):
            continue
        path = out_dir / name
        if not path.is_file():
            continue
        files.append({
            "name": name,
            "subfolder": ctx.job["id"],
            "bytes": path.stat().st_size,
            "content_type": "video/mp4",
        })
    # every segment stays a first-class file: the merged clip is a derived
    # artifact, and a rerolled segment has to be swappable and re-joinable
    for row in segments_meta:
        path = out_dir / row["file"]
        if not path.is_file():
            continue
        files.append({
            "name": row["file"],
            "subfolder": ctx.job["id"],
            "bytes": path.stat().st_size,
            "content_type": "video/mp4",
            "segments": [int(row["index"])],
        })
    fps = plan["fps"]
    return {
        "kind": "series",
        "files": files,
        "segments": segments_meta,
        "meta": {
            "model": plan["model"],
            "segment_count": len(plan["segments"]),
            # 「选择运行」: the timeline keeps every position; only these ran
            "selection": {
                "indices": plan["indices"],
                "rendered": [int(row["index"]) for row in segments_meta],
                "runs": runs or [],
            },
            "width": output_size[0],
            "height": output_size[1],
            "base_width": plan["width"],
            "base_height": plan["height"],
            "upscale": plan["upscale"],
            "upscale_megapixels": plan["upscale_megapixels"],
            "second_stage": (second_stage
                             or ("direct" if plan["direct"]
                                 else ("pair" if plan["upscale"] is not None else "off"))),
            # the run was split into pass-1 and pass-2 phases because the two
            # passes use different weights; one submission, one weight set at a time
            "two_phase": bool(second_stage),
            "frames": frames_total,
            "fps": fps,
            "duration_s": round(frames_total / float(fps), 3),
            "audio_s": round(audio_seconds, 3),
            "audio_sample_rate": AUDIO_SAMPLE_RATE,
            "steps": plan["steps"],
            "loras": [[Path(path).name, strength]
                      for path, strength in (plan["loras"] or [])],
            "attention_backend": plan["attention_backend"],
            "second": second_plan_key(plan) or None,
            "continuity": {
                "enabled": plan["enabled"],
                "mode": plan["continuity_mode"],
                "seam_min": plan["seam_min"],
                "write_head": plan["write_head"],
                "audio_context_frames": plan["audio_context_frames"],
                "x0_lag": plan["x0_lag"],
            },
            "scheduling": {
                "cards": sorted({row["card"] for row in segments_meta if row.get("card") is not None}),
                "chains": chains or [],
            },
            "cache": {"key": series_key, "segments": segment_keys},
            "slots": {"scope": slot_scope, "reuse_on_second_pass": True},
            "merge": merge_mode,
            "timings": timings,
        },
    }
