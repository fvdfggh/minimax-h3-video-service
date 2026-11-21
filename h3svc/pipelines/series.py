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
:class:`h3svc.chain.ChainScheduler` for a card.  A card is a replica, so this
is the director's data-parallel wavefront: chain-internal segments start one
``H3MG_X0_STEP_LAG`` step apart on two cards, and the downstream prefix is fed
by :class:`h3svc.continuity.X0Relay` from the upstream's live x0.

Decode follows the director's split, too: the sampler decides when a card can
never be dispatched again and hands it over; ``decode_worker`` coroutines pop
those cards and decode finished segments while the remaining chains keep
sampling.  The coordinator consumes the decoded segments in timeline order and
writes the MP4, so a slow early segment never stalls a fast later one from
being decoded.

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
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import logging
import shutil
import threading
import wave as wave_mod
from pathlib import Path
from typing import Any

import torch

from .. import diskcache, media
from ..chain import POLICY_AUTO, ChainScheduler
from ..continuity import (
    CONTINUITY_MODE_GUIDE,
    DEFAULT_X0_LAG,
    X0Relay,
    build_context_anchors,
    build_continuation,
    resolve_continuity_mode,
    snap_context_frames,
)
from ..models.latent import align_frame_count, empty_latents
from ..models.upscaler import MODE_MEGAPIXELS, target_final_pixels
from ..sampling import audio_scale, build_sigmas
from ..util import atomic_write_json, monotonic
from .. import slots
from .base import JobContext
from .generate import (
    AUDIO_SAMPLE_RATE,
    MP4_NAME,
    WAV_NAME,
    _cache_files,
    _link_or_copy,
    _publish,
    decode_latents,
    effective_pass1,
    effective_pass2,
    material_signature,
    render_clip,
)

log = logging.getLogger(__name__)

#: 6: 「选择运行」 — a subset run's timeline identity carries ``indices``; its
#: clip covers only the checked segments, so it must not alias a full run.
#: 5: per-request LoRA set — merged into the DiT host tensors, so cached
#: segments are only interchangeable within one set.
SERIES_CACHE_VERSION = 6
MAX_SEGMENTS = 64
BASE_PROGRESS = 8.0
WORK_PROGRESS = 82.0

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
            "seed": int(row["seed"]) if row.get("seed") is not None else base_seed + index,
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


def _run_names(cache_dir: Path) -> list[str]:
    """Extra run deliverables cached beside the job's clip (``run_02.*`` …)."""
    names: list[str] = []
    for path in sorted(cache_dir.glob("run_*.mp4")):
        names.append(path.name)
        wav = path.with_suffix(".wav")
        if wav.is_file():
            names.append(wav.name)
    return names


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


def _segment_clip(config, key: str) -> tuple[Path, Path] | None:
    """The cached finished segment (mp4 + wav), or ``None`` when absent.

    A segment cached by an older build has the latents but no clip; callers then
    decode from ``final.pt`` and fill the clip afterwards, so the cache is
    self-healing rather than invalidated.
    """
    if config.cache_max_bytes <= 0:
        return None
    root = _segment_dir(config, key)
    clip, audio = root / SEGMENT_CLIP, root / SEGMENT_AUDIO
    try:
        if clip.stat().st_size > 0 and audio.stat().st_size > 0:
            return clip, audio
    except OSError:
        pass
    return None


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
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Decode on the replica that was handed to the decode worker.

    Runs inside ``run_in_replica`` so the VAEs belong to that card.  A card
    that only decodes loads the VAEs alone (``runtime.vaes``), never the DiT.
    Pixels leave the card as 8-bit RGB: the writer needs uint8 anyway,
    and holding every segment's float frames would cost 4x the RAM while the
    ordered write waits for the prefix.
    """
    bundle = runtime.vaes()
    # the cached latents live on CPU; the audio VAE does not move its input
    device = bundle.device
    frames, waveform, timings = decode_latents(
        ctx, bundle, latents["video"].to(device), latents["audio"].to(device),
        frame_count=frame_count, progress=progress, cancel=cancel,
    )
    with torch.inference_mode():
        # decode_latents made these inside inference_mode: no in-place updates
        # (outside the mode they raise), and out-of-place copies are free here
        pixels = frames.mul(255.0).clamp(0.0, 255.0).to(torch.uint8).cpu()
    return pixels, waveform, timings


async def run_series(ctx: JobContext, params: dict[str, Any]) -> dict[str, Any]:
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

    def load():
        return runtimes[anchor].get(
            plan["model"],
            on_stage=lambda message, fraction: ctx.progress(
                1 + 6 * fraction, "load", message,
                segment_total=total, segments_done=0, remaining_segments=total,
                phase="load", stage_percent=round(100.0 * fraction, 2)),
            should_cancel=ctx.check_cancelled,
            loras=plan["loras"],
        )

    bundle = await manager.run_in_replica(anchor, load)
    ctx.check_cancelled()
    fingerprints = dict(bundle.fingerprints)
    if plan["upscale"] is not None:
        fingerprints["latent_upscaler"] = runtime.upscaler_fingerprint()
    dtype = str(bundle.dit.dtype)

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
    slot_scope = slots.scope_digest(plan, params.get("scope"))
    reuse_slots = plan["upscale"] is not None and disk_cache
    cache_dir = config.cache_dir / "results" / series_key
    if disk_cache:
        # hold the lease across the probe and the copy: a sweep in another
        # worker must not drop the entry between the two
        with diskcache.lease(cache_dir):
            cached = _cache_files(cache_dir)
            # a hit must be able to answer segment exports too; without the
            # per-segment clips, rebuild them from the cached latents below.
            # Only the checked segments need one: an unchecked position never
            # produces a clip in a 「选择运行」.
            clips = {pos: _segment_clip(config, segment_keys[pos])
                     for pos in needed}
            missing = [pos for pos in needed if clips[pos] is None]
            if cached is not None and missing:
                ctx.log_line(
                    f"series cache hit {series_key[:16]} lacks {len(missing)}/"
                    f"{len(needed)} segment clip(s); rebuilding them for export",
                    level="info")
            if cached is not None and not missing:
                ctx.log_line(f"series cache hit {series_key[:16]}", level="info")
                out_dir = ctx.output_dir
                _link_or_copy(cache_dir / MP4_NAME, out_dir / MP4_NAME)
                _link_or_copy(cache_dir / WAV_NAME, out_dir / WAV_NAME)
                # extra contiguous runs (a sparse selection); the first run is
                # the job's clip and is already linked above
                for name in _run_names(cache_dir):
                    _link_or_copy(cache_dir / name, out_dir / name)
                for pos in needed:
                    spec, clip = specs[pos], clips[pos]
                    mp4_name, wav_name = segment_clip_names(spec["index"])
                    _link_or_copy(clip[0], out_dir / mp4_name)
                    _link_or_copy(clip[1], out_dir / wav_name)
                diskcache.touch(cache_dir)
                frames_total = sum(spec["export_frames"] for spec in specs
                                   if spec["render"])
                with wave_mod.open(str(out_dir / WAV_NAME), "rb") as fh:
                    audio_seconds = fh.getnframes() / fh.getframerate()
                ctx.progress(100, "done", None, segment_total=total,
                             segments_done=total, remaining_segments=0,
                             phase="done", stage_percent=100.0)
                return _series_result(ctx, plan, segment_keys, series_key, hit=True,
                                      frames_total=frames_total, audio_seconds=audio_seconds,
                                      output_size=_final_size(plan),
                                      segments_meta=_cached_segments_meta(config, specs, segment_keys),
                                      timings={"total_s": 0.0}, slot_scope=slot_scope,
                                      runs=_selection_runs(specs, needed),
                                      run_files=_run_names(cache_dir))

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
        should_cancel=ctx.check_cancelled,
        on_event=ctx.log_line,
    )
    sched.observe_all([spec["pinned"] for spec in specs])
    ctx.log_line(sched.describe())

    lag = int(plan["x0_lag"])
    relays = [X0Relay(lag) for _ in range(total)]
    relays2 = [X0Relay(lag) for _ in range(total)] if plan["upscale"] is not None else None

    mode = plan["continuity_mode"]
    guide = bool(plan["enabled"]) and mode == CONTINUITY_MODE_GUIDE
    # Guide mode pins the previous segment's *finished* latent, exactly like the
    # director's ``prev_av``: pass 1 waits for the upstream's pass 1, pass 2 for
    # its pass 2.  The live x0 relay stays for continue mode (引导+重绘).
    pass1_ready = [threading.Event() for _ in range(total)]
    pass1_latents: list[dict[str, Any] | None] = [None] * total
    pass1_error: list[BaseException | None] = [None] * total
    pass2_ready = [threading.Event() for _ in range(total)]
    pass2_latents: list[dict[str, Any] | None] = [None] * total
    pass2_error: list[BaseException | None] = [None] * total

    def wait_latents(ready, latents, errors, index: int, label: str) -> dict[str, Any]:
        while not ready[index].wait(0.2):
            ctx.check_cancelled()
        exc = errors[index]
        if exc is not None:
            raise RuntimeError(
                f"{label}: upstream segment {index + 1} failed: {exc}") from exc
        src = latents[index]
        if src is None:
            raise RuntimeError(
                f"{label}: upstream segment {index + 1} produced no latents")
        return src

    def stamp_pass1(pos: int, video: torch.Tensor, audio: torch.Tensor) -> None:
        pass1_latents[pos] = {"video": video, "audio": audio}
        pass1_ready[pos].set()

    progress_done = [0.0] * total
    last_pct = [BASE_PROGRESS]
    progress_lock = threading.Lock()
    # cards that rendered a segment: their upscalers are dropped when the job ends
    render_cards: set[int] = set()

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
        ctx.progress(
            pct, f"seg {pos + 1}/{total} {stage}", message,
            segment=pos + 1, segment_total=total,
            segments_done=done, remaining_segments=total - done,
            phase=stage, stage_percent=round(100.0 * min(1.0, float(fraction)), 2),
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
            final = slots.load(config, slot_scope, slots.STAGE_PASS2, pos)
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
        return slots.load(config, slot_scope, slots.STAGE_PASS2, pos), "slot"

    async def reuse_unselected_direct(pos: int) -> dict[str, Any]:
        spec = specs[pos]
        label = f"seg {pos + 1}/{total}"
        final, source = await loop.run_in_executor(
            None, _unselected_direct, pos, spec)
        if final is not None:
            if relays2 is not None:
                relays2[pos].publish(final["video"], final["audio"])
            pass2_latents[pos] = final
            pass2_ready[pos].set()
            ctx.log_line(
                f"{label}: not selected; its pass-2 latent feeds the pin ({source})")
        else:
            pass2_error[pos] = RuntimeError(
                f"seg {pos + 1}: 仅二采 (second_stage='direct') needs this "
                "segment's pass-2 latent to pin the next one, and none is cached; "
                "include it in `indices`, or render it with second_stage='pair' first")
            pass2_ready[pos].set()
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
        stamp_pass1(pos, base["video"], base["audio"])
        pass2_latents[pos] = final
        pass2_ready[pos].set()
        progress_done[pos] = 1.0
        if disk_cache:
            # keep the positional slots warm: a later subset run must be able
            # to pin this position even after its content key moves
            await loop.run_in_executor(
                None, slots.store, config, slot_scope, slots.STAGE_PASS1, pos,
                base["video"], base["audio"], {"key": spec["key"], "reused": True})
            if plan["upscale"] is not None:
                await loop.run_in_executor(
                    None, slots.store, config, slot_scope, slots.STAGE_PASS2, pos,
                    final["video"], final["audio"], {"key": spec["key"], "reused": True})
        await sched.skip(pos)
        ctx.log_line(f"{label}: not selected; filled from cached latents ({source})")
        return {"index": pos, "skipped": True, "source": source}

    async def run_segment(pos: int) -> dict[str, Any]:
        spec = specs[pos]
        label = f"seg {pos + 1}/{total}"
        marker = monotonic()
        card: int | None = None
        error: BaseException | None = None
        try:
            if not spec["render"]:
                return await reuse_unselected(pos)
            hit = _load_segment(config, spec["key"])
            # ★ 位置回退：内容键（含 prompt / 上游键）变了，但同一个段位上一次
            #   跑过二采 ⇒ 直接拿它的一采 latent，只跑二采。只在本次请求真的
            #   要二采（upscale 非空）时读，普通重跑依旧完整采一采。
            slot_base = None
            if hit is None and reuse_slots:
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
            if hit is None and plan["direct"]:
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
            card = await sched.acquire(pos)
            render_cards.add(card)
            if hit is not None:
                base, final = hit
                clip = _segment_clip(config, spec["key"])
                ctx.log_line(
                    f"{label}: cache hit {spec['key'][:16]}"
                    + (" (finished clip)" if clip is not None else " (latents only)"),
                    level="info",
                )
                # 命中也要刷新槽位：LRU 可能清掉槽位而段缓存还在
                await loop.run_in_executor(
                    None, slots.store, config, slot_scope, slots.STAGE_PASS1, pos,
                    base["video"], base["audio"], {"key": spec["key"], "hit": True})
                await loop.run_in_executor(
                    None, slots.store, config, slot_scope, slots.STAGE_PASS2, pos,
                    final["video"], final["audio"], {"key": spec["key"], "hit": True})
                relays[pos].publish(base["video"], base["audio"])
                relays[pos].close()
                if relays2 is not None:
                    relays2[pos].publish(final["video"], final["audio"])
                    relays2[pos].close()
                stamp_pass1(pos, base["video"], base["audio"])
                pass2_latents[pos] = final
                pass2_ready[pos].set()
                progress_done[pos] = 1.0
                sampled[pos] = {"final": None if clip is not None else final,
                                "hit": True, "card": card, "clip": clip,
                                "meta": _segment_meta(config, spec["key"]) if clip else {},
                                "timings": {"cache_load_s": round(monotonic() - marker, 3)}}
                sampled_evt[pos].set()
                return {"index": pos, "hit": True, "card": card}

            def make_continuation(latents, noise_video):
                if not spec["pinned"] or pos == 0 or guide:
                    return None
                upstream_relay = relays[pos - 1]
                # the relay's first x0 is the prefix; sampling publishes step 1
                # before the downstream's step 1 asks for it
                snap = upstream_relay.wait(1, should_cancel=ctx.check_cancelled)
                if snap is None:
                    raise RuntimeError(f"{label}: upstream published no x0 for the join")
                return build_continuation(
                    target_video=latents["video"],
                    target_audio=latents["audio"],
                    prev_video=snap[0],
                    prev_audio=snap[1],
                    noise_video=noise_video,
                    prefix_frames=spec["context_frames"],
                    audio_prefix_frames=plan["audio_context_frames"],
                    seam_min=plan["seam_min"],
                    schedule=schedule,
                    audio_scale=scale,
                    write_head=plan["write_head"],
                    relay=upstream_relay,
                )

            def make_context(latents):
                # 尾帧引导: the upstream's finished pass-1 latent becomes this
                # segment's conditioning head (director ``apply_motion_context``)
                if not guide or not spec["pinned"] or pos == 0:
                    return None
                src = wait_latents(pass1_ready, pass1_latents, pass1_error,
                                   pos - 1, label)
                return build_context_anchors(
                    prev_video=src["video"],
                    prev_audio=src["audio"],
                    prefix_frames=spec["context_frames"],
                    audio_prefix_frames=plan["audio_context_frames"],
                    audio_scale_value=scale,
                )

            def publish_step(step, video_x0, audio_x0):
                # sample_av stamps the step; the relay only keeps the latest x0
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
                        src = wait_latents(pass2_ready, pass2_latents, pass2_error,
                                           pos - 1, f"{label} pass 2")
                        anchors, audio_ref = build_context_anchors(
                            prev_video=src["video"],
                            prev_audio=src["audio"],
                            prefix_frames=spec["context_frames"],
                            audio_prefix_frames=plan["audio_context_frames"],
                            audio_scale_value=scale2,
                        )
                        return None, publish_step2, (anchors, audio_ref)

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
                        prev_audio=snap[1],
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
                continuation_factory=make_continuation,
                context_factory=make_context,
                on_pass1=lambda video, audio: stamp_pass1(pos, video, audio),
                publish=publish_step,
                second_pass=make_second(),
                progress=lambda fraction, stage, message, **extra: report(
                    pos, fraction, stage, message, **extra),
                cancel=ctx.check_cancelled,
                need_frames=False,
            )
            # every step is published; downstream waits from here on return the
            # finished latent instead of blocking (X0Relay: latest wins once closed)
            relays[pos].close()
            if relays2 is not None:
                relays2[pos].close()

            base = _latent_pair(rendered["base_video"], rendered["base_audio"])
            final = _latent_pair(rendered["video"], rendered["audio"])
            if not pass1_ready[pos].is_set():
                stamp_pass1(pos, base["video"], base["audio"])
            pass2_latents[pos] = final
            pass2_ready[pos].set()
            timings = dict(rendered["timings"])
            timings["total_s"] = round(monotonic() - marker, 3)
            await loop.run_in_executor(
                None, slots.store, config, slot_scope, slots.STAGE_PASS1, pos,
                base["video"], base["audio"],
                {"key": spec["key"], "hit": False, "slot": slot_base is not None})
            await loop.run_in_executor(
                None, slots.store, config, slot_scope, slots.STAGE_PASS2, pos,
                final["video"], final["audio"],
                {"key": spec["key"], "hit": False, "slot": slot_base is not None})
            await loop.run_in_executor(None, _save_segment, config, spec["key"], base, final, {
                "index": spec["index"],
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
            ctx.log_line(f"{label}: rendered in {timings['total_s']:.1f}s on card {card}")
            sampled[pos] = {"final": final, "hit": False, "card": card,
                            "slot": slot_base is not None, "timings": timings}
            sampled_evt[pos].set()
            return {"index": pos, "hit": False, "card": card}
        except BaseException as exc:  # relays must not strand downstream segments
            error = exc
            raise
        finally:
            close_relays(pos, error)
            # guide-mode downstream blocks on these latches; a failure must
            # wake it with the cause instead of leaving it spinning
            if not pass1_ready[pos].is_set():
                pass1_error[pos] = error or RuntimeError(
                    "segment ended without pass-1 latents")
                pass1_ready[pos].set()
            if not pass2_ready[pos].is_set():
                pass2_error[pos] = error or RuntimeError(
                    "segment ended without pass-2 latents")
                pass2_ready[pos].set()
            if card is not None:
                try:
                    await sched.release(pos)
                except asyncio.CancelledError:
                    pass

    seg_tasks = [asyncio.ensure_future(run_segment(pos)) for pos in range(total)]
    await sched.seal()

    out_dir = ctx.output_dir
    # follow-decode state, one slot per segment (the director's decode pool):
    # workers decode finished segments on cards the sampler has handed off;
    # the coordinator writes the MP4 strictly in timeline order.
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

    async def _reuse_clip(pos: int, spec: dict[str, Any], result: dict[str, Any]) -> bool:
        """Link a cached finished segment into the job dir; no card, no decode."""
        clip, audio = result["clip"]
        mp4_name, wav_name = segment_clip_names(spec["index"])
        out_mp4, out_wav = out_dir / mp4_name, out_dir / wav_name
        try:
            await loop.run_in_executor(None, _link_or_copy, clip, out_mp4)
            await loop.run_in_executor(None, _link_or_copy, audio, out_wav)
        except OSError as exc:
            log.warning("segment %d clip reuse failed (%s); decoding latents", pos, exc)
            hit = await loop.run_in_executor(None, _load_segment, config, spec["key"])
            if hit is None:
                raise
            result["final"], result["clip"] = hit[1], None
            return False
        meta = result.get("meta") or {}
        frames = int(meta.get("export_frames") or 0)
        if frames <= 0:
            signature = await loop.run_in_executor(None, media.probe_video, out_mp4)
            frames = int(signature.get("frames") or 0)
        if frames <= 0:
            raise RuntimeError(f"seg {pos + 1}: cached clip declares no frame count")
        # the WAV is read once by the join, from the same linked sidecar
        decoded[pos] = None
        decoded_wave[pos] = None
        decoded_timings[pos] = {}
        decoded_info[pos] = {"hit": True, "card": result.get("card"),
                             "timings": dict(result.get("timings") or {}),
                             "cached_clip": True, "frames": frames,
                             "file": mp4_name, "wav": wav_name}
        ctx.log_line(f"seg {pos + 1}/{total}: reused cached clip {mp4_name}")
        return True

    async def decode_worker(worker: int) -> None:
        """Decode whatever is sampled, whenever the sampler gives up a card."""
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
                if result.get("clip") is not None:
                    if await _reuse_clip(pos, specs[pos], result):
                        sampled[pos] = None
                        continue
                while card is None:
                    ctx.check_cancelled()
                    if _failure() is not None:
                        return
                    card = await sched.pop_idle_card(timeout=0.5)
                frames, waveform, timing = await manager.run_in_replica(
                    card, _decode_segment, ctx, runtimes[card],
                    result["final"], int(specs[pos]["latents"]["frame_count"]),
                    lambda fraction, stage, message: report(pos, fraction, stage, message),
                    ctx.check_cancelled,
                )
                decoded[pos] = frames
                decoded_wave[pos] = waveform
                decoded_timings[pos] = timing
                decoded_info[pos] = {"hit": bool(result.get("hit")),
                                     "slot": bool(result.get("slot")),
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

    encoded_count = 0
    try:
        decode_tasks = [asyncio.ensure_future(decode_worker(i))
                        for i in range(max(1, len(sched.cards)))]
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
            hit = bool(info.get("hit"))
            seg_card = info.get("card")
            mp4_name, wav_name = segment_clip_names(spec["index"])
            out_mp4, out_wav = out_dir / mp4_name, out_dir / wav_name

            if info.get("cached_clip"):
                # the finished clip was linked into the job dir during decode
                segment_frames = int(info.get("frames") or 0)
                if segment_frames <= 0:
                    raise RuntimeError(f"seg {pos + 1}: cached clip declares no frames")
            else:
                if frames is None:
                    raise RuntimeError(f"seg {pos + 1}: decode produced no frames")
                frames, waveform = _trim(frames, waveform, spec["trim_frames"], fps)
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

            seg_paths.append(out_mp4)
            seg_wavs.append(out_wav)
            frames_total += segment_frames
            segments_meta.append({
                "index": spec["index"],
                "pinned": spec["pinned"],
                "cache": "hit" if hit else ("slot" if info.get("slot") else "miss"),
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
            with progress_lock:
                # encode sits between the sampling band and the join; the job
                # percent keeps its no-backwards rule here too
                pct = max(last_pct[0], 90.0 + 3.0 * encoded_count / max(1, len(needed)))
                pct = min(pct, 93.0)
                last_pct[0] = pct
            ctx.progress(
                pct, "encode",
                f"encoded {encoded_count}/{len(needed)} segment clip(s)",
                segment=spec["index"] + 1, segment_total=total,
                segments_done=total, remaining_segments=0,
                phase="encode",
                stage_percent=round(100.0 * encoded_count / max(1, len(needed)), 2),
            )
            ctx.check_cancelled()

        await asyncio.gather(*seg_tasks)
        await asyncio.gather(*decode_tasks)
        if not seg_paths:
            raise RuntimeError("series produced no segments")
        # The join always reads the local segment mp4s.  With continuity off no
        # frame needs grading, so the clips are spliced at packet level (video
        # copied verbatim) and only the track is rebuilt; continuity on decodes,
        # grades the two windows touching every seam and encodes once.
        # 「选择运行」 joins each run of checked segments on its own and never
        # across a gap; run 1 is the job's clip, later runs get ``run_NN``.
        runs = _selection_runs(specs, needed)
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
                join = functools.partial(
                    media.concat_video, paths, mp4, wavs,
                    wav_path=wav, fps=fps, sample_rate=AUDIO_SAMPLE_RATE, seam=True)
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

        timings = {"total_s": round(monotonic() - started, 3)}
        result = _series_result(ctx, plan, segment_keys, series_key, hit=False,
                                frames_total=frames_total, audio_seconds=audio_seconds,
                                output_size=(int(info["width"]), int(info["height"])),
                                segments_meta=segments_meta, timings=timings,
                                chains=sched.chains, slot_scope=slot_scope,
                                merge_mode=info.get("mode"),
                                runs=runs, run_files=run_files)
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
        pending = [task for task in list(seg_tasks) + list(decode_tasks)
                   if task is not None]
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


def _cached_segments_meta(config, specs: list[dict[str, Any]],
                          segment_keys: list[str]) -> list[dict[str, Any]]:
    """Per-segment rows for a warm series result, rebuilt from the segment cache.

    A series cache hit skips rendering, so the live per-segment info does not
    exist; the cached ``meta.json`` carries the same counts and timings, and the
    API contract stays identical whether the series was rendered or served.
    """
    rows = []
    for spec, key in zip(specs, segment_keys):
        if not spec["render"]:
            continue  # a 「选择运行」 only delivers the checked segments
        meta: dict[str, Any] = {}
        try:
            meta = json.loads((_segment_dir(config, key) / "meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
        mp4_name, wav_name = segment_clip_names(spec["index"])
        rows.append({
            "index": int(meta.get("index", spec["index"])),
            "pinned": bool(meta.get("pinned", spec["pinned"])),
            "cache": "hit",
            "card": None,
            "sample_frames": int(meta.get("sample_frames", spec["latents"]["frame_count"])),
            "trim_frames": int(meta.get("trim_frames", spec["trim_frames"])),
            "export_frames": int(meta.get("export_frames", spec["export_frames"])),
            "seed": int(meta.get("seed", spec["seed"])),
            "keyframes": int(meta.get("keyframes", len(spec["keyframes"]))),
            "references": int(meta.get("references", len(spec["references"]))),
            "videos": int(meta.get("videos", len(spec["videos"]))),
            "audios": int(meta.get("audios", len(spec["audios"]))),
            "reference_drops": meta.get("reference_drops", spec["reference_drops"]),
            "key": meta.get("key") or key,
            "file": meta.get("file") or mp4_name,
            "wav": meta.get("wav") or wav_name,
            "timings": dict(meta.get("timings") or {}),
        })
    return rows


def _series_result(
    ctx: JobContext,
    plan: dict[str, Any],
    segment_keys: list[str],
    series_key: str,
    *,
    hit: bool,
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
            "second_stage": ("direct" if plan["direct"]
                             else ("pair" if plan["upscale"] is not None else "off")),
            "frames": frames_total,
            "fps": fps,
            "duration_s": round(frames_total / float(fps), 3),
            "audio_s": round(audio_seconds, 3),
            "audio_sample_rate": AUDIO_SAMPLE_RATE,
            "steps": plan["steps"],
            "loras": [[Path(path).name, strength]
                      for path, strength in (plan["loras"] or [])],
            "attention_backend": plan["attention_backend"],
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
            "cache": {"key": series_key, "hit": hit, "segments": segment_keys},
            "slots": {"scope": slot_scope, "reuse_on_second_pass": True},
            "merge": merge_mode,
            "timings": timings,
        },
    }
