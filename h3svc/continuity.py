"""Segment continuation: the director's taper-redraw prefix, ported numerically.

A series renders segment ``i`` against the tail of segment ``i-1``. Two things
are carried across the seam:

1. **The clean tail latent.**  The last ``prefix_frames`` pixels (22 by default,
   which is exactly 7 latent steps on the 1/4/4/4/4 frame cycle) are written
   into the head of the next segment's empty video latent, and the last
   ``audio_prefix_frames`` frames (24 -> 40 audio ticks) into its audio latent.
   An audio tail is pinned by a cosine ramp; the video tail is pinned by the
   taper weights of :func:`prefix_token_weights`.

2. **Per-step head refresh against the live x0.**  ``continue`` waits on the
   upstream's published x0 (:meth:`Continuation.pace`) and then writes the
   upstream's **newest** x0 whose step is **not lower than the current step**
   into the head, every single sampler step.  The relay barrier guarantees that
   lower bound (``upstream_steps >= step``); the take has no upper bound, so an
   upstream that ran ahead supplies its fresher x0.  This is the director's
   per-step ``H3MG_PREFIX_REFRESH`` / ``sampler_relay.refresh_video_prefix``:
   the head no longer freezes on the cold-start snapshot.  The cone taper
   ``denoise_mask`` still mixes the written head back, exactly like
   ``KSamplerX0Inpaint`` after ``apply_latent_continue``.  ``guide`` waits the
   same way and writes nothing (its anchors are keyframes, not a latent head).

The per-step arithmetic mirrors ComfyUI's ``KSamplerX0Inpaint`` and
``MiniMaxH3.scale_latent_inpaint`` exactly (see :func:`h3svc.sampling.sample_av`):

* x input  = ``x*mask + injected*(1-mask)``            (video, ``x_blend_weight``
  is 0 because our mask is already quantized); the audio side keeps its
  unquantized mask and the tiny ``x_blend_weight`` blend.
* injected = ``0.999*clean + 0.001*noise``             (video, VISUAL_COND_TIMESTEP)
  injected = ``clean_audio * sigma_v/sigma_a``          (audio, sampler units)
* x output = ``denoised*mask + latent_image*(1-mask)``
* the model's own velocity is masked by the same weights *before* the audio
  ``audio_scale`` conversion (``h3svc.models.dit.forward``).

Units: every tensor this module stores is **native** (``video`` latent as the
sampler carries it, ``audio`` after the removal of ``audio_scale`` -- i.e. what
``sample_av`` returns).  :class:`Continuation` multiplies the audio by
``audio_scale`` where ComfyUI's ``latent_image`` convention expects it.
"""

from __future__ import annotations

import logging
import math
import threading
from typing import Any, Callable, Optional, Sequence

import torch

log = logging.getLogger(__name__)

FPS = 24.0
AUDIO_HZ = 40.0
FRAME_RESCALE = 5.0 / 3.0
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)

#: Pixel windows that map to a whole number of VAE latent steps from cycle 0.
CONTEXT_FRAME_CHOICES = (5, 22, 39, 56)
DEFAULT_CONTEXT_FRAMES = 22
DEFAULT_AUDIO_CONTEXT_FRAMES = 24

SEAM_TAPER_TOKENS = 4
SEAM_MIN_MASK = 0.10
SEAM_FLOOR_MIN = 0.0
SEAM_FLOOR_MAX = 0.95
AUDIO_SOFT_RELEASE_TICKS = 8
VISUAL_COND_TIMESTEP = 0.999

#: ``H3MG_X0_STEP_LAG`` in the director. 1 = a downstream step ``k`` needs the
#: upstream's ``k``-th published x0 ("reference step >= current step").
DEFAULT_X0_LAG = 1

#: ``H3MG_X0_LAG=成品`` (director ``X0_LAG_FINAL``): the join waits for the
#: upstream's **finished** x0 instead of a fixed lead.  Multi-card output then
#: equals the single-card render bit for bit -- at the price of serial segments.
X0_LAG_FINAL = -1

#: Words the director maps to :data:`X0_LAG_FINAL` (case-insensitive).
X0_LAG_FINAL_WORDS = ("auto", "final", "full", "step", "done", "成品", "-1")


def normalize_x0_lag(raw: Any) -> int:
    """Director's ``x0_lag()``: always a positive wavefront lag (parallel).

    「成品/final/-1」类词一律折成 :data:`DEFAULT_X0_LAG` 的逐步骤波前——取上游
    **最新的** x0（「最近一步不低于该步、无论是否成品」），不阻塞、不串行。原来
    的 ``X0_LAG_FINAL`` 单卡串行臂已删除，段间引导只保留这一条并行机制。
    """
    if isinstance(raw, bool):
        return DEFAULT_X0_LAG
    if isinstance(raw, int):
        return raw if raw >= 1 else DEFAULT_X0_LAG
    text = str(raw if raw is not None else "").strip()
    if text.lower() in X0_LAG_FINAL_WORDS:
        return DEFAULT_X0_LAG
    if not text:
        return DEFAULT_X0_LAG
    try:
        return normalize_x0_lag(int(text))
    except (TypeError, ValueError):
        log.warning("x0_lag=%r is not an integer -> %d (parallel)", raw, DEFAULT_X0_LAG)
        return DEFAULT_X0_LAG

#: The director's two continuity strategies: ``guide`` (default) pins the tail as
#: conditioning keyframes and trims the decoded head; ``continue`` writes the
#: tail latent into the target head and remasks it every step.
CONTINUITY_MODE_GUIDE = "guide"
CONTINUITY_MODE_CONTINUE = "continue"
CONTINUE_MODE_ALIASES = frozenset({
    "continue", "continuation", "latent", "guide_redraw", "guide+redraw", "redraw",
})


def resolve_continuity_mode(raw: Any) -> str:
    """Director's ``resolve_continuity_mode``: unknown values mean guide."""
    text = str(raw or "").strip().lower()
    return CONTINUITY_MODE_CONTINUE if text in CONTINUE_MODE_ALIASES else CONTINUITY_MODE_GUIDE


def snap_context_frames(raw: int | float | None) -> int:
    try:
        n = int(raw or DEFAULT_CONTEXT_FRAMES)
    except (TypeError, ValueError):
        n = DEFAULT_CONTEXT_FRAMES
    return int(min(CONTEXT_FRAME_CHOICES, key=lambda g: (abs(g - n), -g)))


def pixel_frames_for_latent_t(latent_t: int) -> int:
    return sum(FRAME_PER_TOKEN[k % 5] for k in range(int(latent_t)))


def steps_for_frames(n: int) -> int | None:
    k, covered = 0, 0
    while covered < n:
        covered += FRAME_PER_TOKEN[k % 5]
        k += 1
    return k if covered == n else None


def step_offsets(latent_t: int) -> list[int]:
    out, acc = [], 0
    for k in range(int(latent_t)):
        out.append(acc)
        acc += FRAME_PER_TOKEN[k % 5]
    return out


def clamp_seam_min_mask(value: Any) -> float:
    try:
        n = float(value)
    except (TypeError, ValueError):
        n = SEAM_MIN_MASK
    if not math.isfinite(n):
        n = SEAM_MIN_MASK
    return max(SEAM_FLOOR_MIN, min(SEAM_FLOOR_MAX, n))


def prefix_token_weights(
    prefix_steps: int,
    taper_steps: int = SEAM_TAPER_TOKENS,
    seam_min: float | None = None,
) -> tuple[float, ...]:
    """1.0 on the disposable head, taper toward ``seam_min`` (0 = hard lock)."""
    n = int(prefix_steps)
    if n < 1:
        return ()
    taper = max(1, min(int(taper_steps), n))
    head = n - taper
    floor = clamp_seam_min_mask(SEAM_MIN_MASK if seam_min is None else seam_min)
    weights = [1.0] * head
    weights.extend(1.0 + (floor - 1.0) * (float(i + 1) / float(taper)) for i in range(taper))
    return tuple(weights)


def schedule_values(sigmas: Any) -> tuple[float, ...]:
    if torch.is_tensor(sigmas):
        raw = sigmas.detach().float().reshape(-1).cpu().tolist()
    else:
        raw = list(sigmas or ())
    values = [float(v) for v in raw if math.isfinite(float(v)) and float(v) >= 0.0]
    return tuple(sorted(set(values), reverse=True))


def next_sigma_ratio(current: float, sigmas: Any) -> float:
    cur = float(current)
    if not math.isfinite(cur) or cur <= 0.0:
        return 0.0
    tol = max(1e-7, abs(cur) * 1e-6)
    for cand in schedule_values(sigmas):
        if cand < cur - tol:
            return max(0.0, min(1.0, cand / cur))
    return 0.0


def live_prefix_weights(
    prefix_steps: int,
    sigma: float,
    schedule: Any,
    seam_min: float,
) -> tuple[float, ...]:
    """Per-step taper: the seam follows ``sigma`` but never drops below ``seam_min``."""
    floor = clamp_seam_min_mask(seam_min)
    ratio = next_sigma_ratio(sigma, schedule)
    out: list[float] = []
    for base in prefix_token_weights(prefix_steps, seam_min=floor):
        if base >= 0.999:
            out.append(1.0)
        elif floor <= 0.0:
            out.append(max(0.0, float(base) * max(float(ratio), 0.0)))
        else:
            out.append(max(floor, float(base) * max(float(ratio), 0.5)))
    return tuple(out)


def quantize_mask(mask: torch.Tensor) -> torch.Tensor:
    """ComfyUI's ``ceil(m*256)/256`` on the token grid (keeps the mask exactly 1 open)."""
    return torch.ceil(mask * 256.0) / 256.0


def video_prefix_mask(
    t_steps: int,
    prefix_steps: int,
    *,
    height: int,
    width: int,
    device,
    dtype=torch.float32,
    weights: Sequence[float] | None = None,
) -> torch.Tensor:
    """Live video denoise mask ``[1,1,T,H,W]`` (1 = free, 0 = pinned)."""
    t = int(t_steps)
    mask = torch.ones((1, 1, t, max(1, int(height)), max(1, int(width))),
                      device=device, dtype=torch.float32)
    n = max(0, min(int(prefix_steps), t))
    if n < 1:
        return mask.to(dtype)
    ramp = weights[:n] if weights is not None else prefix_token_weights(n)
    mask[:, :, :n] = torch.as_tensor(ramp, device=device, dtype=torch.float32).view(1, 1, n, 1, 1)
    return mask.to(dtype)


def audio_prefix_mask(audio_t: int, pin_ticks: int, *, device, dtype=torch.float32) -> torch.Tensor:
    """Static audio denoise mask ``[1,1,1,T]``: 0 over the pin, cosine release, 1 after."""
    mask = torch.ones((1, 1, 1, int(audio_t)), device=device, dtype=torch.float32)
    n = max(0, min(int(pin_ticks), int(audio_t)))
    if n < 1:
        return mask.to(dtype)
    mask[..., :n] = 0.0
    release = min(AUDIO_SOFT_RELEASE_TICKS, n)
    if release >= 1:
        # The director builds this ramp on CPU (the node's latent is host-side
        # there); CPU and CUDA ``cos`` disagree by 1 ulp at idx 1 and 3, and the
        # blend reads the raw value, so keep the host rounding to stay bit-exact.
        idx = torch.arange(1, release + 1, dtype=torch.float32)
        ramp = 0.5 - 0.5 * torch.cos(math.pi * idx / float(release))
        mask[..., n - release:n] = ramp.view(1, 1, 1, -1).to(device=mask.device)
    return mask.to(dtype)


class X0Relay:
    """Hand-off of one pass's per-step x0 between two segment threads.

    The publisher runs inside the upstream segment's sampler loop; the consumer
    blocks inside the downstream segment's sampler loop.  Every snapshot is
    moved to CPU (the two segments usually sit on different cards) and the
    consumer copies it to its own device.

    Two director primitives, ported verbatim:

    * **The barrier.** A consumer at step ``k`` (1-based) first waits for the
      upstream to have published ``k + lag - 1`` snapshots -- ``bus.wait`` plus
      ``H3MG_X0_STEP_LAG`` in the director.  With ``lag = X0_LAG_FINAL`` the
      barrier is the upstream's completion instead (``x0_tap.wait_final``).
    * **The take.** It then returns the upstream's **newest** snapshot
      (``x0_tap.take()``), with no upper bound: if the upstream ran ahead, the
      downstream gets the fresher x0, exactly like the director.  Only one
      snapshot is retained per relay, also like ``x0_tap``.

    The director's parallel arm is therefore timing-dependent by construction
    ("前缀随竞态漂移"); the bitwise-single-card arm is ``X0_LAG_FINAL``, where
    the barrier and the take both land on the finished latent.
    """

    def __init__(self, lag: int = DEFAULT_X0_LAG) -> None:
        # parallel wavefront only: the下游取上游最新 x0, 不进入「等成品」串行臂
        self.lag = max(1, int(lag))
        self._cond = threading.Condition()
        self._snap: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        self._steps = 0
        self._closed = False
        self._error: Optional[BaseException] = None

    def publish(self, video_x0: torch.Tensor, audio_x0: torch.Tensor) -> None:
        """Called once per sampler step with the blended x0 (video native, audio native)."""
        v = video_x0.detach().to("cpu", torch.float32)
        a = audio_x0.detach().to("cpu", torch.float32)
        with self._cond:
            self._steps += 1
            self._snap = (v, a)
            self._cond.notify_all()

    def close(self, error: Optional[BaseException] = None) -> None:
        with self._cond:
            self._closed = True
            # first failure wins: a later bare close must not hide it
            if error is not None:
                self._error = error
            self._cond.notify_all()

    def wait(
        self,
        step: int,
        *,
        should_cancel: Optional[Callable[[], None]] = None,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """Director barrier, then ``take()``: wait for ``step + lag - 1``
        publishes (or the upstream's completion when ``lag`` is FINAL), then
        return the newest published snapshot."""
        return self.wait_step(step, should_cancel=should_cancel)[0]

    def wait_step(
        self,
        step: int,
        *,
        should_cancel: Optional[Callable[[], None]] = None,
    ) -> tuple[Optional[tuple[torch.Tensor, torch.Tensor]], int]:
        """Same barrier/take, plus how many x0 the upstream had published when
        the snapshot was taken (i.e. which step the take landed on)."""
        final = self.lag == X0_LAG_FINAL
        want = 1 if final else max(1, int(step) + self.lag - 1)
        with self._cond:
            while True:
                if self._error is not None:
                    raise RuntimeError(
                        f"upstream segment failed: {self._error}") from self._error
                if self._closed or (not final and self._steps >= want):
                    break
                if should_cancel is not None:
                    should_cancel()
                self._cond.wait(0.05)
            return self._snap, self._steps


class Continuation:
    """The pinned head of one segment plus its step-pacing source."""

    def __init__(
        self,
        *,
        latent_video: torch.Tensor,
        latent_audio: torch.Tensor,
        noise_video: torch.Tensor,
        prefix_steps: int,
        audio_ticks: int,
        seam_min: float,
        schedule: Sequence[float],
        audio_scale: float,
        relay: Optional[X0Relay] = None,
        write_head: bool = True,
        tail_start: int = 0,
        head_from: int = 0,
        head_to: int = 0,
    ) -> None:
        self.latent_video = latent_video
        self.latent_audio = latent_audio
        self.noise_video = noise_video
        self.prefix_steps = int(prefix_steps)
        self.audio_ticks = int(audio_ticks)
        self.seam_min = float(seam_min)
        self.schedule = tuple(float(x) for x in schedule)
        self.audio_scale = float(audio_scale)
        self.relay = relay
        self.write_head = bool(write_head)
        # upstream-tail slice written into the head at cold start; ``pace``
        # rewrites the same slice every step from the upstream's newest x0
        self._tail_start = int(tail_start)
        self._head_from = int(head_from)
        self._head_to = int(head_to)
        self._audio_raw: Optional[torch.Tensor] = None
        self._audio_q: Optional[torch.Tensor] = None

    @property
    def device(self) -> torch.device:
        return self.latent_video.device

    def video_prefix(self) -> torch.Tensor:
        return self.latent_video[:, :, : self.prefix_steps]

    def pace(self, step: int, *, should_cancel: Optional[Callable[[], None]] = None) -> None:
        """Take the upstream's newest x0 (step ``>= step``) and write the head.

        Every sampler step the relay's barrier guarantees the upstream has
        published an x0 whose step is **not lower than this step**; the take is
        the newest such snapshot.  We copy its tail into the live head
        ``[head_from:head_to]``, so the seam follows the upstream instead of
        freezing on the cold-start snapshot -- the director's r315
        ``H3MG_PREFIX_REFRESH`` / ``sampler_relay.refresh_video_prefix``.  The
        cone ``denoise_mask`` still mixes it back, like ``apply_latent_continue``.
        """
        if self.relay is None:
            return
        snap = self.relay.wait(step, should_cancel=should_cancel)
        if snap is not None:
            self._write_head(snap[0])

    def _write_head(self, up_video: torch.Tensor) -> None:
        """Copy the upstream tail into the live head in place (native units)."""
        if up_video is None:
            return
        up = up_video
        if up.ndim == 4:
            up = up.unsqueeze(0)
        tail_start, head_from, head_to = self._tail_start, self._head_from, self._head_to
        if head_to <= head_from:
            return
        up_t = int(up.shape[2])
        take = min(head_to, up_t - tail_start)
        if take <= head_from:
            return
        self.latent_video[:, :, head_from:take] = up[
            :, :, tail_start + head_from : tail_start + take
        ].to(device=self.latent_video.device, dtype=self.latent_video.dtype)

    def video_mask(self, sigma: float) -> torch.Tensor:
        weights = live_prefix_weights(self.prefix_steps, float(sigma), self.schedule, self.seam_min)
        mask = video_prefix_mask(
            int(self.latent_video.shape[2]),
            self.prefix_steps,
            height=int(self.latent_video.shape[3]),
            width=int(self.latent_video.shape[4]),
            device=self.latent_video.device,
            weights=weights,
        )
        return quantize_mask(mask)

    def audio_masks(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``(raw, quantized)`` audio masks, both ``[1,1,1,T]``."""
        if self._audio_raw is None:
            self._audio_raw = audio_prefix_mask(
                int(self.latent_audio.shape[-1]),
                self.audio_ticks,
                device=self.latent_audio.device,
            )
            self._audio_q = quantize_mask(self._audio_raw)
        return self._audio_raw, self._audio_q


def _phase_aligned_tail_start(total: int, n_steps: int) -> int:
    if n_steps > total:
        raise ValueError(
            f"continuation: need {n_steps} latent steps, upstream has {total}"
        )
    start = int(total) - int(n_steps)
    if start % 5 != 0:
        raise RuntimeError(
            f"continuation: upstream tail starts on cycle {start % 5} != 0; refusing a shifted join"
        )
    return start


def build_continuation(
    *,
    target_video: torch.Tensor,
    target_audio: torch.Tensor,
    prev_video: torch.Tensor,
    prev_audio: torch.Tensor,
    noise_video: torch.Tensor,
    prefix_frames: int | float | None = DEFAULT_CONTEXT_FRAMES,
    audio_prefix_frames: int | float | None = DEFAULT_AUDIO_CONTEXT_FRAMES,
    seam_min: float | None = None,
    schedule: Sequence[float],
    audio_scale: float,
    write_head: bool = True,
    relay: Optional[X0Relay] = None,
) -> Continuation:
    """Write the upstream tail into the head of an empty target latent pair.

    ``prev_video`` / ``prev_audio`` / ``noise_video`` are native; the returned
    :class:`Continuation` keeps them on the target's device.
    """
    seam = clamp_seam_min_mask(SEAM_MIN_MASK if seam_min is None else seam_min)
    video = target_video.clone()
    audio = target_audio.clone()

    t_total = int(video.shape[2])
    prev_t = int(prev_video.shape[2])
    if tuple(prev_video.shape[1:2]) != tuple(video.shape[1:2]) or \
            tuple(prev_video.shape[3:]) != tuple(video.shape[3:]):
        raise ValueError(
            f"continuation: upstream latent {tuple(prev_video.shape)} does not match "
            f"target {tuple(video.shape)}"
        )

    n_frames = snap_context_frames(prefix_frames)
    steps = steps_for_frames(n_frames)
    if steps is None:
        raise ValueError(f"continuation: {n_frames} frames is not a whole number of latent steps")
    frames_total = pixel_frames_for_latent_t(t_total)
    if n_frames >= frames_total:
        raise ValueError(
            f"continuation: cannot write {n_frames} frames into a {frames_total}-frame clip"
        )

    start = _phase_aligned_tail_start(prev_t, steps)
    t_tail = min(int(steps), t_total - 1)
    taper = max(1, min(SEAM_TAPER_TOKENS, t_tail))
    head = t_tail - taper
    # write_head=False keeps the head tokens as they are (the upscaled base draft
    # on the second pass) so the head shares the body's sigma instead of being
    # seeded with a half-finished upstream frame (r360-z, rule 126).
    w_start = 0 if write_head else head
    if w_start < t_tail:
        video[:, :, w_start:t_tail] = prev_video[:, :, start + w_start:start + t_tail].to(
            device=video.device, dtype=video.dtype
        )

    a_frames = int(audio_prefix_frames or DEFAULT_AUDIO_CONTEXT_FRAMES)
    rt = int(round(a_frames / FPS * AUDIO_HZ))
    audio_t = int(audio.shape[-1])
    prev_audio_t = int(prev_audio.shape[-1])
    rt = max(1, min(rt, prev_audio_t, audio_t))
    audio[..., :rt] = prev_audio[..., prev_audio_t - rt:].to(
        device=audio.device, dtype=audio.dtype
    )

    log.info(
        "continuation: %d-frame prefix (%d steps, write_head=%s, start token %d) "
        "+ %d audio ticks; seam=%.2f",
        n_frames, t_tail, write_head, w_start, rt, seam,
    )
    return Continuation(
        latent_video=video,
        latent_audio=audio,
        noise_video=noise_video.to(device=video.device, dtype=video.dtype),
        prefix_steps=t_tail,
        audio_ticks=rt,
        seam_min=seam,
        schedule=schedule,
        audio_scale=audio_scale,
        relay=relay,
        write_head=write_head,
        tail_start=start,
        head_from=w_start,
        head_to=t_tail,
    )


def build_context_anchors(
    *,
    prev_video: torch.Tensor,
    prev_audio: torch.Tensor | None = None,
    prefix_frames: int | float | None = DEFAULT_CONTEXT_FRAMES,
    audio_prefix_frames: int | float | None = DEFAULT_AUDIO_CONTEXT_FRAMES,
    audio_scale_value: float = 1.0,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """The director's **guide** tail (``apply_motion_context``), latent side.

    The upstream tail becomes conditioning keyframes: one latent step per
    anchor, placed at that step's first pixel (0, 1, 5, 9, ...), which is what
    the director's layout patch rewrites interior keyframe times to.  The
    audio tail is a reference audio block that ends with the video pin
    (``end_frame``), so both heads stop at the same pixel.

    The upstream x0 is in sampler units: video is native, audio is native but
    conditioning latents follow ComfyUI's ``latent_image`` convention, hence
    the ``audio_scale_value`` multiply (the director slices ``prev_av`` there,
    which already carries the scale).
    """
    video = prev_video
    if video.ndim == 4:
        video = video.unsqueeze(0)
    n_frames = snap_context_frames(prefix_frames)
    steps = steps_for_frames(n_frames)
    if steps is None:
        raise ValueError(
            f"guide: {n_frames} frames is not a whole number of latent steps "
            f"(use {', '.join(str(x) for x in CONTEXT_FRAME_CHOICES)})"
        )
    total = int(video.shape[2])
    start = _phase_aligned_tail_start(total, steps)
    anchors = [
        {
            "resolved_frame_index": int(offset),
            "latent": video[:1, :, start + k : start + k + 1].clone(),
            "context": True,
        }
        for k, offset in enumerate(step_offsets(steps))
    ]

    audio_ref = None
    if prev_audio is not None:
        audio = prev_audio
        total_t = int(audio.shape[-1])
        if total_t > 0:
            frames_total = pixel_frames_for_latent_t(total)
            overhang = float(total_t) - FRAME_RESCALE * float(frames_total)
            if not (0.0 <= overhang < 1.0):
                overhang = 0.0
            end_frame = float(n_frames) + overhang / FRAME_RESCALE
            end_frame = round(FRAME_RESCALE * end_frame) / FRAME_RESCALE
            a_frames = int(audio_prefix_frames or DEFAULT_AUDIO_CONTEXT_FRAMES)
            rt = int(round(a_frames / FPS * AUDIO_HZ))
            if rt > total_t:
                rt = total_t
            if rt < 1:
                raise ValueError("guide: empty audio window")
            # the window ends with the upstream *video* end (director's
            # ``audio_end_limit = pin_end_px``), not with the target pin span
            audio_end = int(round(float(frames_total) / FPS * AUDIO_HZ))
            audio_end = max(rt, min(total_t, audio_end))
            audio_start = audio_end - rt
            if audio_start < 0:
                audio_start = 0
                rt = audio_end
            tail = audio[:1, ..., audio_start:audio_end].clone()
            audio_ref = {
                "kind": "audio",
                "ref_audio_t": rt,
                "audio_latent": tail * float(audio_scale_value),
                "end_frame": float(end_frame),
            }

    log.info(
        "guide: %d-frame tail as %d context blocks (steps %d..%d of %d)"
        "%s",
        n_frames,
        len(anchors),
        start,
        start + steps - 1,
        total,
        f"; audio {audio_ref['ref_audio_t']} steps" if audio_ref else "",
    )
    return anchors, audio_ref
