"""Segment-join seam treatment, ported from the director's ``continuity_seam``.

The director never stream-copies segment MP4s: the merge decodes every clip to
uint8 frames, runs this pipeline on the two windows that touch each join, copies
them into one uint8 buffer and encodes the result once (``concat_chunks_lazy``
in ``director/segment_continuity.py``).  That is the path here too.

Knob values are the director's ``continuity_knobs`` verbatim.  Most of them are
pinned to zero, so the active path is the low-frequency opening grade plus the
additive opening luma (``concat_continuous_chunks``: every continuity join is
graded, there is no hard-cut skip); the hold/pop and micro-bridge steps are
ported anyway so turning a knob on behaves exactly like the director.

Frame layout differs: the director works on ``[T, H, W, C]``, this package on
``[T, C, H, W]``.  The maths is per frame / per pixel, so only the indexing
changed.  The merged buffer stays uint8.  The float32 windows run on the GPU
(``_grade_device``, CUDA by default like the director) and the result is copied
back to uint8 on the buffer's device; ``H3_DIRECTOR_GRADE_DEVICE=cpu`` forces
the CPU fallback.
"""

from __future__ import annotations

import logging
import os

import torch
import torch.nn.functional as F

log = logging.getLogger(__name__)

# --- continuity knobs (director/continuity_knobs.py, verbatim) --------------
CONTINUITY_SEAM_SOFTEN_FRAMES = 0
CONTINUITY_TAIL_LUMA_BLEND = 0
CONTINUITY_OPENING_EXPOSURE_SMOOTH = 0
CONTINUITY_OPENING_LUMA_BLEND = 0
CONTINUITY_OPENING_EXPOSURE_SPIKE = 0.008
CONTINUITY_SEAM_ADD_LUMA_FRAMES = 12
CONTINUITY_SEAM_ADD_LUMA_MAX = 0.10
CONTINUITY_EXPORT_GRADE_FRAMES = 12
CONTINUITY_EXPORT_GRADE_WEIGHT = 0.70
CONTINUITY_EXPORT_GRADE_BLUR = 64
CONTINUITY_BODY0_SEAM_WEIGHT = 0.0
CONTINUITY_BODY1_SEAM_WEIGHT = 0.0
CONTINUITY_MICRO_SEAM_MAD = 99.0
CONTINUITY_MICRO_SEAM_WEIGHT = 0.0
CONTINUITY_MICRO_SEAM_WEIGHT_MAX = 0.0
CONTINUITY_MICRO_SEAM_SECOND_WEIGHT = 0.0
CONTINUITY_MICRO_SEAM_THIRD_WEIGHT = 0.0
CONTINUITY_MICRO_SEAM_MAD_SPAN = 8.0
CONTINUITY_TAIL_SOFTEN_FRAMES = 0
CONTINUITY_HOLD_MAX_FRAMES = 0
CONTINUITY_HOLD_MAD = 4.5
CONTINUITY_HOLD_POP_JUMP_MAD = 10.0
CONTINUITY_HOLD_POP_BRIDGE_WEIGHT = 0.0
CONTINUITY_HOLD_POP_BRIDGE_WEIGHT_MAX = 0.0
CONTINUITY_HOLD_POP_LAND_WEIGHT = 0.0
CONTINUITY_HOLD_POP_LOOKAHEAD = 2
CONTINUITY_HOLD_POP_SCAN = 6
CONTINUITY_HOLD_POP_LOWFREQ = False
CONTINUITY_HOLD_POP_BLUR = 32
CONTINUITY_SPIKE_PREV_MAD = 6.5
CONTINUITY_SPIKE_JUMP_MAD = 12.0
CONTINUITY_SPIKE_WEIGHT = 0.0
CONTINUITY_SPIKE_LAND_WEIGHT = 0.0
CONTINUITY_SPIKE_SCAN = 5
CONTINUITY_HOLD_POP_ON_TAIL = False

# audio seam handling (director/audio_export.py)
DEFAULT_SEAM_MS = 4.0
DEFAULT_SEAM_OUT_MS = 4.0
SEAM_SNAP_RATIO = 0.15
SEAM_SNAP_MAX_MS = 120.0
SEAM_SNAP_MIN_LEVEL = 0.02
SEAM_SNAP_FRAME_MS = 5.0
SEAM_SNAP_ZERO_X_MS = 5.0
SEAM_SNAP_TAIL_MS = 40.0
SEAM_SNAP_FLOOR_RATIO = 0.35


def frames_as(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Convert across the uint8 [0,255] / float32 [0,1] boundary.

    A bare ``.to(dtype)`` truncates float [0,1] to black; this is the one
    conversion every cross-domain assignment goes through (director's
    ``cache_codecs._frames_as``).
    """
    x = x.detach()
    if dtype == torch.uint8:
        if x.dtype == torch.uint8:
            return x
        return x.float().clamp(0, 1).mul(255).round().clamp(0, 255).to(torch.uint8)
    if x.dtype == torch.uint8:
        return x.float().div(255.0)
    return x.to(dtype)


def _fit_canvas(frame: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Resize one frame to the join canvas. Only reached on mixed canvases,
    which the encoder refuses upstream."""
    if tuple(frame.shape[-2:]) == (int(height), int(width)):
        return frame
    out = F.interpolate(frame.float().unsqueeze(0), size=(int(height), int(width)),
                        mode="bilinear", align_corners=False)
    return out.squeeze(0)


def _proxy_mad(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cheap mean-abs diff on a spatial proxy (RGB only), 0..255 scale."""
    if int(a.shape[0]) != int(b.shape[0]):
        return 1e9
    aa = frames_as(a[:, :3], torch.float32)
    bb = frames_as(b[:, :3], torch.float32)
    step_h = max(1, int(aa.shape[2]) // 64)
    step_w = max(1, int(aa.shape[3]) // 64)
    aa = aa[:, :, ::step_h, ::step_w]
    bb = bb[:, :, ::step_h, ::step_w]
    return float((aa - bb).abs().mean().item() * 255.0)


def _frame_mad(a: torch.Tensor, b: torch.Tensor) -> float:
    # keep uint8 intact: casting first hides the domain from ``frames_as`` and
    # the 0..255 scale gets applied twice (MAD 255x too high -> every join a cut)
    aa = a.detach()
    bb = b.detach()
    if aa.dim() == 3:
        aa = aa.unsqueeze(0)
        bb = bb.unsqueeze(0)
    return _proxy_mad(aa, bb)


def seam_cut_mad(left: torch.Tensor, body: torch.Tensor) -> float:
    if left is None or body is None or int(left.shape[0]) < 1 or int(body.shape[0]) < 1:
        return 0.0
    return _frame_mad(left[-1], body[0])


def _grade_device() -> torch.device:
    """Device for the export opening grade (director ``_grade_device``).

    The grade is a per-pixel box blur plus an elementwise lerp: no pixel
    couples to another frame or to neighbour ordering, so the GPU reproduces
    the CPU numbers to float32 rounding while a twelve-frame pass drops from
    minutes to milliseconds. ``H3_DIRECTOR_GRADE_DEVICE=cpu`` forces the CPU
    path (A/B or when VRAM is tight).
    """
    forced = os.environ.get("H3_DIRECTOR_GRADE_DEVICE", "").strip().lower()
    if forced in {"cpu", "off", "0"}:
        return torch.device("cpu")
    try:
        if torch.cuda.is_available():
            return torch.device("cuda")
    except Exception:
        pass
    return torch.device("cpu")


def _blur_frames(frames: torch.Tensor, kernel: int,
                 device: torch.device | None = None) -> torch.Tensor:
    """Box blur ``[T, C, H, W]`` (reflect pad), float32 [0,1] in/out."""
    k = int(kernel)
    x = frames_as(frames, torch.float32)
    if device is not None:
        x = x.to(device=device)
    if k < 3:
        return x
    if k % 2 == 0:
        k += 1
    pad = k // 2
    x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    return F.avg_pool2d(x, kernel_size=k, stride=1)


def _blur_frame(frame: torch.Tensor, kernel: int,
                device: torch.device | None = None) -> torch.Tensor:
    return _blur_frames(frame.unsqueeze(0), kernel, device)[0]


def _lowfreq_appearance_pull(src: torch.Tensor, guide: torch.Tensor, *,
                             weight: float, blur: int) -> torch.Tensor:
    """Keep src detail, absorb guide's low-frequency grade (no ghosting)."""
    w = float(weight)
    if w <= 0:
        return src
    src_dtype = src.dtype
    src_f = frames_as(src, torch.float32)
    g = frames_as(guide, torch.float32)
    if tuple(g.shape[-2:]) != tuple(src_f.shape[-2:]):
        g = _fit_canvas(g, int(src_f.shape[-2]), int(src_f.shape[-1]))
    out = src_f + w * (_blur_frame(g, blur) - _blur_frame(src_f, blur))
    return frames_as(out.clamp(0.0, 1.0), src_dtype)


def _lowfreq_appearance_pull_batched(body: torch.Tensor, guide: torch.Tensor,
                                     weights: list, blur: int,
                                     device: torch.device | None = None) -> torch.Tensor:
    """Batched form: ``guide`` is one frame, the per-frame blurs run in one call.

    Same arithmetic as the per-frame path; ``device`` is where the float32
    windows are computed (the director's ``_grade_pull_batched``).
    """
    cnt = len(weights)
    device = device if device is not None else body.device
    src = body[:cnt]
    g = guide
    if tuple(g.shape[-2:]) != tuple(src.shape[-2:]):
        g = _fit_canvas(g, int(src.shape[-2]), int(src.shape[-1]))
    b_guide = _blur_frame(g, blur, device)
    b_src = _blur_frames(src, blur, device)
    s = frames_as(src, torch.float32).to(device=device)
    w = torch.tensor(weights, device=device, dtype=torch.float32).view(-1, 1, 1, 1)
    res = (s + w * (b_guide.unsqueeze(0) - b_src)).clamp_(0.0, 1.0)
    out = body.clone()
    out[:cnt] = frames_as(res, body.dtype).to(device=body.device)
    return out


def match_export_opening_grade(body: torch.Tensor, guide: torch.Tensor, *,
                               frames: int = CONTINUITY_EXPORT_GRADE_FRAMES,
                               weight0: float = CONTINUITY_EXPORT_GRADE_WEIGHT,
                               blur: int = CONTINUITY_EXPORT_GRADE_BLUR) -> torch.Tensor:
    """Pull the opening frames' low-frequency luma+chroma toward ``guide[-1]``."""
    if (body is None or guide is None or int(body.shape[0]) < 1
            or int(guide.shape[0]) < 1 or int(frames) < 1
            or float(weight0) <= 0 or int(blur) < 3):
        return body
    n = min(int(frames), int(body.shape[0]))
    last = guide[-1]
    weights: list = []
    for i in range(n):
        w = float(weight0) * (1.0 - float(i) / float(n))
        if w <= 1e-4:
            break
        weights.append(w)
    if not weights:
        return body
    out = body.clone()
    device = _grade_device()
    try:
        out = _lowfreq_appearance_pull_batched(out, last, weights, int(blur), device)
    except Exception as exc:  # no CUDA / OOM / driver surprise
        log.warning("seam opening grade fell back to CPU (%s: %s)",
                    type(exc).__name__, exc)
        for i, w in enumerate(weights):
            out[i] = _lowfreq_appearance_pull(out[i], last, weight=w, blur=int(blur))
    log.info("seam opening grade %df weight=%.2f blur=%d device=%s",
             n, float(weight0), int(blur), device)
    return out


def _soften_body0_toward_prev(body: torch.Tensor, guide: torch.Tensor, *,
                              weight0: float = CONTINUITY_BODY0_SEAM_WEIGHT,
                              weight1: float = CONTINUITY_BODY1_SEAM_WEIGHT
                              ) -> torch.Tensor:
    if (body is None or guide is None or int(body.shape[0]) <= 0
            or int(guide.shape[0]) <= 0 or (weight0 <= 0 and weight1 <= 0)):
        return body
    last = guide[-1]
    if last.dim() == 4:
        last = last[0]
    if tuple(last.shape[-2:]) != tuple(body.shape[-2:]):
        last = _fit_canvas(last, int(body.shape[-2]), int(body.shape[-1]))
    cut = _frame_mad(last, body[0])
    boost = 1.0 + max(0.0, min(0.25, (cut - 10.0) / 16.0))
    w0 = min(0.10, float(weight0) * boost)
    w1 = min(0.05, float(weight1) * boost)
    out = body.clone()
    last_f = last.float()
    if w0 > 0:
        out[0] = frames_as((out[0].float() * (1.0 - w0) + last_f * w0).clamp(0.0, 1.0),
                           out.dtype)
    if w1 > 0 and int(out.shape[0]) > 1:
        out[1] = frames_as((out[1].float() * (1.0 - w1) + last_f * w1).clamp(0.0, 1.0),
                           out.dtype)
    log.info("seam opening ease w=%.2f/%.2f (cutMAD=%.1f boost=%.2f)",
             w0, w1, cut, boost)
    return out


_LUMA_COEFFS = torch.tensor([0.299, 0.587, 0.114]).view(3, 1, 1)


def _y_mean(frame: torch.Tensor) -> float:
    return float((frames_as(frame[:3], torch.float32) * _LUMA_COEFFS).sum(dim=0).mean().item())


def _additive_opening_luma(body: torch.Tensor, guide: torch.Tensor, *,
                           blend_frames: int = CONTINUITY_SEAM_ADD_LUMA_FRAMES,
                           max_delta: float = CONTINUITY_SEAM_ADD_LUMA_MAX
                           ) -> torch.Tensor:
    """Ease mean luma from ``guide[-1]`` to ``body[n]`` with one RGB delta.

    Director ``_additive_opening_luma``: an additive shift keeps local contrast
    (unlike a gain), and it fires when the seam disagrees *or* the opening pops.
    """
    if (body is None or guide is None or int(body.shape[0]) < 3
            or int(guide.shape[0]) <= 0 or int(blend_frames) < 2 or max_delta <= 0):
        return body
    n = min(int(blend_frames), int(body.shape[0]) - 1)
    if n < 2:
        return body
    last = guide[-1]
    if tuple(last.shape[-2:]) != tuple(body.shape[-2:]):
        last = _fit_canvas(last, int(body.shape[-2]), int(body.shape[-1]))
    y_start = _y_mean(last)
    y0 = _y_mean(body[0])
    y1 = _y_mean(body[min(1, n)])
    y2 = _y_mean(body[min(2, n)])
    y_end = _y_mean(body[n])
    seam_gap = abs(y0 - y_start)
    open_spike = abs(y1 - y0) + abs(y2 - y1)
    spike = float(CONTINUITY_OPENING_EXPOSURE_SPIKE)
    if seam_gap < spike and open_spike < spike and abs(y_end - y_start) < spike:
        return body
    out = body.clone()
    for i in range(n):
        t = float(i) / float(n)
        target = y_start * (1.0 - t) + y_end * t
        cur = _y_mean(out[i])
        delta = max(-float(max_delta), min(float(max_delta), target - cur))
        if abs(delta) < 1e-5:
            continue
        out[i] = frames_as((frames_as(out[i], torch.float32) + delta).clamp(0.0, 1.0),
                           body.dtype)
    log.info("seam additive opening luma %df (gap=%.3f spike=%.3f %.3f->%.3f cap +-%.3f)",
             n, seam_gap, open_spike, y_start, y_end, max_delta)
    return out


def _unfreeze_held_tail(left: torch.Tensor, *,
                        max_frames: int = CONTINUITY_HOLD_MAX_FRAMES,
                        hold_mad: float = CONTINUITY_HOLD_MAD) -> torch.Tensor:
    if left is None or int(left.shape[0]) < 3 or int(max_frames) <= 0:
        return left
    hold_n = 0
    limit = min(int(max_frames), int(left.shape[0]) - 1)
    for i in range(1, limit + 1):
        if _frame_mad(left[-i], left[-(i + 1)]) <= hold_mad:
            hold_n = i
            break
    if hold_n <= 0:
        return left
    out = left.clone()
    anchor = out[-(hold_n + 1)].float()
    end = out[-1].float()
    if _frame_mad(anchor, end) <= hold_mad:
        return left
    for j in range(hold_n):
        t = float(j + 1) / float(hold_n + 1)
        idx = -(hold_n - j)
        out[idx] = frames_as((anchor * (1.0 - t) + end * t).clamp(0.0, 1.0), out.dtype)
    return out


def _micro_seam_bridge(left: torch.Tensor, right: torch.Tensor, *,
                       mad_threshold: float = CONTINUITY_MICRO_SEAM_MAD,
                       weight: float = CONTINUITY_MICRO_SEAM_WEIGHT,
                       second_weight: float = CONTINUITY_MICRO_SEAM_SECOND_WEIGHT,
                       third_weight: float = CONTINUITY_MICRO_SEAM_THIRD_WEIGHT
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    if (left is None or right is None or int(left.shape[0]) <= 0
            or int(right.shape[0]) <= 0 or weight <= 0):
        return left, right
    a, b = left[-1], right[0]
    if b.dim() == 4:
        b = b[0]
    if a.dim() == 4:
        a = a[0]
    if tuple(a.shape[-2:]) != tuple(b.shape[-2:]):
        b = _fit_canvas(b, int(left.shape[-2]), int(left.shape[-1]))
    seam_mad = _frame_mad(a, b)
    if seam_mad < mad_threshold:
        return left, right
    span = max(1.0, float(CONTINUITY_MICRO_SEAM_MAD_SPAN))
    t = max(0.0, min(1.0, (seam_mad - mad_threshold) / span))
    w0 = float(weight) + (float(CONTINUITY_MICRO_SEAM_WEIGHT_MAX) - float(weight)) * t
    w1 = w0 * float(second_weight) if 0 < float(second_weight) < 1.0 else float(second_weight)
    w2 = float(third_weight)
    if 0 < w2 < 1.0:
        w2 = w0 * w2
    out_l = left.clone()
    out_r = right.clone()
    a_f, b_f = a.float(), b.float()
    for k, wk in enumerate((w0, w1, w2)):
        if wk <= 0:
            continue
        if int(out_l.shape[0]) > k:
            out_l[-(k + 1)] = frames_as(
                (out_l[-(k + 1)].float() * (1.0 - wk) + b_f * wk).clamp(0.0, 1.0), out_l.dtype)
        if int(out_r.shape[0]) > k:
            out_r[k] = frames_as(
                (out_r[k].float() * (1.0 - wk) + a_f * wk).clamp(0.0, 1.0), out_r.dtype)
    return out_l, out_r


def _hold_pop_weight(jump: float, *, base: float, jump_mad: float) -> float:
    span = 10.0
    t = max(0.0, min(1.0, (float(jump) - float(jump_mad)) / span))
    w_max = float(CONTINUITY_HOLD_POP_BRIDGE_WEIGHT_MAX)
    return float(base) + (w_max - float(base)) * t


def _find_hold_pop_jump(frames: torch.Tensor, *, hold_start: int, hold_end: int,
                        jump_mad: float, lookahead: int) -> tuple[int, float] | None:
    n = int(frames.shape[0])
    last = min(hold_end + max(0, int(lookahead)), n - 2)
    for k in range(hold_end, last + 1):
        jump = _frame_mad(frames[k], frames[k + 1])
        if jump >= jump_mad:
            return k, jump
    return None


def _apply_hold_pop_rewrite(out: torch.Tensor, *, jump_at: int, jump: float,
                            bridge_weight: float, jump_mad: float) -> float:
    w = _hold_pop_weight(jump, base=bridge_weight, jump_mad=jump_mad)
    target = out[jump_at + 1]
    t = 0.70 * w
    if CONTINUITY_HOLD_POP_LOWFREQ:
        out[jump_at] = _lowfreq_appearance_pull(
            out[jump_at], target, weight=t, blur=int(CONTINUITY_HOLD_POP_BLUR))
    else:
        out[jump_at] = frames_as(
            (out[jump_at].float() * (1.0 - t) + target.float() * t).clamp(0.0, 1.0), out.dtype)
    return w


def _break_hold_pop_window(frames: torch.Tensor, *,
                           scan: int = CONTINUITY_HOLD_POP_SCAN,
                           hold_mad: float = CONTINUITY_HOLD_MAD,
                           jump_mad: float = CONTINUITY_HOLD_POP_JUMP_MAD,
                           bridge_weight: float = CONTINUITY_HOLD_POP_BRIDGE_WEIGHT,
                           lookahead: int = CONTINUITY_HOLD_POP_LOOKAHEAD,
                           from_end: bool = False) -> torch.Tensor:
    if (frames is None or int(frames.shape[0]) < 4 or int(scan) < 3
            or bridge_weight <= 0):
        return frames
    n = int(frames.shape[0])
    limit = min(int(scan), n - 2)
    if limit < 1:
        return frames

    def _scan_forward(src: torch.Tensor, start: int, end: int) -> torch.Tensor:
        out = src
        touched = False
        i = start
        while i < end:
            if _frame_mad(out[i], out[i + 1]) > hold_mad:
                i += 1
                continue
            j = i
            while (j + 1 < n - 1 and j - i < 3
                   and _frame_mad(out[j], out[j + 1]) <= hold_mad):
                j += 1
            found = _find_hold_pop_jump(out, hold_start=i, hold_end=j,
                                        jump_mad=jump_mad, lookahead=lookahead)
            if found is None:
                i = j + 1
                continue
            jump_at, jump = found
            if not touched:
                out = src.clone()
                touched = True
            _apply_hold_pop_rewrite(out, jump_at=jump_at, jump=jump,
                                    bridge_weight=bridge_weight, jump_mad=jump_mad)
            i = jump_at + 1
        return out

    if from_end:
        start = max(0, n - 1 - limit)
        best = None
        i = start
        while i < n - 2:
            if _frame_mad(frames[i], frames[i + 1]) > hold_mad:
                i += 1
                continue
            j = i
            while (j + 1 < n - 1 and j - i < 3
                   and _frame_mad(frames[j], frames[j + 1]) <= hold_mad):
                j += 1
            found = _find_hold_pop_jump(frames, hold_start=i, hold_end=j,
                                        jump_mad=jump_mad, lookahead=lookahead)
            if found is not None:
                best = found
            i = j + 1
        if best is None:
            return frames
        out = frames.clone()
        _apply_hold_pop_rewrite(out, jump_at=best[0], jump=best[1],
                                bridge_weight=bridge_weight, jump_mad=jump_mad)
        return out
    return _scan_forward(frames, 0, limit)


def _ease_opening_spikes(frames: torch.Tensor, *,
                         scan: int = CONTINUITY_SPIKE_SCAN,
                         prev_mad: float = CONTINUITY_SPIKE_PREV_MAD,
                         jump_mad: float = CONTINUITY_SPIKE_JUMP_MAD,
                         weight: float = CONTINUITY_SPIKE_WEIGHT,
                         land_weight: float = CONTINUITY_SPIKE_LAND_WEIGHT
                         ) -> torch.Tensor:
    if (frames is None or int(frames.shape[0]) < 3 or int(scan) < 1 or weight <= 0):
        return frames
    n = int(frames.shape[0])
    limit = min(int(scan), n - 2)
    out = frames
    touched = False
    for i in range(limit):
        m0 = _frame_mad(out[i], out[i + 1])
        m1 = _frame_mad(out[i + 1], out[i + 2])
        if m0 > prev_mad or m1 < jump_mad:
            continue
        if m0 <= float(CONTINUITY_HOLD_MAD):
            continue
        if not touched:
            out = frames.clone()
            touched = True
        t = float(weight)
        out[i + 1] = frames_as(
            (out[i + 1].float() * (1.0 - t) + out[i + 2].float() * t).clamp(0.0, 1.0),
            out.dtype)
        lw = float(land_weight)
        if lw > 0:
            out[i + 2] = frames_as(
                (out[i + 2].float() * (1.0 - lw) + out[i + 1].float() * lw).clamp(0.0, 1.0),
                out.dtype)
    return out


def seam_window() -> int:
    """Frames per side a join may rewrite (director ``_seam_window``)."""
    return max(
        int(CONTINUITY_SEAM_ADD_LUMA_FRAMES),
        int(CONTINUITY_SPIKE_SCAN),
        int(CONTINUITY_HOLD_POP_SCAN),
        int(CONTINUITY_OPENING_LUMA_BLEND),
        int(CONTINUITY_OPENING_EXPOSURE_SMOOTH),
        int(CONTINUITY_SEAM_SOFTEN_FRAMES),
        int(CONTINUITY_TAIL_SOFTEN_FRAMES),
        int(CONTINUITY_TAIL_LUMA_BLEND),
        3,
    ) + 4


def pipeline(left: torch.Tensor, body: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One join's whole seam treatment.

    The director's per-export ``match_export_opening_grade`` (executor_core)
    followed by ``concat_continuous_chunks``'s ease / additive-luma / bridge
    steps.  ``left`` is the previous clip's tail window, ``body`` the incoming
    head window, both uint8 ``[T, C, H, W]``.  Returns the (possibly rewritten)
    windows; only the first ``seam_window()`` frames of each matter.
    """
    left = _unfreeze_held_tail(left)
    if CONTINUITY_HOLD_POP_ON_TAIL:
        left = _break_hold_pop_window(left, from_end=True)
    body = _break_hold_pop_window(body, from_end=False)
    if float(CONTINUITY_SPIKE_WEIGHT) > 0:
        body = _ease_opening_spikes(body)
    # director order: the export opening grade runs before the join, then the
    # concat's own unilateral ease and additive luma; no hard-cut skip
    # (``concat_continuous_chunks`` grades every continuity join)
    log.info("seam join MAD=%.1f (cutMAD diagnostic)", seam_cut_mad(left, body))
    body = match_export_opening_grade(body, left)
    body = _soften_body0_toward_prev(body, left)
    body = _additive_opening_luma(body, left)
    return _micro_seam_bridge(left, body)


# --------------------------------------------------------------- audio seam
def _flat_rms(waveform: torch.Tensor, start: int, stop: int) -> float:
    seg = waveform[..., max(0, start):max(0, stop)]
    if seg.numel() == 0:
        return 0.0
    return float(seg.float().pow(2).mean().sqrt().item())


def _ring_floor(waveform: torch.Tensor, start: int, threshold: float,
                total: int, frame: int, sample_rate: int) -> int:
    floor = threshold * SEAM_SNAP_FLOOR_RATIO
    cap = min(total - frame,
              start + int(round(SEAM_SNAP_TAIL_MS / 1000.0 * max(1, sample_rate))))
    best, best_level = start, _flat_rms(waveform, start, start + frame)
    pos = start
    while pos + frame <= cap:
        level = _flat_rms(waveform, pos, pos + frame)
        if level <= floor:
            return pos
        if level > threshold * 2.0:
            break
        if level < best_level:
            best, best_level = pos, level
        pos += frame
    return best


def snap_body_head(waveform: torch.Tensor, sample_rate: int) -> int:
    """Samples of discarded-window ring stuck to a body head, 0 when clean."""
    sr = max(1, int(sample_rate))
    total = int(waveform.shape[-1])
    frame = max(1, int(round(SEAM_SNAP_FRAME_MS / 1000.0 * sr)))
    if total < frame * 3:
        return 0
    ratio = min(0.9, max(0.01, SEAM_SNAP_RATIO))
    first = _flat_rms(waveform, 0, frame)
    if first <= SEAM_SNAP_MIN_LEVEL:
        return 0
    threshold = ratio * first
    limit = min(total - frame, int(round(SEAM_SNAP_MAX_MS / 1000.0 * sr)))
    span = max(1, int(round(SEAM_SNAP_ZERO_X_MS / 1000.0 * sr)))
    pos = frame
    step = max(1, frame // 2)
    while pos < limit:
        if _flat_rms(waveform, pos, pos + frame) <= threshold:
            probe = min(total, pos + frame * 4)
            if _flat_rms(waveform, pos, probe) > threshold * 3.0:
                return 0
            pick = _ring_floor(waveform, pos, threshold, total, frame, sr)
            lo, hi = max(0, pick - span), min(total, pick + span)
            seg = waveform[..., lo:hi].abs()
            if seg.numel() == 0:
                return pick
            if seg.ndim == 3:
                seg = seg.sum(dim=1)
            return max(1, lo + int(seg.reshape(-1, seg.shape[-1]).sum(dim=0).argmin()))
        pos += step
    return 0


def mute_body_head(waveform: torch.Tensor, drop: int) -> torch.Tensor:
    """Zero the ring at the head; length and timing stay untouched."""
    if drop <= 0 or drop >= int(waveform.shape[-1]):
        return waveform
    out = waveform.clone()
    out[..., :drop] = 0
    return out


def strip_head_leftover(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
    """Mute the discarded-window ring at a track's head, if one is there.

    The director runs this on every export's audio as the last choke point
    (``audio_export.strip_head_leftover``): a run that starts at segment 3 has no
    join in front of its head, so only this catches it.  Idempotent — an already
    muted (or clean) head detects nothing and comes back untouched.
    """
    if not isinstance(waveform, torch.Tensor) or waveform.ndim != 3 or waveform.numel() <= 0:
        return waveform
    drop = snap_body_head(waveform, int(sample_rate))
    if drop <= 0:
        return waveform
    return mute_body_head(waveform, drop)


def seam_fade_samples(sample_rate: int) -> tuple[int, int]:
    sr = max(1, int(sample_rate))
    return (max(1, int(round(sr * DEFAULT_SEAM_MS / 1000.0))),
            max(1, int(round(sr * DEFAULT_SEAM_OUT_MS / 1000.0))))


def stitch_audio_parts(parts: list[torch.Tensor], sample_rate: int) -> torch.Tensor:
    """Mute each body's head ring, then butt-splice with a few-ms de-click fade."""
    dtype, device = parts[0].dtype, parts[0].device
    parts = [p.to(device=device, dtype=dtype) if (p.dtype != dtype or p.device != device) else p
             for p in parts]
    if len(parts) < 2:
        return torch.cat(parts, dim=-1)
    cleaned = [parts[0]]
    for p in parts[1:]:
        drop = snap_body_head(p, int(sample_rate))
        cleaned.append(mute_body_head(p, drop) if drop > 0 else p)
    parts = cleaned
    shortest = min(int(p.shape[-1]) for p in parts)
    n_in, n_out = seam_fade_samples(int(sample_rate))
    n_in = min(n_in, max(1, shortest // 4))
    n_out = min(n_out, max(1, shortest // 8))
    if n_in <= 1 or n_out <= 1:
        return torch.cat(parts, dim=-1)
    fade_out = torch.linspace(1.0, 0.0, n_out, dtype=dtype, device=device)
    fade_in = torch.linspace(0.0, 1.0, n_in, dtype=dtype, device=device)
    out = parts[0]
    for incoming in parts[1:]:
        out = torch.cat([
            out[..., :-n_out],
            out[..., -n_out:] * fade_out,
            incoming[..., :n_in] * fade_in,
            incoming[..., n_in:],
        ], dim=-1)
    return out
