"""Piecewise / continuous export of a finished series, ported from the director.

Two modes (``director/cache_export.py::run_segment_export``):

* ``piecewise`` writes one mp4 per checked segment.  The segment clip the run
  produced **is** the output, so it is copied byte-for-byte — no re-decode, no
  re-encode, nothing the export could make differ from the render.  The one
  exception is a clip whose own audio still opens with the discarded-window ring:
  there the video stream is copied unchanged and only the head audio is replaced.
* ``continuous`` groups checked segments that sit next to each other on the
  timeline into runs (``continuous_export_runs``).  The join always reads the
  local segment mp4s: with continuity enabled ``media.concat_video`` decodes
  each clip and grades the two windows touching every join — and only encodes
  when a grade actually moves pixels, otherwise it splices the clips' packets
  the way the series deliverable now does; with continuity disabled no frame
  needs grading at all, so ``media.concat_stream_copy`` muxes the packets
  verbatim and only rebuilds the audio track.  A checked segment with no
  checked neighbour is exported on its own, so a sparse selection yields a mix.

``source`` selects the pass whose clips are exported.  h3svc keeps one clip per
segment — the final decode, which is the second-pass render when the series ran
an upscale — so exactly one of ``1st`` / ``2nd`` has clips; the other answers
with a per-segment skip reason instead of silently mixing passes.
"""

from __future__ import annotations

import logging
import shutil
import uuid
from pathlib import Path
from typing import Any, Iterable

from . import media, seam, slots
from .pipelines.generate import AUDIO_SAMPLE_RATE
from .pipelines.series import (
    _segment_dir,
    _segment_meta,
    segment_clip_names,
)

log = logging.getLogger(__name__)

EXPORT_SUBDIR = "exports"


def normalize_mode(mode: Any) -> str:
    text = str(mode or "piecewise").strip().lower()
    if text in ("", "piecewise", "standalone", "分段"):
        return "piecewise"
    if text in ("continuous", "stitch", "连续"):
        return "continuous"
    raise ValueError("`mode` must be 'piecewise' or 'continuous'")


def normalize_source(source: Any) -> str:
    text = str(source or "1st").strip().lower()
    if text in ("", "1st", "first", "一采"):
        return "1st"
    if text in ("2nd", "second", "二采"):
        return "2nd"
    raise ValueError("`source` must be '1st' or '2nd'")


def clips_source(params: dict[str, Any]) -> str:
    """Which pass the cached segment clips belong to.

    ``pair`` and ``direct`` both render the second pass; only ``off`` keeps the
    first-pass clips.  Treating ``direct`` as 1st made its exports report every
    segment as unrendered.
    """
    return "1st" if (params.get("second_stage") or "off") == "off" else "2nd"


def continuous_export_runs(indices: Iterable[int]) -> list[list[int]]:
    """Group sorted segment indices into runs of timeline-adjacent segments.

    ``[1, 2, 3, 7, 8]`` → ``[[1, 2, 3], [7, 8]]``.  A run of one is exported
    standalone; a longer run is stitched into one clip.
    """
    runs: list[list[int]] = []
    for idx in sorted({int(i) for i in indices}):
        if runs and idx == runs[-1][-1] + 1:
            runs[-1].append(idx)
        else:
            runs.append([idx])
    return runs


def _series_params(job: dict[str, Any]) -> dict[str, Any]:
    if job.get("kind") != "series":
        raise ValueError("only a series job can be exported segment by segment")
    params = job.get("params") or {}
    if not params.get("segments"):
        raise ValueError("job has no segments")
    return params


def _wanted(count: int, only: Any) -> list[int]:
    """Segment indices a probe/export answers for; ``None`` means all.

    Out-of-range entries are dropped, like the director's
    ``{int(i) for i in indices if int(i) in segments}``.
    """
    if only is None:
        return list(range(count))
    if isinstance(only, (int, str)):
        only = [only]
    keep: set[int] = set()
    for entry in only:
        if isinstance(entry, bool):
            continue
        try:
            value = int(entry)
        except (TypeError, ValueError):
            continue
        if 0 <= value < count:
            keep.add(value)
    return sorted(keep)


def _result_rows(job: dict[str, Any]) -> dict[int, dict[str, Any]]:
    rows = (job.get("result") or {}).get("segments") or []
    return {int(row["index"]): row for row in rows
            if isinstance(row, dict) and row.get("index") is not None}


def _segment_keys(job: dict[str, Any]) -> list[str]:
    meta = (job.get("result") or {}).get("meta") or {}
    return list((meta.get("cache") or {}).get("segments") or [])


def _names(row: dict[str, Any] | None, index: int) -> tuple[str, str]:
    mp4_name, wav_name = segment_clip_names(index)
    if row:
        mp4_name = row.get("file") or mp4_name
        wav_name = row.get("wav") or wav_name
    return mp4_name, wav_name


def _present(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _clip_frames(clip: Path, row: dict[str, Any] | None) -> int:
    if row and row.get("export_frames"):
        return int(row["export_frames"])
    try:
        return int(media.probe_video(clip).get("frames") or 0)
    except Exception:
        return 0


def _latent_paths(config, job: dict[str, Any], index: int) -> tuple[Path, Path] | None:
    keys = _segment_keys(job)
    if not 0 <= index < len(keys):
        return None
    root = _segment_dir(config, keys[index])
    return root / "base.pt", root / "final.pt"


def _has_second_pass(config, job: dict[str, Any], index: int) -> bool:
    keys = _segment_keys(job)
    if not 0 <= index < len(keys):
        return False
    meta = _segment_meta(config, keys[index])
    return bool(meta.get("upscale"))


def export_status(
    config,
    job: dict[str, Any],
    *,
    source: Any = None,
    only: Any = None,
) -> dict[str, Any]:
    """Per-segment export availability for the「分段导出」picker."""
    params = _series_params(job)
    available = clips_source(params)
    want = normalize_source(source or available)
    rows = _result_rows(job)
    count = len(params["segments"])
    job_dir = config.output_dir / job["id"]

    segments = []
    for index in _wanted(count, only):
        row = rows.get(index)
        mp4_name, wav_name = _names(row, index)
        clip = job_dir / mp4_name
        has_clip = _present(clip)
        clip_size = 0
        clip_mtime = 0.0
        if has_clip:
            try:
                st = clip.stat()
                clip_size = int(st.st_size)
                # epoch seconds, like the script stage's clipSize/clipMtime gate
                clip_mtime = round(st.st_mtime, 3)
            except OSError:
                has_clip = False
        latents = _latent_paths(config, job, index)
        has_latent = bool(latents and (_present(latents[0]) or _present(latents[1])))
        if want != available:
            reason = (f"no {want}-pass clips: this series kept the "
                      f"{available}-pass renders")
        elif not has_clip:
            reason = "no exportable cache"
        else:
            reason = None
        segments.append({
            "index": index,
            "hasClip": has_clip,
            "hasFrames": False,   # clips are the frame source; no tensor cache
            "hasLatent": has_latent,
            "frames": _clip_frames(clip, row) if has_clip else 0,
            "clipSize": clip_size,
            "clipMtime": clip_mtime,
            "exportable": reason is None,
            "stale": False,       # job files always belong to this job
            "reason": reason,
        })
    return {
        "job_id": job["id"],
        "kind": "series",
        "segments": segments,
        "exportable_count": sum(1 for row in segments if row["exportable"]),
        "source": want,
        "available_source": available,
        "partial": only is not None,
    }


def _job_slot_scope(job: dict[str, Any]) -> str | None:
    """The slot table this job used (recorded in its result meta), or ``None``."""
    result = job.get("result") or {}
    meta = result.get("meta") or {}
    block = meta.get("slots") or {}
    scope = block.get("scope")
    return str(scope) if isinstance(scope, str) and scope else None


def second_sample_status(
    config,
    job: dict[str, Any],
    *,
    only: Any = None,
) -> dict[str, Any]:
    """Per-segment「二次采样」availability: a pass-1 latent is the requirement.

    h3svc does not keep text encodings on disk (the TE runs per render), so
    ``hasTextCond`` reports False; the second pass rebuilds its conditioning
    from the timeline, which is why ``canSecondSample`` tracks the latent only.

    The latent may live under the segment's content key **or** in the job's
    positional slot table: 仅二采 (``second_stage='direct'``) falls back to the
    slot when a prompt edit moved the key, so a status that only looked at the
    key would promise less than the run can actually do.
    """
    params = _series_params(job)
    rows = _result_rows(job)
    count = len(params["segments"])
    continuity = params.get("continuity") or {}
    enabled = bool(continuity.get("enabled", True)) and count > 1
    scope = _job_slot_scope(job)

    def slot_present(stage: str, index: int) -> bool:
        if scope is None or config.cache_max_bytes <= 0:
            return False
        return slots.slot_paths(config, scope, stage, index)[0].is_file()

    out = []
    for index in _wanted(count, only):
        latents = _latent_paths(config, job, index)
        has_latent = bool(latents and _present(latents[0])) or slot_present(
            slots.STAGE_PASS1, index)
        has_final = ((bool(latents and _present(latents[1]))
                      and _has_second_pass(config, job, index))
                     or slot_present(slots.STAGE_PASS2, index))
        row = rows.get(index)
        pinned = bool(row.get("pinned")) if row else False
        out.append({
            "index": index,
            "hasLatent": has_latent,
            "hasTextCond": False,
            "hasSecondLatent": has_final,
            "canSecondSample": has_latent,
            "continuityFromPrev": bool(enabled and pinned),
        })
    return {
        "job_id": job["id"],
        "kind": "series",
        "segments": out,
        "sampleable_count": sum(1 for row in out if row["canSecondSample"]),
        "partial": only is not None,
    }


def run_export(
    config,
    job: dict[str, Any],
    *,
    indices: Any = None,
    mode: Any = "piecewise",
    source: Any = None,
) -> dict[str, Any]:
    """Execute one「分段导出」request; per-segment failures land in ``skipped``."""
    params = _series_params(job)
    normalized = normalize_mode(mode)
    available = clips_source(params)
    want = normalize_source(source or available)
    count = len(params["segments"])
    valid = _wanted(count, indices)

    job_dir = config.output_dir / job["id"]
    export_dir = job_dir / EXPORT_SUBDIR
    export_dir.mkdir(parents=True, exist_ok=True)
    rows = _result_rows(job)
    fps = float(params.get("fps") or 24)
    files: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    def _paths(index: int) -> tuple[Path, Path, dict[str, Any] | None]:
        row = rows.get(index)
        mp4_name, wav_name = _names(row, index)
        return job_dir / mp4_name, job_dir / wav_name, row

    def _standalone(index: int) -> None:
        clip, wav, row = _paths(index)
        if not _present(clip):
            skipped.append({"index": index, "reason": "no exportable cache"})
            return
        dest = export_dir / f"segment_export_seg_{index + 1:02d}_{uuid.uuid4().hex[:6]}.mp4"
        try:
            cleaned = None
            if _present(wav):
                wave, rate = media.read_wav(wav)
                if int(rate) != AUDIO_SAMPLE_RATE:
                    raise ValueError(f"{wav.name}: {rate} Hz, expected {AUDIO_SAMPLE_RATE}")
                cleaned = seam.strip_head_leftover(wave, AUDIO_SAMPLE_RATE)
            if cleaned is not None and cleaned is not wave:
                # pixels are the deliverable; only the ringed head is replaced
                media.replace_audio_track(clip, dest, cleaned, AUDIO_SAMPLE_RATE)
            else:
                shutil.copy2(clip, dest)
            files.append({
                "name": dest.name,
                "bytes": dest.stat().st_size,
                "content_type": "video/mp4",
                "segments": [index],
            })
        except Exception as exc:
            dest.unlink(missing_ok=True)
            log.warning("segment export #%d failed: %s", index + 1, exc, exc_info=True)
            skipped.append({"index": index, "reason": str(exc)})

    if want != available:
        for index in valid:
            skipped.append({"index": index, "reason": (
                f"no {want}-pass clips: this series kept the {available}-pass renders")})
        return {"files": files, "skipped": skipped,
                "export_dir": str(export_dir), "mode": normalized, "source": want}

    if normalized != "continuous":
        for index in valid:
            _standalone(index)
        return {"files": files, "skipped": skipped,
                "export_dir": str(export_dir), "mode": normalized, "source": want}

    stitchable = [index for index in valid if _present(_paths(index)[0])]
    for run in continuous_export_runs(stitchable):
        first, last = run[0], run[-1]
        if len(run) == 1:
            _standalone(first)
            continue
        clips, wavs = [], []
        for index in run:
            clip, wav, _row = _paths(index)
            clips.append(clip)
            wavs.append(wav)
        dest = (export_dir
                / f"segment_export_seg_{first + 1:02d}-{last + 1:02d}"
                  f"_{uuid.uuid4().hex[:6]}.mp4")
        try:
            if (params.get("continuity") or {}).get("enabled", True):
                # continuity joins grade the seam windows of the local clips
                info = media.concat_video(
                    clips, dest, wavs, fps=fps, sample_rate=AUDIO_SAMPLE_RATE, seam=True)
            else:
                # no seam treatment: splice the local clips at packet level
                info = media.concat_stream_copy(
                    clips, dest, wavs, fps=fps, sample_rate=AUDIO_SAMPLE_RATE)
        except Exception as exc:
            log.warning(
                "segment export: stitching #%d-%d failed (%s); falling back to "
                "standalone clips", first + 1, last + 1, exc, exc_info=True)
            dest.unlink(missing_ok=True)
            for index in run:
                _standalone(index)
            continue
        files.append({
            "name": dest.name,
            "bytes": dest.stat().st_size,
            "content_type": "video/mp4",
            "segments": list(run),
            "frames": int(info.get("frames") or 0),
        })

    for index in valid:
        if index not in stitchable:
            _standalone(index)
    return {"files": files, "skipped": skipped,
            "export_dir": str(export_dir), "mode": normalized, "source": want}
