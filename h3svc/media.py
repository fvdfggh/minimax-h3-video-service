"""Container output: 16-bit WAV sidecar and H.264/AAC MP4, matching the reference encode.

The director encoded clips with ffmpeg: libx264, CRF 18, ``veryfast``, yuv420p,
AAC 192k, RGB frames fed frame by frame. ``av`` ships with the ComfyUI Python
environment, so the standalone service does the same without an ffmpeg binary.
"""

from __future__ import annotations

import wave
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

VIDEO_CRF = 18
VIDEO_PRESET = "veryfast"
AUDIO_BITRATE = 192_000


def write_wav(path: str | Path, waveform: torch.Tensor, sample_rate: int) -> Path:
    """Write ``[B, C, T]`` in [-1, 1] as 16-bit PCM, like the director's cache."""
    w = waveform.detach().cpu().float()
    if w.ndim != 3 or w.numel() <= 0:
        raise ValueError(f"waveform must be [B, C, T], got {tuple(w.shape)}")
    samples = w[0].transpose(0, 1).contiguous()  # T, C
    pcm = (samples.clamp(-1.0, 1.0) * 32767.0).to(torch.int16).numpy()
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dest), "wb") as fh:
        fh.setnchannels(int(samples.shape[1]))
        fh.setsampwidth(2)
        fh.setframerate(int(sample_rate))
        fh.writeframes(pcm.tobytes())
    return dest


def _even(value: int) -> int:
    value = max(2, int(value))
    return value if value % 2 == 0 else value + 1


def _frame_u8(frame: torch.Tensor) -> np.ndarray:
    """``[3, H, W]`` float in [0, 1] -> ``[H, W, 3]`` uint8."""
    return frame.permute(1, 2, 0).contiguous().clamp_(0.0, 1.0).mul_(255.0).to(torch.uint8).numpy()


class Mp4Writer:
    """Stream RGB frames into one H.264 MP4; audio is muxed by :meth:`finish`.

    Same encoder settings as :func:`encode_mp4` (libx264 CRF 18 veryfast
    yuv420p, AAC 192k stereo), but frames arrive as they are decoded, so a
    series never has to hold every segment's pixels in memory at once.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        width: int,
        height: int,
        fps: float,
        sample_rate: int = 32000,
    ) -> None:
        import av

        self.width, self.height = int(width), int(height)
        self.fps = float(fps)
        self.sample_rate = int(sample_rate)
        self.pad_h = _even(self.height) - self.height
        self.pad_w = _even(self.width) - self.width
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.container = av.open(str(self.path), mode="w", format="mp4",
                                     options={"movflags": "+faststart"})
        except (TypeError, ValueError):
            self.container = av.open(str(self.path), mode="w", format="mp4")
        self.video = self.container.add_stream("libx264", rate=Fraction(round(self.fps * 1000), 1000))
        self.video.width = _even(self.width)
        self.video.height = _even(self.height)
        self.video.pix_fmt = "yuv420p"
        self.video.options = {"crf": str(VIDEO_CRF), "preset": VIDEO_PRESET}
        # the muxer fixes its header before the first packet, and a stream added
        # after that gets no time base; declare audio now, fill it in finish()
        self.audio = self.container.add_stream("aac", rate=self.sample_rate, layout="stereo")
        try:
            self.audio.bit_rate = AUDIO_BITRATE
        except Exception:  # the muxer may not expose a bitrate knob
            pass
        self.frames = 0
        self._done = False

    def write(self, frame: torch.Tensor) -> None:
        """Append one ``[C>=3, H, W]`` frame: float in [0, 1] or uint8 RGB."""
        import av

        if self._done:
            raise RuntimeError("Mp4Writer already finished")
        if frame.ndim != 3 or int(frame.shape[1]) != self.height or int(frame.shape[2]) != self.width:
            raise ValueError(
                f"frame must be [C,{self.height},{self.width}], got {tuple(frame.shape)}"
            )
        if frame.dtype == torch.uint8:
            image = frame[:3].permute(1, 2, 0).contiguous().numpy()
        else:
            image = _frame_u8(frame[:3])
        if self.pad_h or self.pad_w:
            padded = np.zeros((_even(self.height), _even(self.width), 3), dtype=np.uint8)
            padded[:self.height, :self.width] = image
            image = padded
        video_frame = av.VideoFrame.from_ndarray(image, format="rgb24").reformat(format="yuv420p")
        self.container.mux(self.video.encode(video_frame))
        self.frames += 1

    def write_batch(self, frames: torch.Tensor) -> int:
        """Append ``[1, C>=3, F, H, W]``; returns the number of frames written."""
        if frames.ndim != 5 or int(frames.shape[0]) != 1:
            raise ValueError(f"frames must be [1, C>=3, F, H, W], got {tuple(frames.shape)}")
        count = int(frames.shape[2])
        for index in range(count):
            self.write(frames[0, :3, index])
        return count

    def finish(self, waveform: torch.Tensor | None = None) -> dict[str, Any]:
        """Flush the video encoder, mux ``[1, C, L]`` audio and close the file."""
        import av

        if self._done:
            raise RuntimeError("Mp4Writer already finished")
        self.container.mux(self.video.encode(None))
        if waveform is not None and waveform.numel() > 0:
            samples = waveform.detach().cpu().float()[0].contiguous().numpy()
            frame = av.AudioFrame.from_ndarray(samples, format="fltp", layout="stereo")
            frame.sample_rate = self.sample_rate
            frame.pts = 0
            self.container.mux(self.audio.encode(frame))
            self.container.mux(self.audio.encode(None))
        self.container.close()
        self._done = True
        return {
            "name": self.path.name,
            "bytes": self.path.stat().st_size,
            "frames": self.frames,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
        }

    def abort(self) -> None:
        if not self._done:
            try:
                self.container.close()
            finally:
                self._done = True


def encode_mp4(
    path: str | Path,
    frames: torch.Tensor,
    waveform: torch.Tensor | None,
    *,
    fps: float,
    sample_rate: int,
) -> dict[str, Any]:
    """Encode ``[1, 3, F, H, W]`` pixels and optional ``[1, C, L]`` audio to MP4."""
    if frames.ndim != 5 or frames.shape[0] != 1 or frames.shape[1] < 3:
        raise ValueError(f"frames must be [1, C>=3, F, H, W], got {tuple(frames.shape)}")
    frame_count, height, width = int(frames.shape[2]), int(frames.shape[3]), int(frames.shape[4])
    if frame_count <= 0:
        raise ValueError("no frames to encode")
    writer = Mp4Writer(path, width=width, height=height, fps=fps, sample_rate=sample_rate)
    try:
        writer.write_batch(frames)
    except Exception:
        writer.abort()
        raise
    return writer.finish(waveform)


def read_wav(path: str | Path) -> tuple[torch.Tensor, int]:
    """Read a 16-bit PCM WAV sidecar back as ``[1, C, L]`` float in [-1, 1]."""
    src = Path(path)
    with wave.open(str(src), "rb") as fh:
        channels = int(fh.getnchannels())
        width = int(fh.getsampwidth())
        rate = int(fh.getframerate())
        raw = fh.readframes(fh.getnframes())
    if width != 2:
        raise ValueError(f"{src.name}: expected 16-bit PCM, got {width * 8}-bit")
    samples = np.frombuffer(raw, dtype="<i2")
    if channels <= 0 or samples.size % channels:
        raise ValueError(f"{src.name}: malformed PCM payload")
    pcm = samples.reshape(-1, channels).T.astype(np.float32) / 32768.0
    return torch.from_numpy(pcm).unsqueeze(0), rate


def _video_signature(stream: Any) -> dict[str, Any]:
    return {
        "codec": stream.codec_context.name,
        "width": int(stream.codec_context.width),
        "height": int(stream.codec_context.height),
        "time_base": stream.time_base,
        "fps": stream.average_rate,
        "frames": int(stream.frames or 0),
    }


def probe_video(path: str | Path) -> dict[str, Any]:
    """Container-level video facts without decoding a single frame."""
    import av

    with av.open(str(path)) as src:
        return _video_signature(src.streams.video[0])


def decode_clip(path: str | Path, trim: int = 0) -> torch.Tensor:
    """Decode a clip to ``[T, 3, H, W]`` uint8 RGB, dropping ``trim`` head frames.

    ``to_ndarray("rgb24")`` is pixel-exact for the 8-bit H.264 these clips carry
    (no float round trip), which is what the director's merge reads too.
    """
    import av

    frames: list[torch.Tensor] = []
    with av.open(str(path)) as src:
        stream = src.streams.video[0]
        for index, frame in enumerate(src.decode(stream)):
            if index < int(trim):
                continue
            rgb = frame.to_ndarray(format="rgb24")
            frames.append(torch.from_numpy(rgb).permute(2, 0, 1).contiguous())
    if not frames:
        raise ValueError(f"{Path(path).name}: no frames to join")
    return torch.stack(frames, dim=0)


def replace_audio_track(
    source: str | Path,
    dest: str | Path,
    waveform: torch.Tensor,
    sample_rate: int,
) -> Path:
    """Copy an MP4's video stream verbatim and swap in a new AAC track.

    The director's piecewise export does this when a cached clip still carries
    the discarded-window ring at its head: the pixels are already the deliverable,
    only the head audio has to be replaced (``replace_audio_track`` there).
    """
    import av

    src_path = Path(source)
    out_path = Path(dest)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mid = out_path.with_name(f".{out_path.stem}.tmp.mp4")
    src = av.open(str(src_path))
    out = av.open(str(mid), mode="w", format="mp4", options={"movflags": "+faststart"})
    try:
        video_in = src.streams.video[0]
        # streams must exist before the first packet: MP4 fixes its header there
        audio_out = out.add_stream("aac", rate=int(sample_rate), layout="stereo")
        try:
            audio_out.bit_rate = AUDIO_BITRATE
        except Exception:
            pass
        video_out = out.add_stream_from_template(video_in)
        for packet in src.demux(video_in):
            if packet.dts is None:
                continue
            packet.stream = video_out
            out.mux(packet)
        samples = waveform.detach().cpu().float()[0].contiguous().numpy()
        frame = av.AudioFrame.from_ndarray(samples, format="fltp", layout="stereo")
        frame.sample_rate = int(sample_rate)
        frame.pts = 0
        out.mux(audio_out.encode(frame))
        out.mux(audio_out.encode(None))
    except Exception:
        out.close()
        src.close()
        mid.unlink(missing_ok=True)
        raise
    src.close()
    out.close()
    return mid.replace(out_path)


def _fit_audio(waveform: torch.Tensor, frames: int, fps: float,
               sample_rate: int) -> torch.Tensor:
    """Pad/trim ``[1, C, L]`` to exactly ``frames`` worth of samples."""
    want = max(0, int(round(int(frames) / float(fps) * int(sample_rate))))
    have = int(waveform.shape[-1])
    if have == want:
        return waveform
    if have > want:
        return waveform[..., :want]
    pad = torch.zeros(*waveform.shape[:-1], want - have, dtype=waveform.dtype)
    return torch.cat([waveform, pad], dim=-1)


#: How many bytes of not-yet-written clip pixels a deferred join may hold before
#: it gives up on splicing and starts encoding.  Bodies are uint8, so this is
#: ~8 GiB of frames; a 19-segment 1376x768 run needs ~6.9 GiB and still fits.
JOIN_DEFER_MAX_BYTES = 8 << 30


class FrameJoiner:
    """Stream segment clips into one H.264 MP4, one clip at a time.

    ``add`` takes a clip's pixels (or decodes them), runs the join window through
    the seam pipeline against the tail held from the previous clip, and writes
    the result straight into the encoder; ``finish`` closes the video and
    butt-splices the per-segment audio.  Peak memory is one clip plus a seam
    window, and the encode runs while later segments are still being produced.

    With ``defer`` the encoder is not opened until a join actually rewrites
    pixels (a graded seam).  Every hard-cut join leaves its windows untouched,
    so the joined film is then exactly the clips back to back — ``finish``
    returns ``mode="splice"`` and the caller can mux the clips' packets instead
    of paying a second lossy encode.  Pixels wait in RAM meanwhile, capped by
    :data:`JOIN_DEFER_MAX_BYTES`; past the cap the joiner falls back to
    encoding from the frames it already holds (no extra decode).
    """

    def __init__(self, path: str | Path, *, fps: float, sample_rate: int,
                 seam: bool = True, defer: bool = False) -> None:
        from . import seam as seam_mod

        self._seam = seam_mod
        self.path = Path(path)
        # the joined film is not a published artifact until ``finish``: a job
        # still sampling must not offer a half-written clip to an export
        self._tmp = self.path.with_name(f".{self.path.stem}.join.mp4")
        self.fps = float(fps)
        self.sample_rate = int(sample_rate)
        self.window = seam_mod.seam_window() if seam else 0
        self.writer: Mp4Writer | None = None
        self.held_tail: torch.Tensor | None = None
        self.body_counts: list[int] = []
        self.trims: list[int] = []
        self.parts: list[Path] = []
        self.joined = 0
        self._defer = bool(defer)
        self._pending: list[torch.Tensor] = []
        self._pending_bytes = 0
        self._done = False

    def add(self, part: str | Path, trim: int = 0,
            body: torch.Tensor | None = None) -> int:
        part = Path(part)
        trim = int(trim)
        if body is None:
            body = decode_clip(part, trim)
        if body.ndim != 4 or int(body.shape[1]) not in (3, 4):
            raise ValueError(
                f"{part.name}: body must be [F,C,H,W] pixels, got {tuple(body.shape)}")
        count = int(body.shape[0])
        self.parts.append(part)
        self.body_counts.append(count)
        self.trims.append(trim)
        # the last ``head_len`` frames stay in memory as the next join's left
        head_len = min(self.window, count) if self.window else 0
        keep = count - head_len

        head: torch.Tensor | None = None
        fixed_left: torch.Tensor | None = None
        graded = False
        if head_len and self.held_tail is not None:
            left_in, head_in = self.held_tail, body[:head_len]
            fixed_left, fixed_head = self._seam.pipeline(
                left_in.clone(), head_in.clone())
            self.joined += 1
            head = fixed_head
            # a join only needs an encoder when it actually moves pixels
            graded = not (torch.equal(fixed_left, left_in)
                          and torch.equal(fixed_head, head_in))

        if self._defer and self.writer is None:
            if graded:
                # this join rewrites pixels: replay the held clips, then stream
                self._open(body, part)
                self._flush(fixed_left)
                fixed_left = None
            else:
                cost = int(body.numel() * body.element_size())
                if self._pending_bytes + cost <= JOIN_DEFER_MAX_BYTES:
                    # hard cut so far: the clips are the film, so hold them
                    self._pending.append(body)
                    self._pending_bytes += cost
                    self.held_tail = body[keep:].clone() if keep < count else None
                    return count
                # over budget: keep encoding the way the streaming path does
                self._open(body, part)
                self._flush()
                fixed_left = None

        writer = self._open(body, part)
        if fixed_left is not None:
            for frame in fixed_left:
                writer.write(frame)
        if head is None:
            for pos in range(keep):
                writer.write(body[pos])
            self.held_tail = body[keep:].clone() if keep < count else None
        else:
            upto = min(int(head.shape[0]), keep)
            for pos in range(upto):
                writer.write(head[pos])
            for pos in range(head_len, keep):
                writer.write(body[pos])
            if keep >= head_len:
                self.held_tail = body[keep:].clone() if keep < count else None
            else:
                self.held_tail = torch.cat([head[keep:], body[head_len:count]], dim=0)
        return count

    def _open(self, body: torch.Tensor, part: Path) -> Mp4Writer:
        writer = self.writer
        if writer is not None:
            if (int(body.shape[3]), int(body.shape[2])) != (writer.width, writer.height):
                raise ValueError(
                    f"{part.name}: {int(body.shape[3])}x{int(body.shape[2])} does not "
                    f"match the join canvas {writer.width}x{writer.height}")
            return writer
        self.writer = Mp4Writer(
            self._tmp, width=int(body.shape[3]), height=int(body.shape[2]),
            fps=self.fps, sample_rate=self.sample_rate)
        return self.writer

    def _flush(self, left: torch.Tensor | None = None) -> None:
        """Write the held clips into the encoder (deferred joins only).

        Every held clip is written in full except the last one, whose tail is
        the join's left window: ``left`` replaces it when the join graded its
        pixels, and is the same pixels when the budget forced an early start.
        """
        writer = self.writer
        if writer is None:
            raise RuntimeError("flush before the encoder exists")
        pending, self._pending = self._pending, []
        self._pending_bytes = 0
        for index, frames in enumerate(pending):
            last = index == len(pending) - 1
            head_len = min(self.window, int(frames.shape[0])) if self.window else 0
            stop = int(frames.shape[0]) - head_len if last and left is not None \
                else int(frames.shape[0])
            for pos in range(stop):
                writer.write(frames[pos])
        if left is not None:
            for frame in left:
                writer.write(frame)


    def finish(self, audio_parts: Sequence[str | Path] | None = None, *,
               wav_path: str | Path | None = None) -> dict[str, Any]:
        if self._done:
            raise RuntimeError("FrameJoiner already finished")
        writer = self.writer
        if writer is None:
            if not self._defer:
                raise ValueError("no frames to join")
            # no join rewrote a pixel: the clips' own packets are the film, and
            # the caller splices them (``concat_stream_copy``) instead of
            # paying a second lossy encode of identical frames
            self._pending.clear()
            self._pending_bytes = 0
            self._done = True
            return {
                "name": self.path.name,
                "mode": "splice",
                "parts": len(self.body_counts),
                "joins": self.joined,
                "trims": [int(t) for t in self.trims],
                "seg_frames": list(self.body_counts),
                "frames": int(sum(self.body_counts)),
                "audio_samples": 0,
            }
        if self.held_tail is not None:
            for frame in self.held_tail:
                writer.write(frame)
            self.held_tail = None
        if writer.frames != sum(self.body_counts):
            raise ValueError(
                f"join wrote {writer.frames} frames, segments hold {sum(self.body_counts)}")

        # audio: drop each part's trimmed head, fit it to the frames actually
        # written for that segment, then mute ring + butt-splice
        merged: torch.Tensor | None = None
        audio_paths = [Path(part) for part in (audio_parts or ())]
        # a sidecar missing for any part would desync the track: ship it silent
        if audio_paths and all(part.exists() for part in audio_paths):
            if len(audio_paths) != len(self.body_counts):
                raise ValueError("join: one audio part per video part")
            audio_parts_out: list[torch.Tensor] = []
            for index, audio_path in enumerate(audio_paths):
                wave, rate = read_wav(audio_path)
                if int(rate) != int(self.sample_rate):
                    raise ValueError(
                        f"{audio_path.name}: {rate} Hz, expected {self.sample_rate}")
                trim = self.trims[index]
                drop = int(round(trim / float(self.fps) * int(self.sample_rate)))
                if drop > 0:
                    wave = wave[..., drop:]
                audio_parts_out.append(
                    _fit_audio(wave, self.body_counts[index], self.fps,
                               self.sample_rate))
            merged = self._seam.stitch_audio_parts(audio_parts_out, int(self.sample_rate))
            # last choke point before the file, like the director's export:
            # a run that starts mid-timeline has no join in front of its head
            merged = self._seam.strip_head_leftover(merged, int(self.sample_rate))

        info = writer.finish(merged)
        if merged is not None and wav_path is not None:
            write_wav(wav_path, merged, int(self.sample_rate))
        self._tmp.replace(self.path)
        info["name"] = self.path.name
        info.update({
            "mode": "frames",
            "parts": len(self.body_counts),
            "joins": self.joined,
            "trims": [int(t) for t in self.trims],
            "seg_frames": list(self.body_counts),
            "audio_samples": int(merged.shape[-1]) if merged is not None else 0,
        })
        self._done = True
        return info

    def abort(self) -> None:
        if self.writer is not None and not self._done:
            self.writer.abort()
        self._tmp.unlink(missing_ok=True)
        self._done = True


def concat_video(
    parts: Sequence[str | Path],
    path: str | Path,
    audio_parts: Sequence[str | Path],
    *,
    trims: Sequence[int] | None = None,
    wav_path: str | Path | None = None,
    fps: float,
    sample_rate: int,
    seam: bool = True,
) -> dict[str, Any]:
    """Join per-segment MP4s the way the director does — on frames, not packets.

    Every clip is decoded to uint8 RGB, its replayed head dropped (``trims``),
    the join windows run through the seam pipeline
    (:mod:`h3svc.seam`), and the result is encoded once.  The merged buffer is
    never materialised: one segment is held at a time and only the join windows
    wait until the next segment arrives, so peak memory is one clip plus a few
    frames.  Per-segment audio is trimmed to the same frame counts, head-ring
    muted and butt-spliced with a de-click fade; the merged WAV is written to
    ``wav_path`` when given.

    The decode also feeds a *deferred* joiner: when every join is a hard cut and
    rewrites no pixel, nothing has been encoded by the time the last clip lands,
    and the film is muxed from the clips' own packets (:func:`concat_stream_copy`)
    instead of a second lossy generation of identical frames.

    The decode runs one clip ahead of the writer (the H.264 decode of clip i+1
    overlaps the seam pass and the encode of clip i); a series that publishes
    its clips one by one calls :class:`FrameJoiner` directly and skips even the
    first clip's decode from its own tail.
    """
    paths = [Path(part) for part in parts]
    audio_paths = [Path(part) for part in audio_parts]
    if not paths:
        raise ValueError("concat_video needs at least one segment")
    if len(audio_paths) != len(paths):
        raise ValueError("concat_video: one audio part per video part")
    trims = list(trims or [0] * len(paths))
    dest = Path(path)
    joiner = FrameJoiner(dest, fps=fps, sample_rate=sample_rate, seam=seam,
                         defer=True)
    from concurrent.futures import ThreadPoolExecutor

    try:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="join-decode") as decoder:
            pending = decoder.submit(decode_clip, paths[0],
                                     int(trims[0]) if trims else 0)
            for index, part in enumerate(paths):
                body = pending.result()
                if index + 1 < len(paths):
                    pending = decoder.submit(
                        decode_clip, paths[index + 1],
                        int(trims[index + 1]) if index + 1 < len(trims) else 0)
                joiner.add(part, int(trims[index]) if index < len(trims) else 0,
                           body=body)
        info = joiner.finish(audio_paths, wav_path=wav_path)
        if info.get("mode") == "splice":
            return concat_stream_copy(paths, dest, audio_paths,
                                      wav_path=wav_path, fps=fps,
                                      sample_rate=sample_rate)
        return info
    except Exception:
        joiner.abort()
        dest.unlink(missing_ok=True)
        if wav_path is not None:
            Path(wav_path).unlink(missing_ok=True)
        raise


def concat_stream_copy(
    parts: Sequence[str | Path],
    path: str | Path,
    audio_parts: Sequence[str | Path],
    *,
    wav_path: str | Path | None = None,
    fps: float,
    sample_rate: int,
) -> dict[str, Any]:
    """Join local MP4s by copying their video packets verbatim.

    This is the splice used when the joins need no seam grading: every segment
    clip is already the deliverable, so its H.264 access units are muxed into
    the output unchanged (no decode, no re-encode) with their timestamps shifted
    onto the joined timeline.  Audio is rebuilt from the WAV sidecars exactly
    like :func:`concat_video` (ring mute + de-click fade) and encoded once; the
    merged WAV is written to ``wav_path`` when given.
    """
    import av

    from . import seam as seam_mod

    paths = [Path(part) for part in parts]
    audio_paths = [Path(part) for part in audio_parts]
    if not paths:
        raise ValueError("concat_stream_copy needs at least one segment")
    if len(audio_paths) != len(paths):
        raise ValueError("concat_stream_copy: one audio part per video part")
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    mid = dest.with_name(f".{dest.stem}.tmp.mp4")
    out = av.open(str(mid), mode="w", format="mp4", options={"movflags": "+faststart"})
    counts: list[int] = []
    total = 0
    width = height = 0
    merged: torch.Tensor | None = None
    try:
        audio_out = out.add_stream("aac", rate=int(sample_rate), layout="stereo")
        try:
            audio_out.bit_rate = AUDIO_BITRATE
        except Exception:
            pass
        video_out = None
        out_tb = None
        offset = 0
        for part in paths:
            with av.open(str(part)) as src:
                streams = src.streams.video
                if not streams:
                    raise ValueError(f"{part.name}: no video stream")
                video_in = streams[0]
                codec_in = video_in.codec_context
                if video_out is None:
                    video_out = out.add_stream_from_template(video_in)
                    out_tb = video_out.time_base or video_in.time_base
                    codec_name = codec_in.name
                    width = int(codec_in.width)
                    height = int(codec_in.height)
                elif (codec_in.name != codec_name
                      or int(codec_in.width) != width
                      or int(codec_in.height) != height):
                    raise ValueError(
                        f"{part.name}: {codec_in.name} {codec_in.width}x{codec_in.height} "
                        f"does not match the join stream {codec_name} {width}x{height}")
                in_tb = video_in.time_base
                ratio = float(Fraction(in_tb) / Fraction(out_tb)) if in_tb and out_tb else 1.0
                packets = [packet for packet in src.demux(video_in)
                           if packet.dts is not None]
                if not packets:
                    raise ValueError(f"{part.name}: no video packets")
                if ratio != 1.0:
                    for packet in packets:
                        if packet.pts is not None:
                            packet.pts = int(round(packet.pts * ratio))
                        packet.dts = int(round(packet.dts * ratio))
                        if packet.duration is not None:
                            packet.duration = int(round(packet.duration * ratio))
                # align the part's first dts onto the joined timeline; B-frame
                # delay can make a clean clip start below zero
                shift = offset - min(packet.dts for packet in packets)
                for packet in packets:
                    packet.stream = video_out
                    packet.dts += shift
                    if packet.pts is not None:
                        packet.pts += shift
                    out.mux(packet)
                count = len(packets)
                counts.append(count)
                total += count
                offset += int(round((count / float(fps)) / float(out_tb)))
        if video_out is None:
            raise ValueError("no video packets to join")

        # audio: fit each part to the frames copied above, mute ring heads and
        # butt-splice with the de-click fade (the same track concat_video builds)
        if all(part.exists() for part in audio_paths):
            waves: list[torch.Tensor] = []
            for index, audio_path in enumerate(audio_paths):
                wave, rate = read_wav(audio_path)
                if int(rate) != int(sample_rate):
                    raise ValueError(f"{audio_path.name}: {rate} Hz, expected {sample_rate}")
                waves.append(_fit_audio(wave, counts[index], fps, sample_rate))
            merged = seam_mod.stitch_audio_parts(waves, int(sample_rate))
            # a run that starts mid-timeline has no join in front of its head
            merged = seam_mod.strip_head_leftover(merged, int(sample_rate))
        else:
            want = max(0, int(round(total / float(fps) * int(sample_rate))))
            merged = torch.zeros(1, 2, want, dtype=torch.float32)
        samples = merged[0].contiguous().numpy()
        frame = av.AudioFrame.from_ndarray(samples, format="fltp", layout="stereo")
        frame.sample_rate = int(sample_rate)
        frame.pts = 0
        out.mux(audio_out.encode(frame))
        out.mux(audio_out.encode(None))
    except Exception:
        out.close()
        mid.unlink(missing_ok=True)
        dest.unlink(missing_ok=True)
        if wav_path is not None:
            Path(wav_path).unlink(missing_ok=True)
        raise
    out.close()
    mid.replace(dest)
    if wav_path is not None:
        write_wav(wav_path, merged, int(sample_rate))
    return {
        "name": dest.name,
        "bytes": dest.stat().st_size,
        "mode": "stream_copy",
        "parts": len(paths),
        "joins": len(paths) - 1,
        "frames": total,
        "seg_frames": list(counts),
        "width": width,
        "height": height,
        "fps": float(fps),
        "audio_samples": int(merged.shape[-1]),
    }
