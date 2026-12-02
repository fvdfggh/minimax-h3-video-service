"""Run the standalone H3 DiT with block-wise CPU offload.

The 50-block int8 checkpoint is ~19 GB: more than one 16 GB card. Every block is
loaded once into pinned host memory, then streamed through the GPU one block at
a time. The next block uploads on a copy stream while the current one computes,
so peak VRAM is two blocks plus activations.

The non-block shell (patch projections, text conditioning, rope buffers, final
layer) is also host-resident: it is uploaded for the duration of one forward and
handed back right after, so an idle replica holds no DiT weights on the card.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import torch

from .checkpoint import CheckpointReader
from .dit import (FINAL_CHUNK_TOKENS, MLP_CHUNK_ROWS, PackedLayout,
                  pad_to_patch_size, set_activation_chunk)
from .dit_loader import build_dit, load_dit_weights
from .lora import LoraFile, merge_batch
from .offload import BlockStreamer, _STREAM_SLOTS, clear_cuda_last_error
from .tensor_index import CheckpointIndex, read_index
from .weights import get_module as _get_module

log = logging.getLogger(__name__)

#: Non-block modules that run on the card only while a forward is in flight.
#: The curve-form checkpoints have no embedder modules, so absent entries are
#: skipped by ``_shell_modules``.
SHELL_MODULES = ("video_patch_proj", "audio_patch_proj", "condition_proj",
                 "rope", "token_refiner", "final_layer",
                 "time_embedder", "r_time_embedder")

# ---- step budget: the director's per-forward resident solve ------------------
#
# The solve needs one number per forward: how many bytes the activations add on
# top of the shell and the on-card blocks. That number is derived from the
# tensor shapes the forward allocates, site by site, and validated against
# ``_dit_site_probe.json`` (see ``_activation_model_check.py``). Nothing here is
# fitted to a measurement.

_GIB = 1024 ** 3

#: ``H3SVC_MEM_TRACE=1`` records each forward's true free-memory minimum.
_MEM_TRACE = os.environ.get("H3SVC_MEM_TRACE") == "1"

# Network geometry: MiniMaxH3Model defaults (dit.py:709-731).
_HIDDEN = 5376
_INNER = 7168            # num_attention_heads * attention_head_dim
_FFN = 14336             # fc1 writes 2 * _FFN
_VIDEO_PATCH = 96        # latents_dim * 1 * 2 * 2
_AUDIO_PATCH = 32

_ROW_F32 = _HIDDEN * 4          # 21,504  fp32 residual row
_ROW_F16 = _HIDDEN * 2          # 10,752  fp16 packed row
_QKV_F16 = 3 * _INNER * 2       # 43,008  qkv_proj output row
_SOL_I8 = 3 * _INNER            # 21,504  int8 q/k/v row Sol keeps
_SOL_OUT_F16 = _INNER * 2       # 14,336  Sol output row
_FFN_F32 = _FFN * 4             # 57,344  [rows, F] fp32
_FFN_F16 = _FFN * 2             # 28,672  [rows, F] fp16
#: Rope table + the int8 scale rows: what is left of the measured 143,806 B/tok
#: block slope after the five named tensors above (0.31% of the site).
_ROPE_AND_SCALES = 446

#: Slack on top of the activation model (the director's ``DEFAULT_SAFETY_GB``,
#: raised from 0.6 GiB). Measured on the production two-pass layouts, the live
#: set at the peak runs up to ~1.1 GiB above the modelled sites: the embed stage
#: keeps its patch-projection inputs while block 0 requests its qkv buffer, and
#: whatever else the desktop holds on the card drifts. At 0.6 GiB the qkv ask
#: came up to 0.3 GiB short and only the allocator's own release-and-retry
#: bridged it (``memory allocation failed with OOM`` then success); at 1.0 it
#: was still 0.08 GiB short on the pass-1 layout. 1.5 GiB covers the measured
#: worst case and costs at most two resident blocks.
_STEP_SAFETY_GB = 1.5
#: Extra slack the Star7 chunked path keeps on top of ``_STEP_SAFETY_GB``.  The
#: 1.5 GiB above was calibrated on pass-1; a chunked forward at the long pass-2
#: layouts holds the *whole-sequence* fp16 q/k/v set (``_QKV_F16 * rows``) for
#: the entire attention block, and the fp32 residual the out_proj writes lands on
#: top of it.  Measured seg5 pass 2 (L=54,145, chunk 8192): at window 9 the 1.084
#: GiB residual came ~0.9 GiB short (3 allocator OOM-retries); at window 7 (an
#: extra 1.0 GiB) it was still ~157 MiB short once.  Each window step is one
#: 0.36 GiB block, so this lands the first solve on window 5 -- two blocks below
#: the window-7 layout -- giving the residual ~0.56 GiB of headroom.  It only
#: widens the budget when a chunk is actually in effect, so the unchunked
#: segments keep every block they could hold.
_CHUNK_SAFETY_GB = 1.5
#: A forward may add this many blocks over the previous one (director
#: ``STEP_RISE_STEP``); shrinking is immediate, including down to 0, which
#: streams every block through the two ring slabs at no extra cost.
_STEP_RISE_STEP = 2


def _gb(value: int) -> str:
    return f"{value / (1 << 30):.2f}GB"


def _attn_site(rows: int, chunk: int = 0) -> int:
    """One block's attention branch (dit.py:287-319, ``sol_sm75.run``).

    x fp32, the contiguous fp16 q/k/v set Sol is handed, the int8 q/k/v it
    keeps, its fp16 output, rope and scales, plus one chunk-sized projection
    output / out_proj input.  ``chunk=0`` is the unchunked graph, where that
    last term is another full-length qkv output.
    """
    c = rows if chunk <= 0 else min(rows, chunk)
    return (_ROW_F32 + _QKV_F16 + _SOL_I8 + _SOL_OUT_F16
            + _ROPE_AND_SCALES) * rows + _QKV_F16 * c


def _mlp_site(rows: int, chunk: int = 0) -> int:
    """One block's SwiGLU branch, piecewise at ``MLP_CHUNK_ROWS`` (dit.py:437-453).

    At or below the chunk size the three fp32 ``[rows, F]`` temporaries plus the
    fp16 fc2 input are sized by ``rows`` and no destination buffer exists. Above
    it they are pinned at the chunk size and the caller adds
    ``out = torch.empty(rows, H, fp32)``.
    """
    c = min(MLP_CHUNK_ROWS, chunk) if chunk > 0 else MLP_CHUNK_ROWS
    live = (_ROW_F32 + _ROW_F16) * rows          # x fp32, h fp16
    if rows <= c:
        return live + 3 * rows * _FFN_F32 + rows * _FFN_F16
    return (live + _ROW_F32 * rows
            + 3 * c * _FFN_F32 + c * _FFN_F16)


def _block_site(rows: int, *, first: bool, chunk: int = 0) -> int:
    site = max(_attn_site(rows, chunk), _mlp_site(rows, chunk))
    # block 0 upcasts the fp16 packed carrier while that carrier is still alive;
    # block i >= 1 already receives fp32.
    return site + (_ROW_F16 * rows if first else 0)


def _final_site(rows: int, video_rows: int, audio_rows: int) -> int:
    """Final layer (dit.py:554-584): the fp32 carrier plus the head tiling."""
    carrier = _ROW_F32 * rows
    out_f32 = video_rows * _VIDEO_PATCH * 4      # concatenated head output
    out_f16 = video_rows * _VIDEO_PATCH * 2      # its fp16 round-trip
    audio = audio_rows * (_AUDIO_PATCH * 4 + _AUDIO_PATCH * 2)
    if video_rows > FINAL_CHUNK_TOKENS:
        # three fp32 [4096, H] tiles live inside one head chunk
        return carrier + 3 * FINAL_CHUNK_TOKENS * _ROW_F32 + out_f32 + out_f16 + audio
    return carrier + 2 * video_rows * _ROW_F32 + out_f32 + out_f16 + audio


def _refiner_site(text_rows: int) -> int:
    """Token refiner chain (dit.py:487-509) at fp32 activations.

    ``RefinerBlock`` builds its MLP without ``fp16_exact``, so SwiGLU is the
    plain unchunked three-buffer form at any length, and every GEMM upcasts its
    fp16 weight to the fp32 activation dtype first. Take the larger of the two
    branches: the fc1 GEMM keeps the upcast weight; attention keeps the three
    contiguous q/k/v copies SDPA needs.
    """
    fc1_weight = 2 * _FFN * _HIDDEN * 4
    mlp = fc1_weight + (2 * _ROW_F32 + 2 * _FFN_F32 + _FFN_F32) * text_rows
    attn = (3 * _ROW_F32          # x, norm1 output, out_proj output
            + 3 * _INNER * 4      # qkv output
            + 2 * _INNER * 4      # q/k norm
            + 3 * _INNER * 4      # the contiguous q/k/v SDPA is handed
            + _INNER * 4) * text_rows   # out_proj input reshape
    return max(mlp, attn)


def _embed_site(rows: int, text_rows: int, video_rows: int, audio_rows: int,
                ctx_dim: int) -> int:
    """``_embed_and_pack`` (dit.py:805-857): packed carrier + text preprocessing.

    The patch projections are released before the carrier is filled, so only
    their fp32 inputs stay. The text side is either a bare fp32 copy (the tower
    already emits ``hidden_size``) or the two-block refiner chain.
    """
    text = _ROW_F32 * text_rows if ctx_dim == _HIDDEN else _refiner_site(text_rows)
    return (_ROW_F16 * rows
            + _VIDEO_PATCH * 4 * video_rows
            + _AUDIO_PATCH * 4 * audio_rows
            + text)


def activation_sites(layout: PackedLayout, ctx_dim: int, chunk: int = 0) -> dict[str, int]:
    """Per-site activation peak of one forward, in bytes.

    Each entry is the allocator high-water at that site minus the resident
    weights -- what the site adds on top of the shell and the streamed blocks.
    The sites run in sequence and release between them, so the forward's peak is
    their **maximum**, never their sum.
    """
    rows = int(layout.seq_len)
    text_rows = int(layout.signature[0])
    video_rows = audio_rows = 0
    target_video = target_audio = 0
    for a, b, kind in layout.segments:
        if kind in ("cond", "ref_img", "video"):
            video_rows += b - a
        elif kind in ("audio", "cond_audio", "ref_audio"):
            audio_rows += b - a
        if kind == "video":
            target_video = b - a
        elif kind == "audio":
            target_audio = b - a
    return {
        "embed": _embed_site(rows, text_rows, video_rows, audio_rows, ctx_dim),
        "block0": _block_site(rows, first=True, chunk=chunk),
        "block_i": _block_site(rows, first=False, chunk=chunk),
        "final": _final_site(rows, target_video, target_audio),
    }


def _single_site(rows: int, chunk: int = 0) -> int:
    """Largest tensor one block allocates in one piece, in bytes.

    The block site is the activation *high-water*, but a high-water says nothing
    about whether a single large tensor can find a contiguous hole: while the
    card still shows gigabytes free, a forward can die asking for one 1.9 GiB
    qkv/out_proj buffer if the pool is split into 371 MiB weight slabs. The
    solve therefore keeps this many bytes untouched, so any single allocation
    can always be served fresh from the driver.

    Unchunked, the fp16 qkv output is the largest (``rows * _QKV_F16``).  With
    Star7 chunks in place that transient is chunk-sized, and the largest piece
    becomes the fp32 residual block the out_proj writes (``_ROW_F32 * rows``),
    with the contiguous fp16 q/k/v set a third of the full qkv.
    """
    if chunk <= 0 or chunk >= rows:
        return rows * _QKV_F16
    return max(_ROW_F32 * rows, _SOL_OUT_F16 * rows, _QKV_F16 * min(rows, chunk))


class _FreeSampler:
    """Diagnostic: the minimum driver-free bytes seen during one forward.

    ``H3SVC_MEM_TRACE=1`` turns it on. The solve predicts a byte total per
    forward; this records what the card actually had, so a shortfall can be
    attributed to a specific layout instead of guessed at. On the lowest sample
    it also records the largest *live* allocations, which names the tensors the
    activation model does not know about.
    """

    def __init__(self, device: torch.device, interval: float = 0.05) -> None:
        self.device = device
        self.interval = interval
        self.min_free = 1 << 62
        self.min_free_alloc = 0
        self.min_free_reserved = 0
        self.samples = 0
        self.live: list[tuple[int, str]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                free = int(torch.cuda.mem_get_info(self.device)[0])
                alloc = int(torch.cuda.memory_allocated(self.device))
                resv = int(torch.cuda.memory_reserved(self.device))
            except Exception:
                return
            self.samples += 1
            if free < self.min_free:
                self.min_free = free
                self.min_free_alloc = alloc
                self.min_free_reserved = resv
                if free < 3 << 30 and not self.live:
                    try:
                        snap = torch.cuda.memory_snapshot()
                    except Exception:
                        snap = []
                    self.live = sorted(
                        ((int(b.get("size", 0)), str(b.get("state", "")))
                         for seg in snap for b in seg.get("blocks", [])
                         if str(b.get("state")) == "active_allocated"),
                        reverse=True)[:12]
            time.sleep(self.interval)

    def start(self) -> None:
        self._thread.start()

    def stop_and_log(self, owner: "OffloadDiT", window: int) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        if not self.samples:
            return
        predicted = getattr(owner, "_trace_need", None)
        head = (f"[memtrace] {owner.device} window={window} samples={self.samples} "
                f"最低空闲 {self.min_free / _GIB:.2f} GiB | 当时已分配 "
                f"{self.min_free_alloc / _GIB:.2f} GiB 保留 {self.min_free_reserved / _GIB:.2f} GiB")
        if predicted:
            seq_len, need_b, single_b, site = predicted
            head += (f" | 模型 L={seq_len} 激活 {need_b / _GIB:.2f}@{site} "
                     f"单块 {single_b / _GIB:.2f}")
        log.info(head)
        if self.live:
            log.info("[memtrace] 最低点存活的 ≥0 分配（字节/状态，前 12）：%s", self.live)


def pick_dtype(device: torch.device, prefer: torch.dtype | None = None) -> torch.dtype:
    """Compute dtype, mirroring the Star7 loader on this machine.

    ``_supports_fp16_fix`` selects fp16 for every sm7x part and bf16 for sm80+.
    fp16 only works with the overflow guards in ``dit.py`` (fp32 carrier,
    fp32 text preprocessing, 1/64 and 1/256 GEMM input scaling); the raw
    text states reach ~7.4e4 and do not fit fp16 on their own.
    """
    if prefer is not None:
        return prefer
    if device.type == "cuda":
        major = torch.cuda.get_device_capability(device)[0]
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32


class OffloadDiT:
    def __init__(
        self,
        plan: dict[str, Any],
        path: str | Path,
        *,
        dtype: torch.dtype | None = None,
        device: str | torch.device = "cuda:0",
        index: CheckpointIndex | None = None,
        cache_dir: str | Path | None = None,
        lora: list[tuple[str | Path, float]] | None = None,
        host_donor: "OffloadDiT | None" = None,
        merge_devices: (Sequence[str | torch.device]
                        | Callable[[], Sequence[str | torch.device]] | None) = None,
    ) -> None:
        self.path = Path(path)
        self.index = index or read_index(self.path, cache_dir=Path(cache_dir) if cache_dir else None)
        self.device = torch.device(device)
        self.dtype = pick_dtype(self.device, dtype)
        #: cards the LoRA merge may run on (first entry is the owner); the merge
        #: is PCIe-bound, so spreading blocks over this job's idle cards turns
        #: the 18 GB round trip into a 3-way pipeline.  Numerically inert: every
        #: weight is merged on exactly one card with the same math.
        self.merge_devices: list[torch.device] = []
        #: resolved at merge time: a donor is elected before its replicas reach
        #: ``acquire``, so the lane set is not known when the build is requested
        self._merge_supplier: Callable[[], Sequence[str | torch.device]] | None = None
        if merge_devices is not None:
            self.set_merge_devices(merge_devices)
        self._merge_local = threading.local()
        self._stats_lock = threading.Lock()
        self._reader_lock = threading.Lock()
        self.model = build_dit(plan, dtype=self.dtype)
        self.model.requires_grad_(False)
        self.shell_stats = load_dit_weights(
            self.model, self.path, dtype=self.dtype, device="cpu", block_range=(0, 0), index=self.index
        )
        # text preprocessing runs fp32 activations on fp16-stored weights: the
        # raw states reach ~7.4e4, so ``_embed_and_pack`` upcasts them before
        # condition_proj, exactly like ComfyUI's condition_proj wrapper.
        self.text_stats = {
            name: load_dit_weights(module, self.path, prefix=name, dtype=self.dtype,
                                   device="cpu", index=self.index)
            for name, module in (("condition_proj", self.model.condition_proj),
                                 ("token_refiner", self.model.token_refiner))
        }
        self.lora = [LoraFile(path, strength) for path, strength in (lora or ())]
        for entry in self.lora:
            log.info("LoRA %s strength=%.3f targets=%d", entry.path.name, entry.strength, len(entry))
        self.stats = {"host_blocks": 0, "shell_params": self.shell_stats["dense_params"],
                      "lora_files": len(self.lora), "lora_merged": 0,
                      "shell_uploads": 0}
        #: ``layout.signature -> window`` that already ran out of VRAM on this
        #: DiT. The solve measures a transient free value, so it can hand back the
        #: same over-budget window on the very next forward; without this memory
        #: the OOM replay would livelock (drop -> re-solve to the same -> OOM).
        #: Keyed by the packed signature, not by length: two layouts can share a
        #: length and need very different activation peaks.
        self._window_oom: dict[tuple, int] = {}
        #: activation chunk the solve picked for the forward in flight (0 = full)
        self._active_chunk = 0
        # host pointers restored when the shell leaves the card; captured before
        # any GPU move so replicas always re-point at the original storage
        self._shell_params: dict[torch.nn.Parameter, torch.Tensor] = {}
        self._shell_buffers: dict[torch.Tensor, torch.Tensor] = {}
        self._adaln_host: torch.Tensor | None = None
        self.streamer = BlockStreamer(self.device, self.model.blocks, self._load_block,
                                      stats=self.stats, finish=self._finish_block)
        self._reader: CheckpointReader | None = None
        #: blocks already read to pageable host memory by :meth:`prewarm_host`
        self._prewarmed: set[int] = set()
        #: blocks whose checkpoint weights are in the module *with* LoRA merged;
        #: a retry after a lane failure must never reload the raw weights
        self._prepared: set[int] = set()
        #: blocks a load/merge attempt touched (a started block cannot be
        #: replayed once its LoRA entries were popped, so it must fail loudly)
        self._started: set[int] = set()
        if host_donor is not None:
            self.adopt_blocks(host_donor)

    @property
    def interval_time_embedding(self) -> bool:
        """True for few-step students: the DiT embeds the step's endpoint too."""
        return bool(getattr(self.model, "interval_time_embedding", False))

    def adopt_blocks(self, donor: "OffloadDiT") -> int:
        """Point this shell at ``donor``'s host block tensors (replica mode)."""
        adopted = self.streamer.adopt_host(donor.streamer)
        log.info("adopted %d/%d DiT blocks from %s", adopted, len(self.model.blocks), donor.device)
        if adopted == len(self.model.blocks):
            # the donor already merged LoRA into the shared host tensors;
            # drop our copies so the rank matrices do not linger per replica
            for entry in self.lora:
                for name in [name for name in entry.entries if name.startswith("blocks.")]:
                    entry.entries.pop(name)
        return adopted

    def set_merge_devices(
        self,
        devices: (Sequence[str | torch.device]
                  | Callable[[], Sequence[str | torch.device]] | None),
    ) -> None:
        """Cards the block merge may spread over (first entry is the owner).

        A callable is resolved inside :meth:`preload_blocks` instead of here:
        the donor is elected before its replicas reach ``acquire``, so only at
        merge time are the parked waiters -- and thus their idle cards -- known.
        Fewer than two CUDA entrances keeps the sequential merge.
        """
        if callable(devices):
            self._merge_supplier = devices
            self.merge_devices = []
            return
        self._merge_supplier = None
        self.merge_devices = [torch.device(dev) for dev in (devices or [])]

    def _merge_lane_devices(self) -> list[torch.device]:
        """Resolve the merge lanes now and cache the answer.

        A supplier runs after the token_refiner merge, when every replica that
        waits for this build is parked on its event and its card is provably
        idle. A supplier that raises (or names nothing) just means "owner only".
        """
        supplier, self._merge_supplier = self._merge_supplier, None
        if supplier is not None:
            try:
                self.merge_devices = [torch.device(dev) for dev in (supplier() or [])]
            except Exception:
                log.exception("could not resolve the LoRA merge lanes on %s; "
                              "merging on the owner card", self.device)
                self.merge_devices = []
        return [dev for dev in self.merge_devices if dev.type == "cuda"]

    def _merge_device(self) -> torch.device:
        # merging is plain arithmetic; the merged result goes back to the host.
        # A lane thread overrides this with its own card.
        device = getattr(self._merge_local, "device", None)
        if device is not None:
            return device
        return self.device if self.device.type == "cuda" else torch.device("cpu")

    def _merge_lora(self, root: torch.nn.Module, prefix: str, *,
                    device: torch.device | None = None,
                    plan: list[tuple[LoraFile, list[str]]] | None = None) -> int:
        """Merge every LoRA entry under ``prefix`` into modules of ``root``.

        ``plan`` carries the entry/name lists precomputed by the caller: lane
        threads pop from the shared ``entries`` dicts concurrently, so nothing
        may iterate them once the lanes are running. A name already taken is
        skipped, which makes a block retry after a lane failure idempotent.
        """
        started = time.time()
        device = device or self._merge_device()
        if plan is None:
            plan = [(entry, entry.names_under(prefix)) for entry in self.lora]
        items = []
        for entry, names in plan:
            for name in names:
                if name not in entry.entries:
                    continue
                # the module lookup happens on one thread per block; the merge
                # itself then shuffles the whole block through one pipeline
                target = _get_module(root, name[len(prefix) + 1:])
                up, down, alpha = entry.take(name)
                items.append((target, up, down, alpha, entry.strength,
                              # ComfyUI's patch key — the int8 requant dither
                              # seed is CRC32 of it
                              f"diffusion_model.{name}.weight"))
        merged = merge_batch(items, device)
        with self._stats_lock:
            self.stats["lora_merge_s"] = round(
                self.stats.get("lora_merge_s", 0.0) + time.time() - started, 1)
        return merged

    def host_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for name, p in self.model.named_parameters() if name.startswith("blocks."))

    # ---- shell residency: on the card for one forward, then back to host ----

    def _shell_modules(self):
        return [getattr(self.model, name) for name in SHELL_MODULES
                if hasattr(self.model, name)]

    def capture_shell_host(self) -> None:
        modules = self._shell_modules()
        self._shell_params = {param: param.data for module in modules
                              for param in module.parameters()}
        self._shell_buffers = {buf: buf.data for module in modules
                               for buf in module.buffers()}
        table = getattr(self.model, "adaln_t_table", None)
        self._adaln_host = table if isinstance(table, torch.Tensor) else None

    @property
    def shell_resident(self) -> bool:
        first = next(iter(self._shell_params), None)
        return first is not None and first.device.type != "cpu"

    def shell_to_compute(self) -> None:
        """Upload the shell (int8 stays int8, scales and code tables stay fp32)."""
        for module in self._shell_modules():
            for name, param in module.named_parameters():
                host = param.data
                if host.device.type != "cpu":
                    continue
                if name.endswith("weight_scale"):
                    param.data = host.to(device=self.device, dtype=torch.float32,
                                         non_blocking=host.is_pinned())
                else:
                    param.data = host.to(self.device, non_blocking=host.is_pinned())
            for buf in module.buffers():
                if buf.device.type == "cpu":
                    buf.data = buf.data.to(self.device, non_blocking=buf.is_pinned())
        if self._adaln_host is not None:
            self.model.adaln_t_table = self._adaln_host.to(
                self.device, non_blocking=self._adaln_host.is_pinned())
        self.stats["shell_uploads"] += 1

    def shell_to_host(self) -> None:
        for param in self._shell_params:
            host = self._shell_params[param]
            if param.data is not host:
                param.data = host
        for buf in self._shell_buffers:
            host = self._shell_buffers[buf]
            if buf.data is not host:
                buf.data = host
        if self._adaln_host is not None:
            self.model.adaln_t_table = self._adaln_host

    @property
    def shell_bytes(self) -> int:
        total = sum(p.numel() * p.element_size() for p in self._shell_params)
        total += sum(b.numel() * b.element_size() for b in self._shell_buffers)
        if self._adaln_host is not None:
            total += self._adaln_host.numel() * self._adaln_host.element_size()
        return total

    def _pin_shell_host(self) -> None:
        """Page-lock the shell so each forward's upload stays off the CPU copy path."""
        if self.device.type != "cuda":
            return
        for table in (self._shell_params, self._shell_buffers):
            for tensor in list(table):
                host = table[tensor]
                if host.is_pinned():
                    continue
                try:
                    pinned = host.pin_memory()
                except RuntimeError:
                    # the shell still works pageable; uploads just stop overlapping.
                    # The failed page-lock latches an error on this thread, which
                    # would surface as a phantom OOM at the next kernel launch
                    # (measured: the segment's first continuation clone).
                    self.stats["pin_failures"] = self.stats.get("pin_failures", 0) + 1
                    latched = clear_cuda_last_error(self.device)
                    log.warning("pinning the DiT shell failed on %s (thread %r, "
                                "latched=%s); the shell uploads pageable",
                                self.device, threading.current_thread().name, latched)
                    return
                table[tensor] = pinned
                tensor.data = pinned
        if self._adaln_host is not None and not self._adaln_host.is_pinned():
            try:
                self._adaln_host = self._adaln_host.pin_memory()
                self.model.adaln_t_table = self._adaln_host
            except RuntimeError:
                self.stats["pin_failures"] = self.stats.get("pin_failures", 0) + 1
                clear_cuda_last_error(self.device)

    def _open_reader(self) -> CheckpointReader:
        """One mapping for every block: block loads never remap the 19GB file.

        The merge lanes open blocks concurrently, so the mapping is created
        once under a lock instead of racing two readers into existence.
        """
        reader = self._reader
        if reader is None:
            with self._reader_lock:
                if self._reader is None:
                    self._reader = CheckpointReader(self.path)
                reader = self._reader
        return reader

    def close_reader(self) -> None:
        with self._reader_lock:
            reader, self._reader = self._reader, None
        if reader is not None:
            reader.close()

    def _load_block(self, i: int, block: torch.nn.Module) -> None:
        if i in self._prepared:
            # weights (already LoRA-merged) are in the module; a retry only has
            # to re-pack the host buffer
            return
        self._started.add(i)
        if i in self._prewarmed:
            # already read pageable by ``prewarm_host``; the pin/flatten below
            # and the LoRA merge after it are all that stay on the build path
            self._prewarmed.discard(i)
        else:
            load_dit_weights(block, self.path, prefix=f"blocks.{i}", dtype=self.dtype, device="cpu",
                             index=self.index, reader=self._open_reader())

    def _finish_block(self, i: int, block: torch.nn.Module) -> None:
        """Merge the block's LoRA after it has been flattened into its pinned buffer.

        The streamer calls this while the block is still unpublished, so the
        merged rows land in pinned memory and no replica ever sees a half-merged
        block. The merge writes back through the parameter and waits for its own
        download, so the host buffer is whole when this returns.
        """
        if self.lora:
            plans = getattr(self._merge_local, "plans", None)
            merged = self._merge_lora(block, f"blocks.{i}",
                                      plan=plans.get(i) if plans is not None else None)
            if merged:
                with self._stats_lock:
                    self.stats["lora_merged"] += merged
        self._prepared.add(i)

    def prewarm_host(
        self,
        progress: Callable[[int, int], None] | None = None,
        should_cancel: Callable[[], None] | None = None,
    ) -> int:
        """Read every block into pageable host RAM: no card, no pin, no merge.

        The series runs this on a background thread while the prompt phase
        encodes on the text tower. It is the only part of the DiT load that
        touches disk, so moving it off the sampling build leaves just the GPU
        LoRA merge and the pageable->pinned flatten on the critical path. The
        read must stay pageable: pinning 18 GB beside the pinned 22.7 GB tower
        is what produced ``pin_failures: 1`` and the next run's CUDA OOM.
        """
        started = time.time()
        blocks = self.model.blocks
        read = 0
        try:
            for i in range(len(blocks)):
                if should_cancel is not None:
                    should_cancel()
                if i in self._prewarmed or self.streamer.loaded(i):
                    continue
                load_dit_weights(blocks[i], self.path, prefix=f"blocks.{i}",
                                 dtype=self.dtype, device="cpu", index=self.index,
                                 reader=self._open_reader())
                self._prewarmed.add(i)
                read += 1
                if progress is not None:
                    progress(i + 1, len(blocks))
        finally:
            self.close_reader()
        self.stats["prewarm_s"] = round(time.time() - started, 1)
        self.stats["prewarmed_blocks"] = len(self._prewarmed)
        if read:
            log.info("DiT prewarm: %d block(s) read to pageable host in %.1fs "
                     "(no card, no pin, no merge)", read, self.stats["prewarm_s"])
        return read

    def _preload_host_blocks(
        self,
        progress: Callable[[int, int], None] | None = None,
        lanes: Sequence[torch.device] | None = None,
    ) -> None:
        """Fill every block's pinned host buffer (and merge its LoRA in place).

        The merge is PCIe-bound (dequant -> add delta -> requantize round trip),
        so a job that already holds several idle cards spreads the blocks over
        them: one lane thread per card, round-robin, ``torch.cuda.set_device``
        per lane. Every block is merged on exactly one card with the same math,
        so the result is elementwise identical to the sequential path. A block
        whose lane failed (or was left half-filled) is retried on the owner.
        """
        blocks = self.model.blocks
        todo = [i for i in range(len(blocks)) if not self.streamer.loaded(i)]
        if lanes is None:
            lanes = self._merge_lane_devices()
        done = len(blocks) - len(todo)

        def run_sequential() -> None:
            nonlocal done
            for i in todo:
                self.streamer.ensure_host(i)
                done += 1
                if progress is not None:
                    progress(done, len(blocks))

        if not self.lora or len(lanes) < 2 or len(todo) < 2:
            run_sequential()
            return
        lanes = lanes[:len(todo)]
        # entry/name lists are frozen before any lane pops, so no thread ever
        # iterates an ``entries`` dict another lane is mutating
        plans = {i: [(entry, entry.names_under(f"blocks.{i}")) for entry in self.lora]
                 for i in todo}
        errors: list[BaseException] = []
        counter = threading.Lock()

        def lane(device: torch.device, keys: list[int]) -> None:
            nonlocal done
            torch.cuda.set_device(device)
            self._merge_local.device = device
            self._merge_local.plans = plans
            try:
                for i in keys:
                    self.streamer.ensure_host(i)
                    with counter:
                        done += 1
                        if progress is not None:
                            progress(done, len(blocks))
            except BaseException as exc:  # keep the other lanes reading
                with counter:
                    errors.append(exc)

        threads = [
            threading.Thread(target=lane, args=(device, todo[slot::len(lanes)]),
                             name=f"h3merge{device.index}", daemon=True)
            for slot, device in enumerate(lanes)
        ]
        started = time.time()
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        # a block a lane never touched can safely run on the owner; one that
        # was started but holds no merged weights cannot be replayed (its LoRA
        # entries are gone), so it must fail instead of silently loading raw
        broken = [i for i in todo if not self.streamer.loaded(i)]
        for i in [i for i in broken if i not in self._started or i in self._prepared]:
            self.streamer.ensure_host(i)
        broken = [i for i in broken if not self.streamer.loaded(i)]
        if errors or broken:
            raise RuntimeError(
                f"LoRA merge lane failed ({len(errors)} error(s), blocks {broken} "
                f"incomplete): {errors[0] if errors else 'unknown'!r}") from (
                    errors[0] if errors else None)
        log.info("LoRA merge lanes: %d block(s) over %s in %.1fs",
                 len(todo), [str(dev) for dev in lanes], time.time() - started)

    def preload_blocks(self, progress: Callable[[int, int], None] | None = None) -> None:
        """Read every block (and the shell) into host memory once.

        Nothing is placed on the card here: blocks stream in per forward and the
        shell is uploaded for the duration of one forward only.
        """
        blocks = self.model.blocks
        started = time.time()
        # resolve the lane set once: the block merge below must use exactly the
        # same cards, and the deferred supplier only answers once
        lanes = self._merge_lane_devices()
        if self.lora:
            # A LoRA trained on the 50-block checkpoint names blocks the pruned
            # student does not have. Those entries would be dropped silently
            # (a half-applied LoRA), so refuse the mismatch before any merge.
            stray = sorted({int(part) for entry in self.lora for name in entry.entries
                            if name.startswith("blocks.")
                            for part in (name.split(".")[1],)
                            if part.isdigit() and int(part) >= len(blocks)})
            if stray:
                raise ValueError(
                    f"LoRA targets DiT block(s) this checkpoint does not have "
                    f"(blocks 0..{len(blocks) - 1}): "
                    + ", ".join(str(index) for index in stray))
            # the owner card can be excluded from the lanes because another
            # phase is using it; any lane computes the same elementwise math
            merge_device = None if (not lanes or self.device in lanes) else lanes[0]
            merged = self._merge_lora(self.model.token_refiner, "token_refiner",
                                      device=merge_device)
            with self._stats_lock:
                self.stats["lora_merged"] += merged
        try:
            self._preload_host_blocks(progress, lanes)
        finally:
            # every block is host-resident now; drop the mapping and its handle
            self.close_reader()
        self.stats["host_blocks"] = self.streamer.host_count()
        self.stats["preload_s"] = round(time.time() - started, 1)
        if self.lora:
            log.info("LoRA merged %d weights in %.1fs%s",
                     self.stats["lora_merged"], self.stats.get("lora_merge_s", 0.0),
                     (f" (blocks read ahead in {self.stats['prewarm_s']:.1f}s)"
                      if self.stats.get("prewarmed_blocks") else ""))
            leftover = sum(len(entry) for entry in self.lora)
            if leftover:
                log.warning("LoRA entries left unmerged (no matching module): %d", leftover)
        # LoRA may have swapped conditions_proj/token_refiner parameters out, so
        # the host snapshot has to be taken after the merge, not at construction
        self.capture_shell_host()
        self._pin_shell_host()
        self.stats["shell_bytes"] = self.shell_bytes
        log.info("DiT shell: %s host-resident, uploaded per forward", _gb(self.shell_bytes))
        self._set_resident_window()

    def _set_resident_window(self) -> None:
        """Reset the window for a freshly loaded DiT: every forward solves its own.

        Loading happens before any forward, so there is no packed length to
        solve for yet; the first forward sizes the window. Starting at 0 costs
        nothing -- forward 1 streams all blocks regardless, and the window only
        pays off *between* forwards.
        """
        self.streamer.set_resident_window(0)
        self.stats["resident_window"] = 0

    def _layout(self, args: Sequence[Any], kwargs: dict[str, Any]
                ) -> tuple[PackedLayout, int] | None:
        """Packed layout of the forward about to run plus its text width.

        Mirrors ``MiniMaxH3Model.forward``'s layout selection (dit.py:891-898):
        pad the latents to the patch grid, then build (or reuse) the layout that
        defines ``seq_len``. The layout is written back into the caller's payload
        so the model's ``dict(payload or {})`` reuses this exact object instead
        of building a second one. The text width is returned alongside because
        the activation peak depends on it: a 5120-wide tower runs the refiner,
        a 5376-wide one does not.
        """
        try:
            video = args[0]
            audio = args[1]
            context = args[3]
            payload = args[4] if len(args) > 4 else kwargs.get("payload")
        except (IndexError, TypeError):
            return None
        if not (torch.is_tensor(video) and torch.is_tensor(audio) and torch.is_tensor(context)):
            return None
        if video.dim() != 5:
            return None
        patch = getattr(self.model, "patch_size", (1, 2, 2))
        padded = pad_to_patch_size(video, patch)
        latent_t, lat_h, lat_w = padded.shape[2], padded.shape[3], padded.shape[4]
        audio_t = int(audio.shape[-1])
        text_len = context.shape[0] if context.dim() == 2 else context.shape[1]
        # the tower width decides whether _embed_and_pack runs the refiner
        ctx_dim = int(context.shape[-1])
        signature = (text_len, latent_t, lat_h, lat_w, audio_t)
        if payload is not None and isinstance(payload, dict):
            layout = payload.get("layout")
            if layout is not None and layout.signature == signature:
                return layout, ctx_dim
            layout = PackedLayout(text_len, latent_t, lat_h, lat_w, audio_t,
                                  keyframes=payload.get("keyframes"),
                                  refs=payload.get("refs"))
            payload["layout"] = layout
            return layout, ctx_dim
        return PackedLayout(text_len, latent_t, lat_h, lat_w, audio_t), ctx_dim

    @property
    def _stream_extra(self) -> int:
        """Blocks the streamer holds on the card *beyond* the resident window.

        ``BlockStreamer`` rotates its streamed blocks through two fixed slabs
        (``_STREAM_SLOTS``) that stay allocated for the whole forward, so two is
        also the reserve between forwards no matter whether prefetch is on: with
        prefetch the two slabs hold ``{key, key+1}``, without it the second one
        is idle but still on the card. A solved total has to give those blocks
        back before it becomes a window, or the card runs over budget.
        """
        return _STREAM_SLOTS

    def _solve_window(self, layout: PackedLayout, ctx_dim: int) -> int:
        """Re-solve the resident window for one forward (director semantics).

        One forward needs, beyond the blocks already live: the shell, the
        activation peak, one contiguous hole for its largest single tensor, and
        a little slack. ``avail`` is what the card can still give, so the blocks
        that fit are ``(avail - need - single - slack) / block``. The window is
        ``old + fit``: a negative ``fit`` shrinks immediately, a positive one
        grows by at most ``_STEP_RISE_STEP`` per forward.

        The single-tensor hole is what the byte model alone misses. The site is
        a high-water, but a 1.96 GiB qkv output still has to land in one
        contiguous run while the pool is full of 371 MiB weight slabs -- measured
        p2 (L=48,924): the solve handed out 13 blocks on bytes alone, the second
        forward then died asking for 1.0 GiB with 2.5 GiB free and no hole that
        big. Reserving the largest tensor as untouched driver memory makes the
        allocation always servable.
        """
        if self.device.type != "cuda" or not self.streamer.host_count():
            return self.streamer.window
        block = self.streamer.block_bytes()
        seq_len = int(layout.seq_len)
        if block <= 0 or seq_len <= 0:
            return self.streamer.window
        # torch's cache is size-classed: after a forward it holds the evicted
        # 371 MiB weight blocks, and the forward's largest single allocation (the
        # int8 GEMM's fp32 output, one _ROW_F32 row block per token) cannot be
        # carved out of them.  Counting that cache as free makes the solve hand
        # back a window the card cannot honour -- measured 22 blocks, 464 MiB
        # request, 450 MiB free, OOM.  Hand the segments back first so ``free``
        # is real contiguous memory and the solved window is a true budget.
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        try:
            free_b = float(torch.cuda.mem_get_info(self.device)[0])
        except Exception:
            return self.streamer.window
        # the allocator cache is reclaimable, so it counts as free
        try:
            cached_b = max(0.0, float(torch.cuda.memory_reserved(self.device))
                           - float(torch.cuda.memory_allocated(self.device)))
        except Exception:
            cached_b = 0.0
        # The director measures with its shell resident; this runtime uploads
        # the shell per forward, so its bytes must come out of the same pool.
        shell_b = float(self.shell_bytes)
        # The streamed-block slabs are live for the whole forward. Before the
        # first one exists they are still part of ``free``, so reserve them here.
        reserve_b = max(0.0, self._stream_extra * block
                        - float(self.streamer.stream_resident_bytes))
        avail_b = free_b + cached_b - shell_b - reserve_b
        old = self.streamer.window
        # Star7 activation chunks trade transient size for launch count.  The
        # rule is: the window may never fall to 0/1 blocks while a smaller
        # chunk can hold at least two, and among those chunks the largest one
        # wins -- a full-sequence forward is the fastest when it fits.
        candidates = [0]
        for c in (8192, 4096, 2048, 1024, 512, 256):
            if 0 < c < seq_len:
                candidates.append(c)
        plans: dict[int, tuple] = {}
        chosen = None
        for c in candidates:
            sites = activation_sites(layout, ctx_dim, c)
            peak_site, need_b = max(sites.items(), key=lambda kv: kv[1])
            single_b = float(_single_site(seq_len, c))
            safety = _STEP_SAFETY_GB + (_CHUNK_SAFETY_GB if c else 0.0)
            room_b = avail_b - need_b - single_b - safety * _GIB
            fit = int(room_b // block)
            target = max(0, min(len(self.model.blocks), old + fit))
            plans[c] = (sites, peak_site, need_b, single_b, fit, target)
            if target >= 2:
                chosen = c
                break
        if chosen is None:
            chosen = candidates[-1]
        sites, peak_site, need_b, single_b, fit, target = plans[chosen]
        safety = _STEP_SAFETY_GB + (_CHUNK_SAFETY_GB if chosen else 0.0)
        self._active_chunk = chosen
        self._trace_need = (seq_len, need_b, single_b, peak_site)
        # ``avail_b`` is what the card can still give beyond the blocks already
        # live, so it must cover the activation peak, one contiguous hole for the
        # forward's largest single tensor, and the slack. ``fit`` is how many
        # more windows fit (negative = this many have to go).
        if avail_b <= 0:
            # Something outside this DiT owns the card (another replica's decode,
            # a stale allocation): no window is affordable, and keeping the old
            # one is what fails the forward.
            fit = -len(self.model.blocks)
        target = max(0, min(len(self.model.blocks), old + fit))
        # A window this same packed layout already OOM'd at is a hard cap: the
        # solve reads a transient free value, so left alone it would pick the
        # losing window again on the very next forward and livelock.
        oom_cap = self._window_oom.get(layout.signature)
        if oom_cap is not None:
            target = min(target, max(0, oom_cap - 1))
        if chosen is not None and target < 2:
            # Even the smallest chunk cannot buy two blocks here: the full-sequence
            # Sol working set (fp16 q/k/v + int8 + fp32 out, all at L) plus the
            # single-tensor hole and slack exceed the card.  Say so, do not pretend.
            log.warning("DiT window on %s: 分块 %d 仍只有 %d 块（L=%d 可用 %.2f GiB）；"
                        "全序列 Sol 工作集放不下两块窗口", self.device, chosen,
                        target, seq_len, avail_b / _GIB)
        why = ("L=%d ctx=%d ｜ 可用 %.2f GiB（驱动 %.2f + 缓存池 %.2f − shell %.2f"
               " − slab %.2f）"
               "｜ 激活 %.2f@%s（embed %.2f / blk0 %.2f / blk %.2f / final %.2f）"
               " + 单块 %.2f + 余量 %.2f ｜ 每块 %.2f GiB ｜ 分块 %s"
               "｜ 在卡 %d，%+d 块 → 窗口 %d") % (
            seq_len, ctx_dim, avail_b / _GIB, free_b / _GIB, cached_b / _GIB,
            shell_b / _GIB, reserve_b / _GIB,
            need_b / _GIB, peak_site,
            sites["embed"] / _GIB, sites["block0"] / _GIB,
            sites["block_i"] / _GIB, sites["final"] / _GIB,
            single_b / _GIB, safety, block / _GIB,
            str(chosen) if chosen else "整段",
            old, fit, target)
        if old <= 0:
            # First solve for this DiT: this *is* the load-time plan the director
            # makes in ``plan_resident``, so it lands on the solved value at once.
            # The rate limit below is for re-solves, where the previous window is
            # a real placement and a jump would mean a burst of uploads.
            self.streamer.set_resident_window(target)
            self.stats["resident_window"] = self.streamer.window
            log.info("DiT window on %s: 定窗 %d 块。%s",
                     self.device, self.streamer.window, why)
            return self.streamer.window
        if old > target:
            # A solve that cannot afford the floor retires the window to 0, it
            # does not keep the old placement: measured on the two-pass pass 2,
            # distrusting a "too small" solve kept 12 blocks while the budget
            # said 1, and the forward died asking for the 2.17 GiB qkv buffer.
            # A zero window streams every block through the two ring slabs, so
            # it costs no bytes beyond what a floor window would.
            self.streamer.set_resident_window(target)
            self.stats["resident_window"] = self.streamer.window
            log.warning("DiT window on %s: 收缩 %d → %d 块。%s",
                        self.device, old, self.streamer.window, why)
            return self.streamer.window
        if old < target:
            want = min(target, old + _STEP_RISE_STEP)
            self.streamer.set_resident_window(want)
            self.stats["resident_window"] = self.streamer.window
            if self.streamer.window > old:
                log.info("DiT window on %s: 扩张 %d → %d 块（上限 %d）。%s",
                         self.device, old, self.streamer.window, target, why)
            return self.streamer.window
        log.debug("DiT window on %s: 保持 %d 块。%s", self.device, old, why)
        return old

    @property
    def fp16_exact(self) -> bool:
        """ComfyUI applies the audio carry/conversion inside ``forward`` in the
        compute dtype; the sampler must reproduce that on this boundary too.
        """
        return bool(getattr(self.model, "fp16_exact", False))

    def forward(self, *args: Any, **kwargs: Any):
        if self.streamer.dropped:
            # a dropped streamer's ``ensure_host`` returns without publishing
            # anything, so a forward would run on empty weights and emit garbage
            raise RuntimeError(
                f"DiT on {self.device} was released to host after sampling and cannot be used again")
        kwargs["block_hook"] = self.streamer.hook
        if not self._shell_params:
            self.capture_shell_host()
        # Re-solve the resident window for *this* forward's layout before the
        # first block is placed; the director does the same in BlockStream.run.
        spec = self._layout(args, kwargs)
        if spec is not None:
            try:
                self._solve_window(*spec)
            except Exception:
                log.exception("step budget solve failed on %s; keeping window %d",
                              self.device, self.streamer.window)
        try:
            return self._run_forward(*args, **kwargs)
        except torch.cuda.OutOfMemoryError as exc:
            dropped = self._drop_resident_window(spec[0].signature if spec else None)
            if not dropped:
                raise
            log.warning(
                "forward ran out of VRAM on %s with %d resident block(s) held (%s); "
                "streaming every block again and replaying the forward once",
                self.device, dropped, exc)
            return self._run_forward(*args, **kwargs)

    def _run_forward(self, *args: Any, **kwargs: Any):
        # weights first, then the shell and the per-block activations: this is
        # what lets the int8 GEMM transients find contiguous holes (see
        # ``BlockStreamer.place_window``)
        self.streamer.place_window()
        if self.device.type == "cuda":
            # Evicting a window block hands it to the allocator's cache, not
            # back to the driver, while the solve sized the window on the
            # assumption that those bytes became free again. The cache is
            # size-classed into 371 MiB weight slabs, so the one large tensor
            # cannot be carved out of it: measured L=43,692, the solve shrank
            # 14 -> 8 blocks and budgeted 2.2 GiB it never received, then the
            # qkv ask came 0.47 GiB short and only the allocator's own release
            # and retry bridged it. Returning the pool here makes the budget
            # real; it costs one synchronize per forward.
            torch.cuda.empty_cache()
        self.shell_to_compute()
        sampler = _FreeSampler(self.device) if _MEM_TRACE else None
        if sampler is not None:
            sampler.start()
        set_activation_chunk(self._active_chunk)
        try:
            return self.model(*args, **kwargs)
        finally:
            set_activation_chunk(None)
            if sampler is not None:
                sampler.stop_and_log(self, self.streamer.window)
            self.streamer.release()
            self.shell_to_host()

    def _drop_resident_window(self, layout_key: tuple | None = None) -> int:
        """Give the resident window back after an OOM; returns the blocks freed.

        The per-forward solve should make this unreachable, but a forward can
        still run out (a shape the activation model underestimates, another
        process taking memory mid-sample). Placement is the only thing given
        up: the replay streams the same weights in the same GEMM order, and the
        sampler's noise generators are private and seeded, so a replayed
        forward consumes no RNG.

        The window that just failed is remembered per packed signature so the
        next solve can never hand it back: without that memory the solve re-reads
        the same transient free value and picks the losing window again, and the
        replay livelocks until the job dies.
        """
        dropped = self.streamer.window
        if not dropped:
            return 0
        if layout_key is not None:
            self._window_oom[layout_key] = int(dropped)
        self.streamer.set_resident_window(0)
        self.streamer.release_all()
        self.shell_to_host()
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
        self.stats["resident_window"] = 0
        self.stats["window_drops"] = self.stats.get("window_drops", 0) + 1
        return dropped

    def release_resident(self) -> None:
        """Hand the resident window back while the card does something else.

        Sampling is over when the series decodes, so the blocks the forward
        loop kept in place would only crowd the VAE decoder; the next forward
        re-uploads them (one ~2 s burst) if this DiT is sampled again.

        The window bookkeeping goes to 0 with the placement: ``_solve_window``
        counts the blocks it returns in ``window`` as still on the card, and a
        stale count made the next forward stage them a second time.  Measured
        on a pair run: pass 2 hands the card to the next segment's pass 1, the
        solve kept saying "22 resident", ``place_window`` re-uploaded 22 blocks
        next to the decoder and the forward died with 141 MiB free.
        """
        self.streamer.release_all()
        self.streamer.set_resident_window(0)
        self.stats["resident_window"] = 0

    def release_gpu(self) -> None:
        self.streamer.release_all()
        self.streamer.set_resident_window(0)
        self.stats["resident_window"] = 0
        self.shell_to_host()

    @property
    def dropped(self) -> bool:
        """True once :meth:`release_host` returned the weights to the OS."""
        return self.streamer.dropped

    def release_host(self) -> None:
        """Dismantle the DiT so none of its ~19.6 GB stays pinned.

        Decode, encode and join need only the VAE pair, so once sampling ends
        the checkpoint has no further use in this job. ``drop_bundle`` relied on
        the bundle dying by refcount, which never happens mid-job: the pipeline
        still holds this object. Dropping the streamer's host buffers alone is
        not enough either -- the shell (patch/rope/refiner/final, ~1.5 GB), the
        mmap reader and the unmerged LoRA entries would each keep a slice alive.
        The DiT must not be sampled after this call.
        """
        self.streamer.drop_host()
        self.close_reader()
        for module in self._shell_modules():
            for param in module.parameters():
                if param.numel():
                    param.data = torch.empty(0, dtype=param.dtype, device=param.device)
            for buf in module.buffers():
                if buf.numel():
                    buf.data = torch.empty(0, dtype=buf.dtype, device=buf.device)
        table = getattr(self.model, "adaln_t_table", None)
        if isinstance(table, torch.Tensor) and table.numel():
            self.model.adaln_t_table = torch.empty(0, dtype=table.dtype, device=table.device)
        self._shell_params.clear()
        self._shell_buffers.clear()
        self._adaln_host = None
        self._prewarmed.clear()
        self._prepared.clear()
        self._started.clear()
        for entry in self.lora:
            entry.entries.clear()
