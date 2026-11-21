"""Stream int8 blocks from host RAM through one GPU while compute runs.

Every block is read from the checkpoint once into host memory and pinned there,
packed into one flat buffer per block so the upload is a few large async copies
(the only way a Gen3 x4 link runs at its full ~3 GB/s). Chunks go over private
copy streams while block ``i`` computes, so the H2D traffic hides behind the
GEMMs instead of sitting on the critical path. Measured on this box (T10,
Gen3 x4): 3.0 GB/s with either one or four streams, i.e. the link is the
ceiling and extra streams only buy latency hiding, not bandwidth. Eviction is a
pointer swap back to the pinned host views, which removes the D2H copy entirely:
the GPU memory is simply released and the allocator's stream-ordered reuse
covers any kernel still in flight.

Without CUDA the streamer only reads blocks into host memory.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Sequence

import torch
import torch.nn as nn

log = logging.getLogger(__name__)


def adopt_module_state(
    donor: nn.Module,
    own: nn.Module,
    *,
    label: str,
    resolve: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> None:
    """Point every parameter/buffer of ``own`` at ``donor``'s host tensors.

    ``own`` is built on the meta device: a meta parameter refuses ``.data =``
    from a real tensor, so parameters are replaced instead of assigned. The
    donor keeps owning the storage and every adopter treats it as read-only, so
    N replicas share one host copy of the checkpoint instead of N copies.

    ``resolve`` maps a donor tensor to its canonical host copy. A donor replica
    may be mid-decode with the module currently on its card, so callers that
    keep such copies (the VAEs) must pass them instead of reading ``.data``.
    """
    def host_of(tensor: torch.Tensor, where: str) -> torch.Tensor:
        return _host_tensor(resolve(tensor) if resolve is not None else tensor,
                            f"{label}.{where}")

    own_modules = dict(own.named_modules())
    for name, source in donor.named_modules():
        target = own_modules.get(name)
        if target is None:
            raise RuntimeError(f"{label}: replica is missing module {name!r}")
        quant = getattr(source, "quant", None)
        if quant is not None:
            target.load_int8(host_of(source.weight, f"{name}.weight"),
                             host_of(source.weight_scale, f"{name}.weight_scale"),
                             dict(quant))
        for pname, param in source.named_parameters(recurse=False):
            if quant is not None and pname in ("weight", "weight_scale"):
                continue
            setattr(target, pname,
                    nn.Parameter(host_of(param, f"{name}.{pname}"), requires_grad=False))
        for bname, buf in source.named_buffers(recurse=False):
            # detach(): share the storage but never the donor's own tensor object.
            # ``to_compute`` repoints a buffer's object, and the donor's recorded
            # host copy for that buffer is another view of the same storage; if
            # adopters took the object itself, their move would rewrite the
            # donor's "host" entry into a CUDA tensor.
            host = host_of(buf, f"{name}.{bname}").detach()
            if bname in target._buffers:
                setattr(target, bname, host)
            else:
                target.register_buffer(bname, host)


def _host_tensor(tensor: torch.Tensor, where: str) -> torch.Tensor:
    if tensor.device.type != "cpu":
        raise RuntimeError(f"{where}: donor tensor is on {tensor.device}, not host memory")
    return tensor.data if isinstance(tensor, nn.Parameter) else tensor


class BlockStreamer:
    def __init__(
        self,
        device: str | torch.device,
        modules: Sequence[torch.nn.Module],
        load: Callable[[int, torch.nn.Module], None] | None = None,
        *,
        pin_host: bool = True,
        prefetch: bool = True,
        stats: dict[str, Any] | None = None,
        copy_streams: int = 2,
        min_chunk_bytes: int = 64 << 20,
    ) -> None:
        self.device = torch.device(device)
        self.modules = modules
        self.load = load
        self.prefetch_blocks = prefetch
        self.pin_host = bool(pin_host) and self.device.type == "cuda"
        self.copy_streams = max(1, int(copy_streams))
        self.min_chunk_bytes = max(1, int(min_chunk_bytes))
        self.stats = stats if stats is not None else {}
        self.stats.setdefault("gpu_moves", 0)
        self.stats.setdefault("pin_failures", 0)
        self.stats.setdefault("h2d_bytes", 0)
        self.stats.setdefault("h2d_seconds", 0.0)
        self._h2d_seconds = 0.0
        self._copy_streams: list[torch.cuda.Stream] | None = None
        self._timer_stream: torch.cuda.Stream | None = None
        # key -> [(parameter, pinned host view)]; the host view is what the
        # parameter points at while the block is off the GPU
        self._host: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        # key -> one pinned uint8 buffer per block, and the byte layout the
        # parameters carve out of it (tensor, offset, nbytes, shape, dtype)
        self._flat: dict[int, torch.Tensor] = {}
        self._layout: dict[int, list[tuple[torch.Tensor, int, int, tuple, torch.dtype]]] = {}
        self._pending: dict[int, list[torch.cuda.Event]] = {}
        self._resident: set[int] = set()
        self._fence: torch.cuda.Event | None = None
        self._copies: list[tuple[tuple[torch.cuda.Event, torch.cuda.Event], int]] = []

    @property
    def stream_enabled(self) -> bool:
        return self.device.type == "cuda"

    def loaded(self, key: int) -> bool:
        return key in self._host

    def host_count(self) -> int:
        return len(self._host)

    def adopt_host(self, donor: "BlockStreamer") -> int:
        """Point this streamer at ``donor``'s pinned host tensors (replica mode).

        A second GPU runs the same checkpoint, so its module shells are built
        fresh but the 18 GB of block weights are shared read-only instead of
        being read and pinned a second time. Loading an int8 block *changes its
        structure* (``load_int8`` adds ``weight_scale`` and tags the module), so
        the clone is filled module by module rather than by flat tensor order.
        """
        adopted = 0
        for key, entries in donor._host.items():
            host_of = {id(param): host for param, host in entries}
            self._adopt_module(donor.modules[key], self.modules[key], host_of, f"block {key}")
            views = list(self._collect(key))
            flat = donor._flat[key]
            base = flat.untyped_storage().data_ptr()
            layout = []
            for param, view in views:
                if view.untyped_storage().data_ptr() != base:
                    raise RuntimeError(f"block {key}: adopted tensor is not in the shared buffer")
                nbytes = view.numel() * view.element_size()
                layout.append((param, view.storage_offset() * view.element_size(),
                               nbytes, tuple(view.shape), view.dtype))
            self._host[key] = views
            self._flat[key] = flat
            self._layout[key] = layout
            adopted += 1
        return adopted

    def _adopt_module(self, donor: nn.Module, own: nn.Module, host_of: dict[int, torch.Tensor],
                      label: str) -> None:
        own_modules = dict(own.named_modules())
        for name, source in donor.named_modules():
            target = own_modules.get(name)
            if target is None:
                raise RuntimeError(f"{label}: replica is missing module {name!r}")
            quant = getattr(source, "quant", None)
            if quant is not None:
                target.load_int8(self._host_of(host_of, source.weight, label),
                                 self._host_of(host_of, source.weight_scale, label), dict(quant))
            for pname, param in source.named_parameters(recurse=False):
                if quant is not None and pname in ("weight", "weight_scale"):
                    continue
                if not param.numel():
                    continue
                # a meta-device parameter refuses ``.data =`` (incompatible
                # tensor type), so replace the Parameter itself
                setattr(target, pname, nn.Parameter(self._host_of(host_of, param, label),
                                                    requires_grad=False))
            for bname, buffer in source.named_buffers(recurse=False):
                if not buffer.numel():
                    continue
                host = self._host_of(host_of, buffer, label)
                if bname in target._buffers:
                    setattr(target, bname, host)
                else:
                    target.register_buffer(bname, host)

    @staticmethod
    def _host_of(host_of: dict[int, torch.Tensor], param: torch.Tensor, label: str) -> torch.Tensor:
        host = host_of.get(id(param))
        if host is None:
            raise RuntimeError(f"{label}: donor tensor has no pinned host copy")
        return host

    def _collect(self, key: int):
        module = self.modules[key]
        for tensor in list(module.parameters()) + list(module.buffers()):
            if tensor.numel():
                yield tensor, tensor.data

    def ensure_host(self, key: int) -> None:
        """Read ``key`` into host memory once, packed into a single pinned buffer.

        One buffer per block turns the upload into a handful of large
        ``cudaMemcpyAsync`` calls instead of one copy per tensor, which is what
        lets a Gen3 x4 link actually run at its full ~3 GB/s.
        """
        if key in self._host:
            return
        module = self.modules[key]
        if self.load is not None:
            self.load(key, module)
        tensors = [t for t in list(module.parameters()) + list(module.buffers()) if t.numel()]
        if not tensors:
            self._host[key] = []
            self._flat[key] = torch.empty(0, dtype=torch.uint8)
            self._layout[key] = []
            return
        spans, total = [], 0
        for tensor in tensors:
            total = _align(total, _FLAT_ALIGN)
            spans.append(total)
            total += tensor.numel() * tensor.element_size()
        try:
            flat = torch.empty(total, dtype=torch.uint8, pin_memory=self.pin_host)
        except RuntimeError:
            # pinned host memory can be capped by policy; pageable still works,
            # the upload just stops overlapping cleanly
            self.stats["pin_failures"] += 1
            self.pin_host = False
            flat = torch.empty(total, dtype=torch.uint8)
        entries, layout = [], []
        for tensor, offset in zip(tensors, spans):
            nbytes = tensor.numel() * tensor.element_size()
            source = tensor.data
            if not source.is_contiguous():
                source = source.contiguous()
            flat[offset:offset + nbytes].copy_(source.reshape(-1).view(torch.uint8))
            view = _flat_view(flat, offset, nbytes, tensor.dtype, tuple(tensor.shape))
            # re-point immediately so the pageable source is released per tensor
            tensor.data = view
            entries.append((tensor, view))
            layout.append((tensor, offset, nbytes, tuple(tensor.shape), tensor.dtype))
        self._host[key] = entries
        self._flat[key] = flat
        self._layout[key] = layout

    def _streams(self, total: int) -> list[torch.cuda.Stream]:
        if self._copy_streams is None:
            self._copy_streams = [torch.cuda.Stream(device=self.device) for _ in range(self.copy_streams)]
        wanted = max(1, min(self.copy_streams, total // self.min_chunk_bytes))
        return self._copy_streams[:wanted]

    def stage_in(self, key: int) -> None:
        """Start moving ``key`` onto the device (async on CUDA)."""
        if key in self._resident or key in self._pending:
            return
        self.ensure_host(key)
        layout = self._layout[key]
        if not layout or not self.stream_enabled:
            self._resident.add(key)
            self.stats["gpu_moves"] += 1
            return
        flat = self._flat[key]
        total = flat.numel()
        streams = self._streams(total)
        compute = torch.cuda.current_stream(self.device)
        # allocate on the compute stream so the later free is ordering-safe
        gpu = torch.empty(total, dtype=torch.uint8, device=self.device)
        ends: list[torch.cuda.Event] = []
        chunk = (total + len(streams) - 1) // len(streams)
        for index, stream in enumerate(streams):
            low, high = index * chunk, min(total, (index + 1) * chunk)
            if low >= high:
                break
            with torch.cuda.stream(stream):
                # the allocator may just have handed us memory that still backs
                # the previous block's GEMMs; the fence marks every kernel
                # enqueued before this hook, so the upload cannot race them
                fence = self._fence
                if fence is not None:
                    stream.wait_event(fence)
                else:
                    stream.wait_stream(compute)
                gpu[low:high].copy_(flat[low:high], non_blocking=True)
                gpu.record_stream(stream)
            end = torch.cuda.Event()
            end.record(stream)
            ends.append(end)
        for param, offset, nbytes, shape, dtype in layout:
            param.data = gpu[offset:offset + nbytes].view(dtype).reshape(shape)
        self._pending[key] = ends
        self._copies.append((self._time_copies(compute, ends), total))
        self.stats["gpu_moves"] += 1

    def _time_copies(self, compute: torch.cuda.Stream,
                     ends: list[torch.cuda.Event]) -> tuple[torch.cuda.Event, torch.cuda.Event]:
        """Time the copy batch on one stream: event stamps are comparable there."""
        if self._timer_stream is None:
            self._timer_stream = torch.cuda.Stream(device=self.device)
        stream = self._timer_stream
        with torch.cuda.stream(stream):
            fence = self._fence
            if fence is not None:
                stream.wait_event(fence)
            else:
                stream.wait_stream(compute)
            start = torch.cuda.Event(enable_timing=True)
            start.record(stream)
            for end in ends:
                stream.wait_event(end)
            finish = torch.cuda.Event(enable_timing=True)
            finish.record(stream)
        return start, finish

    def await_ready(self, key: int) -> None:
        """Make ``key`` usable on the compute stream."""
        if key not in self._pending:
            self.stage_in(key)
        ends = self._pending.pop(key, None)
        if ends:
            # the host never waits; the compute stream simply orders itself
            # behind the upload, so a late copy costs a stall only if it really
            # is behind the GEMMs
            compute = torch.cuda.current_stream(self.device)
            for end in ends:
                compute.wait_event(end)
        self._resident.add(key)

    def evict(self, key: int) -> None:
        # a prefetched block already points at GPU views, so the pointer swap
        # cannot be keyed on residency alone
        self._pending.pop(key, None)
        for param, host in self._host.get(key, ()):
            if param.data is not host:
                param.data = host
        self._resident.discard(key)

    def evict_all(self) -> None:
        for key in list(self._resident) + list(self._pending):
            self.evict(key)

    def _evict_except(self, keep: set[int]) -> None:
        for key in [k for k in self._resident if k not in keep]:
            self.evict(key)

    def hook(self, key: int, module: torch.nn.Module | None = None) -> None:
        """Called before ``key`` runs: land its weights, then prefetch the next."""
        if not self.stream_enabled:
            self.stage_in(key)
            self._evict_except({key})
            return
        # everything enqueued so far on the compute stream may still be reading
        # the memory the allocator will hand back to the next upload
        fence = torch.cuda.Event()
        fence.record(torch.cuda.current_stream(self.device))
        self._fence = fence
        self.await_ready(key)
        # upload before eviction: the allocator then reuses memory from two
        # blocks back, whose kernels have long finished, so the copy can start
        # immediately instead of waiting out the block that is running
        if self.prefetch_blocks and key + 1 < len(self.modules):
            self.stage_in(key + 1)
        keep = {key, key + 1} if self.prefetch_blocks else {key}
        self._evict_except(keep)

    def release(self) -> None:
        self.evict_all()
        self._report_bandwidth()

    def _report_bandwidth(self) -> None:
        """Fold the finished H2D copies into one measured PCIe figure."""
        if not self._copies:
            return
        copies, self._copies = self._copies, []
        total_bytes, slowest_ms = 0, 0.0
        for (start, finish), nbytes in copies:
            try:
                finish.synchronize()
                ms = start.elapsed_time(finish)
            except RuntimeError:
                continue
            slowest_ms += ms
            total_bytes += nbytes
        if slowest_ms <= 0 or not total_bytes:
            return
        seconds = slowest_ms / 1000.0
        self._h2d_seconds += seconds
        self.stats["h2d_bytes"] += total_bytes
        self.stats["h2d_seconds"] = round(self._h2d_seconds, 4)
        if self._h2d_seconds > 0:
            self.stats["h2d_gbps"] = round(
                self.stats["h2d_bytes"] / self._h2d_seconds / 1e9, 2)
        log.debug("H2D %.2f GB in %.0f ms -> %.2f GB/s",
                  total_bytes / (1 << 30), slowest_ms, total_bytes / seconds / 1e9)


_FLAT_ALIGN = 512


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _flat_view(flat: torch.Tensor, offset: int, nbytes: int,
               dtype: torch.dtype, shape: tuple) -> torch.Tensor:
    return flat[offset:offset + nbytes].view(dtype).reshape(shape)
