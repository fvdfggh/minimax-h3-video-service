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
import time
from pathlib import Path
from typing import Any, Callable

import torch

from .dit_loader import build_dit, load_dit_weights
from .lora import LoraFile, merge_linear
from .offload import BlockStreamer
from .tensor_index import CheckpointIndex, read_index
from .weights import get_module as _get_module

log = logging.getLogger(__name__)

#: Non-block modules that run on the card only while a forward is in flight.
SHELL_MODULES = ("video_patch_proj", "audio_patch_proj", "condition_proj",
                 "rope", "token_refiner", "final_layer")


def _gb(value: int) -> str:
    return f"{value / (1 << 30):.2f}GB"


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
    ) -> None:
        self.path = Path(path)
        self.index = index or read_index(self.path, cache_dir=Path(cache_dir) if cache_dir else None)
        self.device = torch.device(device)
        self.dtype = pick_dtype(self.device, dtype)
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
        # host pointers restored when the shell leaves the card; captured before
        # any GPU move so replicas always re-point at the original storage
        self._shell_params: dict[torch.nn.Parameter, torch.Tensor] = {}
        self._shell_buffers: dict[torch.Tensor, torch.Tensor] = {}
        self._adaln_host: torch.Tensor | None = None
        self.streamer = BlockStreamer(self.device, self.model.blocks, self._load_block, stats=self.stats)
        if host_donor is not None:
            adopted = self.streamer.adopt_host(host_donor.streamer)
            log.info("adopted %d/%d DiT blocks from %s", adopted, len(self.model.blocks), host_donor.device)
            if adopted == len(self.model.blocks):
                # the donor already merged LoRA into the shared host tensors;
                # drop our copies so the rank matrices do not linger per replica
                for entry in self.lora:
                    for name in [name for name in entry.entries if name.startswith("blocks.")]:
                        entry.entries.pop(name)

    def _merge_device(self) -> torch.device:
        # merging is plain arithmetic; the merged result goes back to the host
        return self.device if self.device.type == "cuda" else torch.device("cpu")

    def _merge_lora(self, root: torch.nn.Module, prefix: str) -> int:
        """Merge every LoRA entry under ``prefix`` into modules of ``root``."""
        merged = 0
        started = time.time()
        for entry in self.lora:
            for name in entry.names_under(prefix):
                target = _get_module(root, name[len(prefix) + 1:])
                up, down, alpha = entry.take(name)
                kind = merge_linear(target, up, down, alpha, entry.strength, self._merge_device())
                merged += 1
                log.debug("LoRA %s %s -> %s", entry.path.name, name, kind)
        self.stats["lora_merge_s"] = round(self.stats.get("lora_merge_s", 0.0) + time.time() - started, 1)
        return merged

    def host_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for name, p in self.model.named_parameters() if name.startswith("blocks."))

    # ---- shell residency: on the card for one forward, then back to host ----

    def _shell_modules(self):
        return [getattr(self.model, name) for name in SHELL_MODULES]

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
                    # the shell still works pageable; uploads just stop overlapping
                    self.stats["pin_failures"] = self.stats.get("pin_failures", 0) + 1
                    return
                table[tensor] = pinned
                tensor.data = pinned
        if self._adaln_host is not None and not self._adaln_host.is_pinned():
            try:
                self._adaln_host = self._adaln_host.pin_memory()
                self.model.adaln_t_table = self._adaln_host
            except RuntimeError:
                self.stats["pin_failures"] = self.stats.get("pin_failures", 0) + 1

    def _load_block(self, i: int, block: torch.nn.Module) -> None:
        load_dit_weights(block, self.path, prefix=f"blocks.{i}", dtype=self.dtype, device="cpu", index=self.index)
        if self.lora:
            self.stats["lora_merged"] += self._merge_lora(block, f"blocks.{i}")

    def preload_blocks(self, progress: Callable[[int, int], None] | None = None) -> None:
        """Read every block (and the shell) into host memory once.

        Nothing is placed on the card here: blocks stream in per forward and the
        shell is uploaded for the duration of one forward only.
        """
        blocks = self.model.blocks
        if self.lora:
            self.stats["lora_merged"] += self._merge_lora(self.model.token_refiner, "token_refiner")
        for i in range(len(blocks)):
            if self.streamer.loaded(i):
                continue
            self.streamer.ensure_host(i)
            if progress is not None:
                progress(i + 1, len(blocks))
        self.stats["host_blocks"] = self.streamer.host_count()
        if self.lora:
            log.info("LoRA merged %d weights in %.1fs",
                     self.stats["lora_merged"], self.stats.get("lora_merge_s", 0.0))
            leftover = sum(len(entry) for entry in self.lora)
            if leftover:
                log.warning("LoRA entries left unmerged (no matching module): %d", leftover)
        # LoRA may have swapped conditions_proj/token_refiner parameters out, so
        # the host snapshot has to be taken after the merge, not at construction
        self.capture_shell_host()
        self._pin_shell_host()
        self.stats["shell_bytes"] = self.shell_bytes
        log.info("DiT shell: %s host-resident, uploaded per forward", _gb(self.shell_bytes))

    def forward(self, *args: Any, **kwargs: Any):
        kwargs["block_hook"] = self.streamer.hook
        if not self._shell_params:
            self.capture_shell_host()
        self.shell_to_compute()
        try:
            return self.model(*args, **kwargs)
        finally:
            self.streamer.release()
            self.shell_to_host()

    def release_gpu(self) -> None:
        self.streamer.release()
        self.shell_to_host()
