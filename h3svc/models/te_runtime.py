"""Run the standalone Qwen3-VL text tower with layer-wise CPU offload.

The text encoder is ~24 GB of int8 weights; every layer is loaded once into
pinned host memory and streamed through the GPU one block at a time, with the
next layer uploading while the current one computes. Activations stay fp32,
which is what the reference encoder runs regardless of the DiT's compute dtype.

Reference images also ride through this encoder: the vision tower turns each
one into text-width tokens plus DeepStack features, and the decoder runs with
interleaved mRoPE. The tower is 1.2 GB of dense BF16 weights, so it is loaded
once per process into host memory (shared read-only by every replica), copied
onto a card only while an image is being encoded, and the encoded features are
cached by image content -- a repeated reference never pays for the ViT again.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Sequence

import torch

from .offload import BlockStreamer, adopt_module_state
from .te import prepare_video_patches, prepare_vision_patches, vision_inputs, mrope_position_ids
from .te_loader import build_text_encoder, build_vision_tower, load_te_weights, load_vision_weights
from .tensor_index import CheckpointIndex, read_index

log = logging.getLogger(__name__)

#: One canonical CPU copy of the vision tower per checkpoint, shared by every
#: replica: each encode borrows pointers, uploads a private copy, and drops it.
_VISION_HOSTS: dict[str, torch.nn.Module] = {}
_VISION_HOSTS_LOCK = threading.Lock()


class VisionFeatureCache:
    """Process-wide CPU cache of ViT outputs, bounded by bytes and entries."""

    def __init__(self, max_bytes: int = 1 << 30, max_items: int = 8) -> None:
        self.max_bytes = max(1, int(max_bytes))
        self.max_items = max(1, int(max_items))
        self._items: OrderedDict[tuple, dict[str, Any]] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def configure(self, max_bytes: int, max_items: int) -> None:
        with self._lock:
            self.max_bytes = max(1, int(max_bytes))
            self.max_items = max(1, int(max_items))
            self._trim()

    def _trim(self) -> None:
        while self._items and (
            len(self._items) > self.max_items or self._bytes > self.max_bytes
        ):
            _, dropped = self._items.popitem(last=False)
            self._bytes -= int(dropped["bytes"])

    def get(self, key: tuple) -> dict[str, Any] | None:
        with self._lock:
            value = self._items.get(key)
            if value is not None:
                self._items.move_to_end(key)
            return value

    def put(self, key: tuple, value: dict[str, Any]) -> None:
        size = int(value["bytes"])
        with self._lock:
            old = self._items.pop(key, None)
            if old is not None:
                self._bytes -= int(old["bytes"])
            self._items[key] = value
            self._bytes += size
            self._trim()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


_VISION_FEATURES = VisionFeatureCache()


def configure_vision_cache(max_bytes: int, max_items: int) -> None:
    _VISION_FEATURES.configure(max_bytes, max_items)


def _vision_host(path: Path, index: CheckpointIndex, dtype: torch.dtype,
                 out_hidden_size: int) -> torch.nn.Module:
    key = str(path.resolve())
    with _VISION_HOSTS_LOCK:
        host = _VISION_HOSTS.get(key)
        if host is None:
            tower = build_vision_tower(out_hidden_size, dtype=dtype, device="cpu")
            stats = load_vision_weights(tower, path, index=index, dtype=dtype, device="cpu")
            tower.requires_grad_(False)
            tower.eval()
            log.info("vision tower loaded: %s host, %d tensors", f"{stats['bytes'] / (1 << 30):.2f}GB",
                     stats["tensors"])
            _VISION_HOSTS[key] = tower
            host = tower
        return host


class OffloadTextEncoder:
    def __init__(
        self,
        plan: dict[str, Any],
        path: str | Path,
        *,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cuda:0",
        index: CheckpointIndex | None = None,
        cache_dir: str | Path | None = None,
        host_donor: "OffloadTextEncoder | None" = None,
    ) -> None:
        self.path = Path(path)
        self.index = index or read_index(self.path, cache_dir=Path(cache_dir) if cache_dir else None)
        self.device = torch.device(device)
        self.dtype = dtype
        self.hidden_size = int(plan["derived"]["text_hidden_size"])
        self.model = build_text_encoder(plan, dtype=self.dtype)
        self.model.requires_grad_(False)
        self.shell_stats = load_te_weights(
            self.model, self.path, dtype=self.dtype, device="cpu", layer_range=(0, 0), index=self.index
        )
        self.stats = {"host_layers": 0, "int8_modules": 0}
        self.streamer = BlockStreamer(self.device, self.model.text.layers, self._load_layer, stats=self.stats)
        self._vision_tag = (str(self.path.resolve()), self.path.stat().st_mtime_ns)
        self._vision_lock = threading.Lock()
        if host_donor is not None:
            adopted = self.streamer.adopt_host(host_donor.streamer)
            log.info("adopted %d/%d text layers from %s", adopted, len(self.model.text.layers), host_donor.device)

    def host_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for name, p in self.model.named_parameters()
                   if name.startswith("text.layers."))

    def _load_layer(self, i: int, layer: torch.nn.Module) -> None:
        stats = load_te_weights(layer, self.path, prefix=f"model.layers.{i}", dtype=self.dtype,
                                device="cpu", index=self.index)
        self.stats["int8_modules"] += stats["int8_modules"]

    def preload_layers(self, progress: Callable[[int, int], None] | None = None) -> None:
        layers = self.model.text.layers
        for i in range(len(layers)):
            if self.streamer.loaded(i):
                continue
            self.streamer.ensure_host(i)
            if progress is not None:
                progress(i + 1, len(layers))
        self.stats["host_layers"] = self.streamer.host_count()

    def encode(self, input_ids: Sequence[int]) -> torch.Tensor:
        """Token ids -> conditioning states ``[S, hidden]`` in fp32."""
        with torch.inference_mode():
            ids = torch.as_tensor(list(input_ids), dtype=torch.long).view(1, -1)
            embeds = self.model.text.embed(ids).to(self.device)
            try:
                hidden = self.model(embeds, layer_hook=self.streamer.hook)
            finally:
                self.streamer.release()
            return hidden[0].float()

    # ------------------------------------------------------------------
    # multimodal conditioning
    # ------------------------------------------------------------------
    def encode_prompt(self, ids: Sequence[int], spans: Sequence[dict],
                      features: Sequence[dict]) -> torch.Tensor:
        """Run text ids with vision features spliced in at ``spans``.

        ``spans`` index the expanded ids and come with the matching ViT features
        (merged tokens + DeepStack); the decoder also needs mRoPE position ids
        because image spans own their T/H/W positions.
        """
        with torch.inference_mode():
            ids_t = torch.as_tensor(list(ids), dtype=torch.long).view(1, -1)
            embeds = self.model.text.embed(ids_t).to(self.device)
            for span, feature in zip(spans, features):
                start, size = int(span["index"]), int(span["size"])
                embeds[0, start:start + size] = feature["merged"].to(self.device)
            seq = embeds.shape[1]
            grids = [feature["grid"] for feature in features]
            position_ids = mrope_position_ids(spans, grids, seq, self.device) if spans else None
            masks, deepstack = (vision_inputs(spans, features, seq, self.device)
                                if spans else (None, None))
            try:
                hidden = self.model(embeds, layer_hook=self.streamer.hook, position_ids=position_ids,
                                    visual_pos_masks=masks, deepstack_embeds=deepstack)
            finally:
                self.streamer.release()
            return hidden[0].float()

    def image_features(self, items: Sequence[tuple[tuple, torch.Tensor, str]],
                       progress: Callable[[int, int], None] | None = None) -> tuple[list[dict], dict[str, int]]:
        """ViT outputs per vision block, served from the process cache when it repeats.

        ``items`` pairs a caller-supplied cache key (content + exact pixel
        geometry + block kind) with the pixels and the kind: ``"image"`` takes
        ``[B,H,W,C]``, ``"video"`` a ``[2,H,W,C]`` frame pair. The checkpoint
        identity is folded in here. Every miss of the batch shares one
        vision-tower residency.
        """
        results: list[dict | None] = []
        for position, (key, _image, _kind) in enumerate(items, 1):
            results.append(_VISION_FEATURES.get((self._vision_tag, key)))
            if progress is not None:
                progress(position, len(items))
        misses = [(slot, key, image, kind) for slot, (key, image, kind) in enumerate(items)
                  if results[slot] is None]
        if misses:
            self._encode_images(misses, results)
        return results, {"encoded": len(misses), "cached": len(items) - len(misses)}

    def _encode_images(self, misses: list[tuple[int, tuple, torch.Tensor, str]],
                       results: list[dict | None]) -> None:
        with self._vision_lock:
            host = _vision_host(self.path, self.index, self.dtype, self.hidden_size)
            # the shell is meta-built and adopts the shared host pointers: the
            # upload below is the only card copy, dropped as soon as the batch
            # is encoded
            replica = build_vision_tower(host.merger.linear_fc2.out_features,
                                         dtype=self.dtype, device="meta")
            adopt_module_state(host, replica, label="vision tower")
            try:
                replica.to(self.device)
                with torch.inference_mode():
                    for slot, key, image, kind in misses:
                        feature = self._run_one(replica, image, kind)
                        _VISION_FEATURES.put((self._vision_tag, key), feature)
                        results[slot] = feature
            finally:
                del replica
                if self.device.type == "cuda":
                    # hand the tower's blocks back before the DiT streams in
                    torch.cuda.empty_cache()

    def _run_one(self, replica: torch.nn.Module, image: torch.Tensor, kind: str = "image") -> dict[str, Any]:
        if kind == "video":
            patches, grid = prepare_video_patches(image.to(self.device, dtype=torch.float32))
        else:
            patches, grid = prepare_vision_patches(image.to(self.device, dtype=torch.float32))
        merged, deepstack = replica(patches, grid)
        merged = merged.detach().to("cpu", copy=True)
        layers = [layer.detach().to("cpu", copy=True) for layer in deepstack]
        grid = grid.to("cpu")
        size = merged.numel() * merged.element_size()
        size += sum(layer.numel() * layer.element_size() for layer in layers)
        return {"merged": merged, "deepstack": layers, "grid": grid, "bytes": size}

    def release_gpu(self) -> None:
        """Send any streaming layer back to host once encoding is done."""
        self.streamer.release()
