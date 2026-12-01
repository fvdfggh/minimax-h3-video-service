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
from .te import (
    TEXT_COMPUTE_DTYPE,
    mrope_position_ids,
    prepare_video_patches,
    prepare_vision_patches,
    text_rope_matrix,
    vision_inputs,
)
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
        #: key -> event for the encode that is currently running on it: a second
        #: card asking for the same reference waits for that result instead of
        #: pushing the same picture through the ViT again
        self._inflight: dict[tuple, threading.Event] = {}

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

    def begin(self, key: tuple) -> bool:
        """Claim a miss for encoding; False means someone else already owns it."""
        with self._lock:
            if key in self._items or key in self._inflight:
                return False
            self._inflight[key] = threading.Event()
            return True

    def pending(self, key: tuple) -> threading.Event | None:
        with self._lock:
            return self._inflight.get(key)

    def settle(self, key: tuple) -> None:
        """Publish the owner's outcome (hit or failure) to everyone waiting."""
        with self._lock:
            event = self._inflight.pop(key, None)
        if event is not None:
            event.set()


_VISION_FEATURES = VisionFeatureCache()


def configure_vision_cache(max_bytes: int, max_items: int) -> None:
    _VISION_FEATURES.configure(max_bytes, max_items)


def _vision_host(path: Path, index: CheckpointIndex, dtype: torch.dtype,
                 out_hidden_size: int) -> torch.nn.Module:
    key = str(path.resolve())
    with _VISION_HOSTS_LOCK:
        host = _VISION_HOSTS.get(key)
        if host is None:
            # The director's ViT runs at the clip dtype (fp16): ComfyUI stores
            # the BF16 checkpoint weights as fp16 and every block stays fp16,
            # rotary table included. Widening to fp32 here moved the merged
            # features off the director's to the last bit, so keep fp16.
            tower = build_vision_tower(out_hidden_size, dtype=torch.float16, device="cpu")
            stats = load_vision_weights(tower, path, index=index, dtype=torch.float16, device="cpu")
            tower.requires_grad_(False)
            tower.eval()
            log.info("vision tower loaded: %s host, %d tensors", f"{stats['bytes'] / (1 << 30):.2f}GB",
                     stats["tensors"])
            _VISION_HOSTS[key] = tower
            host = tower
        return host


def release_vision_hosts() -> int:
    """Drop every cached vision tower once no encode is using one.

    The tower is only needed for image/video material encoding, which happens
    alongside the (now transient) text tower; leaving its 2.2 GB resident for
    the whole process defeats the point of renting them together.
    """
    with _VISION_HOSTS_LOCK:
        dropped = len(_VISION_HOSTS)
        _VISION_HOSTS.clear()
    return dropped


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
        self._preload_error: BaseException | None = None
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

    def preload_layers(self, progress: Callable[[int, int], None] | None = None,
                       should_cancel: Callable[[], None] | None = None) -> None:
        layers = self.model.text.layers
        for i in range(len(layers)):
            if self.streamer.preload_stopped:
                return
            if should_cancel is not None:
                should_cancel()
            if self.streamer.loaded(i):
                continue
            self.streamer.ensure_host(i)
            if progress is not None:
                progress(i + 1, len(layers))
        self.stats["host_layers"] = self.streamer.host_count()

    def start_preload(self, progress: Callable[[int, int], None] | None = None,
                      should_cancel: Callable[[], None] | None = None) -> threading.Thread:
        """Read the 50 layers on a background thread while the first forward runs.

        The encode blocks on the layer it needs (``streamer.hook`` ->
        ``ensure_host``), so the read and the first forward overlap instead of
        the read being a 60 s prefix. The read itself is the disk's ceiling
        (this box: one SATA SSD, ~0.45 GiB/s aggregate at any thread count), so
        hiding it is the only way to stop paying for it — the weights still
        come from one shared pinned copy, nothing is read twice.
        """
        def run() -> None:
            try:
                # the vision tower is read by its own thread: the first encode
                # wants it immediately, and two readers share the queue better
                # than one longer prefix
                threading.Thread(target=self._warm_vision, name="vit-warm",
                                 daemon=True).start()
                self.preload_layers(progress, should_cancel)
                log.info("text tower host read finished: %d/%d layer(s)",
                         self.streamer.host_count(), len(self.model.text.layers))
            except BaseException as exc:
                if self.streamer.preload_stopped or type(exc).__name__ == "JobCancelled":
                    return
                log.exception("text tower host read failed: %r", exc)
                self._preload_error = exc

        thread = threading.Thread(target=run, name=f"te-preload-{self.device}", daemon=True)
        thread.start()
        return thread

    def _warm_vision(self) -> None:
        try:
            _vision_host(self.path, self.index, self.dtype, self.hidden_size)
        except BaseException as exc:
            log.exception("vision tower preload failed: %r", exc)

    def encode(self, input_ids: Sequence[int]) -> torch.Tensor:
        """Token ids -> conditioning states ``[S, hidden]`` in fp32."""
        with torch.inference_mode():
            ids = torch.as_tensor(list(input_ids), dtype=torch.long).view(1, -1)
            embeds = self.model.text.embed(ids).to(self.device)
            try:
                hidden = self.model(embeds, layer_hook=self.streamer.hook)
            finally:
                self.streamer.release()
                # a second encode on the same card starts here: hand the
                # previous forward's cached blocks back first, or the first
                # 466 MB streamed layer dies against the card's WDDM budget
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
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
                # see encode(): leave no cached blocks for the next prompt's
                # streamed layer to run out of room against
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
            return hidden[0].float()

    def encode_prompt_batch(self, requests: Sequence[dict]) -> list[torch.Tensor]:
        """Encode several prompts with **one** pass over the 50-layer tower.

        The tower's weights are streamed from pinned host memory (~466 MB per
        layer), so a per-prompt forward pays that transfer N times for N prompts.
        Here the layer loop is outermost: every layer is uploaded once and then
        applied to each prompt's hidden state before the next layer streams in.
        Per-prompt math is unchanged -- same layer order, same GEMMs, same
        DeepStack adds -- only the upload is shared, so each prompt's context is
        bit-identical to ``encode_prompt`` for that prompt.

        ``requests`` items carry ``{"ids", "spans", "features"}`` (the same three
        ``encode_prompt`` takes).
        """
        tower = self.model.text
        with torch.inference_mode():
            states: list[dict[str, Any]] = []
            for request in requests:
                ids, spans, features = request["ids"], request["spans"], request["features"]
                ids_t = torch.as_tensor(list(ids), dtype=torch.long).view(1, -1)
                embeds = tower.embed(ids_t).to(self.device)
                for span, feature in zip(spans, features):
                    start, size = int(span["index"]), int(span["size"])
                    embeds[0, start:start + size] = feature["merged"].to(self.device)
                seq = embeds.shape[1]
                grids = [feature["grid"] for feature in features]
                position_ids = mrope_position_ids(spans, grids, seq, self.device) if spans else None
                masks, deepstack = (vision_inputs(spans, features, seq, self.device)
                                    if spans else (None, None))
                x = embeds.to(TEXT_COMPUTE_DTYPE)
                if position_ids is None:
                    matrix = tower._rope(x.shape[1], x.device)
                else:
                    matrix = text_rope_matrix(position_ids, tower.head_dim,
                                              tower.rope_theta, x.device)
                states.append({"x": x, "matrix": matrix, "masks": masks, "deepstack": deepstack})
            try:
                for index, layer in enumerate(tower.layers):
                    self.streamer.hook(index, layer)
                    for st in states:
                        st["x"] = layer(st["x"], st["matrix"])
                        deepstack = st["deepstack"]
                        if deepstack is not None and index < len(deepstack):
                            masks = st["masks"]
                            st["x"][masks] = st["x"][masks] + deepstack[index].to(st["x"])
            finally:
                self.streamer.release()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
            return [st["x"][0].float() for st in states]

    def image_features(self, items: Sequence[tuple[tuple, torch.Tensor, str]],
                       progress: Callable[[int, int], None] | None = None) -> tuple[list[dict], dict[str, int]]:
        """ViT outputs per vision block, served from the process cache when it repeats.

        ``items`` pairs a caller-supplied cache key (content + exact pixel
        geometry + block kind) with the pixels and the kind: ``"image"`` takes
        ``[B,H,W,C]``, ``"video"`` a ``[2,H,W,C]`` frame pair. The checkpoint
        identity is folded in here. Every miss of the batch shares one
        vision-tower residency.

        A reference that another card is already encoding is *waited for*, not
        encoded again: three cards preparing three prompts from the same subject
        photo used to push that photo through the ViT three times.
        """
        results: list[dict | None] = [None] * len(items)
        for position, (key, _image, _kind) in enumerate(items, 1):
            results[position - 1] = _VISION_FEATURES.get((self._vision_tag, key))
            if progress is not None:
                progress(position, len(items))
        owned: list[tuple[int, tuple, torch.Tensor, str]] = []
        borrowed: list[tuple[int, tuple, torch.Tensor, str]] = []
        for slot, (key, image, kind) in enumerate(items):
            if results[slot] is not None:
                continue
            if _VISION_FEATURES.begin((self._vision_tag, key)):
                owned.append((slot, key, image, kind))
            else:
                borrowed.append((slot, key, image, kind))
        encoded = 0
        if owned:
            self._encode_images(owned, results)
            encoded += len(owned)
        if borrowed:
            for slot, key, _image, _kind in borrowed:
                event = _VISION_FEATURES.pending((self._vision_tag, key))
                if event is not None:
                    event.wait()
                results[slot] = _VISION_FEATURES.get((self._vision_tag, key))
            retry = [item for item in borrowed if results[item[0]] is None]
            if retry:
                # the owner failed: claim whatever is still missing and do it here
                self._encode_images(retry, results, claim=True)
                encoded += len(retry)
        for slot, (key, _image, _kind) in enumerate(items):
            if results[slot] is None:
                results[slot] = _VISION_FEATURES.get((self._vision_tag, key))
        return results, {"encoded": encoded, "cached": len(items) - encoded}

    def _encode_images(self, misses: list[tuple[int, tuple, torch.Tensor, str]],
                       results: list[dict | None], *, claim: bool = False) -> None:
        with self._vision_lock:
            if claim:
                misses = [item for item in misses
                          if _VISION_FEATURES.begin((self._vision_tag, item[1]))]
                for slot, key, _image, _kind in misses:
                    results[slot] = _VISION_FEATURES.get((self._vision_tag, key))
                misses = [item for item in misses if results[item[0]] is None]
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
                # waiters on another card need to be woken even if this encode
                # died, or they block forever on a reference nobody produced
                for _slot, key, _image, _kind in misses:
                    _VISION_FEATURES.settle((self._vision_tag, key))
                del replica
                if self.device.type == "cuda":
                    # hand the tower's blocks back before the DiT streams in
                    torch.cuda.empty_cache()

    def _run_one(self, replica: torch.nn.Module, image: torch.Tensor, kind: str = "image") -> dict[str, Any]:
        # ComfyUI preprocesses the reference pixels on the host (its embed data
        # is a CPU tensor) and only then moves them to the card. torch's CPU and
        # CUDA bilinear kernels disagree in the last bits on a resize, and the
        # ViT amplifies that, so the resize has to stay on the host too.
        pixels = image.to("cpu", dtype=torch.float32)
        if kind == "video":
            patches, grid = prepare_video_patches(pixels)
        else:
            patches, grid = prepare_vision_patches(pixels)
        dtype = replica.patch_embed.proj.weight.dtype
        merged, deepstack = replica(patches.to(self.device, dtype=dtype), grid.to(self.device))
        merged = merged.detach().to("cpu", copy=True)
        layers = [layer.detach().to("cpu", copy=True) for layer in deepstack]
        grid = grid.to("cpu")
        size = merged.numel() * merged.element_size()
        size += sum(layer.numel() * layer.element_size() for layer in layers)
        return {"merged": merged, "deepstack": layers, "grid": grid, "bytes": size}

    def release_gpu(self) -> None:
        """Send any streaming layer back to host once encoding is done."""
        self.streamer.release()

    def release_host(self) -> None:
        """Dismantle the encoder so none of its 22.7 GB stays pinned.

        The pipeline binds the encoder inside a ``with`` statement; that name
        outlives the block, and every layer parameter points into the streamer's
        pinned buffers, so a plain ``del`` would leave the whole checkpoint
        resident. Shell weights (embed / final norm) are detached the same way.
        The encoder must not be used after this call.
        """
        self.streamer.drop_host()
        self.model.requires_grad_(False)
        for param in self.model.parameters():
            if param.numel():
                param.data = torch.empty(0, dtype=param.dtype, device=param.device)
        for buffer in self.model.buffers():
            if buffer.numel():
                buffer.data = torch.empty(0, dtype=buffer.dtype, device=buffer.device)
