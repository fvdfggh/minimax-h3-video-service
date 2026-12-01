"""Load Qwen3.5-9B donor weights into the ported tower and run it.

The donor checkpoint is the ComfyUI text-encoder export: ``model.language_model.*``
(text tower) + ``model.visual.*`` (vision tower) + ``lm_head``/``mtp`` (drop).
Every projection is INT8 ConvRot, so the tower keeps those int8 and runs the same
W8A8 GEMM as the native 32B text encoder; norms, the depthwise conv, ``A_log`` /
``dt_bias`` are dense, and the int8 embedding table is dequantized to bf16 on the
**host** (it never moves to the card — only the gathered rows do, exactly like the
native tower's ``embed``).

The PK key reads ``donor_layers`` tap layers (HF ``hidden_states`` tuple indices:
0 is the embedding, negative counts from the end) and concatenates them into the
24,576-dim space the Ridge ``R`` was fit on.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import torch

from .checkpoint import CheckpointReader
from .dit import dequant_convrot
from .donor import NUM_LAYERS, DonorTextTower
from .offload import BlockStreamer, adopt_module_state
from .platos_key import PlatosKey, load_token0_sink
from .te import VisionTower, mrope_position_ids, prepare_video_patches, prepare_vision_patches
from .te_runtime import _VISION_FEATURES
from .te_tokenizer import EXTRA_TOKENS
from .tensor_index import CheckpointIndex, read_index
from .weights import assign_param, get_module, materialize

log = logging.getLogger(__name__)

LM_PREFIX = "model.language_model."
VIS_PREFIX = "model.visual."


def resolve_taps(donor_layers: tuple[int, ...] | list[int], num_layers: int) -> tuple[int, ...]:
    """``donor_layers`` (hidden_states indices, negatives from the end) -> absolute."""
    length = num_layers + 1
    return tuple(int(i) if int(i) >= 0 else length + int(i) for i in donor_layers)


def _assign_dense(owner: torch.nn.Module, param: str, value: torch.Tensor) -> None:
    """Assign a dense checkpoint tensor in the module's own dtype.

    Norms / the depthwise conv / A_log are stored bf16, but the tower may run
    fp16 (sm_75): copying the raw tensor leaves e.g. a bf16 conv weight under an
    fp16 activation and the first conv1d raises a scalar-type mismatch.
    """
    current = getattr(owner, param, None)
    if isinstance(current, torch.Tensor) and current.dtype != value.dtype:
        value = value.to(current.dtype)
    assign_param(owner, param, value)


def _assign_lm_into(
    owner_root: torch.nn.Module,
    rel: str,
    key: str,
    info: Any,
    reader: CheckpointReader,
    keys: set[str],
    device: str | torch.device,
    stats: dict[str, Any],
) -> None:
    """Assign one ``model.language_model.<rel>`` tensor into ``owner_root``'s subtree.

    ``rel`` is relative to the owner: for the shell it is ``norm.weight`` etc.;
    for a streamed block it is already stripped of ``layers.<i>.``. An int8
    projection (``weight`` next to a ``weight_scale``) keeps its W8A8 tensors;
    everything else (norms, the depthwise conv, ``A_log``) is dense.
    """
    scale_key = f"{key[: -len('weight')]}weight_scale"
    if rel.endswith(".weight") and scale_key in keys:
        base = rel[: -len("weight")].rstrip(".")
        module = get_module(owner_root, base)
        if not hasattr(module, "load_int8"):
            raise TypeError(f"{key}: int8 tensor targets a module without load_int8")
        weight = materialize(reader.tensor(key), device)
        scale = materialize(reader.tensor(scale_key), device).float()
        module.load_int8(weight, scale, dict(info.quant or {}))
        stats["int8"] += 1
        stats["bytes"] += weight.numel() + scale.numel() * 4
        return
    base, _, param = rel.rpartition(".")
    owner = get_module(owner_root, base) if base else owner_root
    value = materialize(reader.tensor(key), device)
    _assign_dense(owner, param, value)
    stats["dense"] += 1
    stats["bytes"] += value.numel() * value.element_size()


def load_donor_shell(
    tower: DonorTextTower,
    path: str | Path,
    *,
    index: CheckpointIndex | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Assign everything *outside* ``layers.*``: the int8 embedding table and the
    final norm. The 32 transformer blocks are streamed layer by layer by the
    ``BlockStreamer`` (one pinned host copy shared across cards), so they are not
    read here -- only the block shells exist until the streamer loads them.
    """
    path = Path(path)
    index = index or read_index(path)
    keys = set(index.tensors)
    stats: dict[str, Any] = {"int8": 0, "dense": 0, "embed": None, "bytes": 0}
    with CheckpointReader(path) as reader:
        for key in index.tensors:
            if not key.startswith(LM_PREFIX):
                continue
            rel = key[len(LM_PREFIX):]
            if rel.startswith("layers."):
                continue
            if rel.endswith(".comfy_quant") or rel.endswith(".weight_scale"):
                continue
            info = index.tensors[key]
            if rel == "embed_tokens.weight":
                quant = dict(info.quant or {})
                weight = materialize(reader.tensor(key), device)
                scale = materialize(reader.tensor(f"{LM_PREFIX}embed_tokens.weight_scale"), device)
                group = int(quant.get("convrot_groupsize") or 256)
                if quant.get("convrot"):
                    table = dequant_convrot(weight, scale, group)
                else:
                    table = weight.float() * scale.float()
                assign_param(tower.embed_tokens, "weight", table.to(torch.bfloat16))
                stats["embed"] = tuple(table.shape)
                stats["bytes"] += table.numel() * 2
                continue
            _assign_lm_into(tower, rel, key, info, reader, keys, device, stats)
    return stats


def _load_donor_layer(
    tower: DonorTextTower,
    path: str | Path,
    index: CheckpointIndex,
    layer_idx: int,
    *,
    device: str | torch.device = "cpu",
    stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fill block ``layer_idx`` from ``model.language_model.layers.<i>.*``.

    Called by the ``BlockStreamer`` on the host (``device='cpu'``); the streamer
    then pins the block's tensors into one flat buffer and uploads it per forward.
    """
    path = Path(path)
    keys = set(index.tensors)
    stats = stats if stats is not None else {"int8": 0, "dense": 0, "bytes": 0}
    layer = tower.layers[layer_idx]
    prefix = f"{LM_PREFIX}layers.{layer_idx}."
    with CheckpointReader(path) as reader:
        for key in index.tensors:
            if not key.startswith(prefix):
                continue
            rel = key[len(prefix):]
            if rel.endswith(".comfy_quant") or rel.endswith(".weight_scale"):
                continue
            _assign_lm_into(layer, rel, key, index.tensors[key], reader, keys,
                            device, stats)
    return stats


def _int8ify_vision(tower: VisionTower, dtype: torch.dtype) -> int:
    """Swap the ViT's dense ``nn.Linear`` layers for the INT8 ConvRot Linear.

    The donor ViT ships qkv/proj/fc1/fc2 as INT8 ConvRot. Dequantizing them to
    dense weights (the old path) threw away the sm_75 INT8 tensor cores and made
    the ViT the dominant encode cost; keeping them INT8 runs it W8A8 like the
    text tower. Patch-embed (Conv3d), norms and the position table stay dense.
    """
    from .dit import Linear

    swapped = 0

    def walk(parent: torch.nn.Module) -> None:
        nonlocal swapped
        for name, child in list(parent.named_children()):
            if isinstance(child, torch.nn.Linear):
                setattr(parent, name, Linear(child.in_features, child.out_features,
                                             child.bias is not None, dtype, init=False))
                swapped += 1
            else:
                walk(child)

    walk(tower)
    return swapped


def load_donor_vision(
    tower: VisionTower,
    path: str | Path,
    *,
    index: CheckpointIndex | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load the donor ViT: int8 qkv/proj/fc projections stay INT8 (W8A8).

    The donor vision tower mirrors ``VisionTower`` exactly (27 blocks, hidden
    1152, patch 16, merge 2, out 4096) but stores the block projections INT8
    ConvRot; patch-embed, position table, norms and merger are dense BF16.
    """
    path = Path(path)
    index = index or read_index(path)
    keys = set(index.tensors)
    stats: dict[str, Any] = {"int8": 0, "dense": 0, "bytes": 0}
    with CheckpointReader(path) as reader:
        for key in index.tensors:
            if not key.startswith(VIS_PREFIX):
                continue
            rel = key[len(VIS_PREFIX):]
            if rel.endswith(".comfy_quant") or rel.endswith(".weight_scale"):
                continue
            info = index.tensors[key]
            scale_key = f"{VIS_PREFIX}{rel[: -len('weight')]}weight_scale"
            if rel.endswith(".weight") and scale_key in keys:
                base = rel[: -len("weight")].rstrip(".")
                module = get_module(tower, base)
                weight = materialize(reader.tensor(key), device)
                scale = materialize(reader.tensor(scale_key), device)
                quant = dict(info.quant or {})
                if hasattr(module, "load_int8"):
                    module.load_int8(weight, scale.float(), quant)
                    stats["int8"] += 1
                    stats["bytes"] += weight.numel() + scale.numel() * 4
                    continue
                group = int(quant.get("convrot_groupsize") or 64)
                dense = dequant_convrot(weight, scale.float(), group)
                with torch.no_grad():
                    module.weight.copy_(dense.to(module.weight.dtype))
                stats["int8"] += 1
                stats["bytes"] += dense.numel() * module.weight.element_size()
                continue
            base, _, param = rel.rpartition(".")
            owner = get_module(tower, base) if base else tower
            value = materialize(reader.tensor(key), device)
            _assign_dense(owner, param, value)
            stats["dense"] += 1
            stats["bytes"] += value.numel() * value.element_size()
    return stats


#: One canonical CPU copy of the donor ViT per checkpoint, shared read-only by
#: every replica -- the same unification the native tower uses (``_VISION_HOSTS``).
#: Each image encode borrows the host pointers into a private meta shell, uploads
#: it, and drops it, so three cards never read or hold the ViT three times.
_DONOR_VISION_HOSTS: dict[str, torch.nn.Module] = {}
_DONOR_VISION_LOCK = threading.Lock()


def _donor_vision_host(path: str | Path, index: CheckpointIndex,
                       dtype: torch.dtype) -> torch.nn.Module:
    key = str(Path(path).resolve())
    with _DONOR_VISION_LOCK:
        host = _DONOR_VISION_HOSTS.get(key)
        if host is None:
            tower = VisionTower(4096, dtype=dtype, deepstack_visual_indexes=())
            _int8ify_vision(tower, dtype)
            load_donor_vision(tower, path, index=index, device="cpu")
            tower.eval().requires_grad_(False)
            _DONOR_VISION_HOSTS[key] = host = tower
            log.info("donor vision tower loaded: host, %d blocks",
                     len(tower.blocks))
        return host


def release_donor_vision_hosts() -> int:
    """Drop every cached donor vision tower once no encode is using one."""
    with _DONOR_VISION_LOCK:
        dropped = len(_DONOR_VISION_HOSTS)
        _DONOR_VISION_HOSTS.clear()
    return dropped


def _donor_vision_replica(host: torch.nn.Module, dtype: torch.dtype) -> torch.nn.Module:
    """A meta shell that adopts ``host``'s pointers; the caller uploads it once."""
    with torch.device("meta"):
        replica = VisionTower(4096, dtype=dtype, deepstack_visual_indexes=())
        _int8ify_vision(replica, dtype)
    adopt_module_state(host, replica, label="donor vision tower")
    return replica


class DonorTextEncoder:
    """Qwen3.5-9B donor + Plato's Key: prompt -> native 5120-dim conditioning."""

    def __init__(
        self,
        donor_path: str | Path,
        key_path: str | Path,
        tokenizer_dir: str | Path,
        *,
        qwen_tokenizer_dir: str | Path | None = None,
        sink_path: str | Path | None = None,
        device: str | torch.device = "cuda:0",
        # sm_75 (T10) has no bf16 tensor cores; fp16 does. Every dense op in the
        # tower therefore runs in fp16, while the INT8 projections keep W8A8.
        compute_dtype: torch.dtype = torch.float16,
        num_layers: int = NUM_LAYERS,
        use_te_lora: bool = True,
        host_donor: "DonorTextEncoder | None" = None,
    ) -> None:
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        self.compute_dtype = compute_dtype
        self.path = Path(donor_path)
        self.index = read_index(self.path)
        # shell only: the int8 embedding table (~2 GB, host) and the final norm.
        # The 32 transformer blocks stay unloaded until the BlockStreamer reads
        # them, exactly like the native tower -- one pinned host copy per block,
        # shared read-only by every replica that adopts this anchor.
        self.tower = DonorTextTower(dtype=compute_dtype, num_layers=num_layers)
        self.stats = load_donor_shell(self.tower, self.path, index=self.index)
        self.tower.eval().requires_grad_(False)
        self.tower.embed_tokens.to("cpu")
        self._layer_stats: dict[str, Any] = {"int8": 0, "dense": 0, "bytes": 0}
        self.streamer = BlockStreamer(self.device, self.tower.layers, self._load_layer)
        #: replica adoption: a second card points its block shells at the
        #: anchor's pinned host tensors instead of reading the 9 GB again
        self.adopted_layers = 0
        donor_streamer = getattr(host_donor, "streamer", None)
        if donor_streamer is not None:
            self.adopted_layers = self.streamer.adopt_host(donor_streamer)
            log.info("adopted %d donor layer(s) from %s", self.adopted_layers,
                     getattr(host_donor, "device", "?"))
        self.key = PlatosKey.load(key_path)
        self.sink = load_token0_sink(sink_path) if sink_path else None
        self.taps = resolve_taps(self.key.donor_layers, num_layers)
        from transformers import Qwen2TokenizerFast

        self.tokenizer = Qwen2TokenizerFast.from_pretrained(str(tokenizer_dir))
        # The H3 prompt plan emits ADDITIONAL special ids (<d>=151669 ...) that
        # the released Qwen vocab does not carry. Re-create the same extension
        # here, or convert_ids_to_tokens returns None for those ids and the
        # forced-text segmentation crashes on the first <d> line.
        self.qwen_tok = (Qwen2TokenizerFast.from_pretrained(str(qwen_tokenizer_dir))
                         if qwen_tokenizer_dir else None)
        if self.qwen_tok is not None:
            self.qwen_tok.add_special_tokens(
                {"additional_special_tokens": list(EXTRA_TOKENS)})
            found = {t: self.qwen_tok.convert_tokens_to_ids(t) for t in EXTRA_TOKENS}
            if found != EXTRA_TOKENS:
                raise ValueError(
                    f"donor qwen tokenizer id mismatch for H3 extra tokens: {found}")
        # the donor's own ViT: same Qwen3-VL shape as the native tower, no
        # DeepStack on this donor. It is a process-wide *host* tower shared by
        # every replica (``_DONOR_VISION_HOSTS``); each image encode borrows it
        # into a private meta shell, so this attribute is read-only here.
        self.vision = _donor_vision_host(self.path, self.index, compute_dtype)
        self.vision_stats: dict[str, Any] = {}
        self._vision_tag = (str(self.path.resolve()), self.path.stat().st_mtime_ns,
                            "donor")
        self._vision_lock = threading.Lock()
        # donor special-token ids (the donor vocab differs from the H3 Qwen3-VL ids)
        self.vis_start_id = self.tokenizer.convert_tokens_to_ids("<|vision_start|>")
        self.vis_end_id = self.tokenizer.convert_tokens_to_ids("<|vision_end|>")
        self._lora_handles: list = []
        if use_te_lora:
            self._install_te_lora()

    def _load_layer(self, i: int, layer: torch.nn.Module) -> None:
        """BlockStreamer host-read hook: fill block ``i`` from the checkpoint."""
        _load_donor_layer(self.tower, self.path, self.index, i,
                          device="cpu", stats=self._layer_stats)

    # ------------------------------------------------------------------
    # bundled TE LoRA (rank-32, hook on LM linears; never merged into int8)
    # ------------------------------------------------------------------
    def _install_te_lora(self) -> None:
        scale = float(self.key.te_lora_scale)
        for name, (a, b) in self.key.te_lora.items():
            module = get_module(self.tower, name)
            a = a.to(self.device)
            b = b.to(self.device)

            def hook(_module, inp, out, a=a, b=b, scale=scale):
                x = inp[0]
                delta = (x.to(a.dtype) @ a.t()) @ b.t()
                return out + (delta.to(out.dtype) * scale)

            self._lora_handles.append(module.register_forward_hook(hook))

    def remove_te_lora(self) -> None:
        for handle in self._lora_handles:
            handle.remove()
        self._lora_handles.clear()

    # ------------------------------------------------------------------
    # bundled vision LoRA (rank-16, hook on the ViT block linears)
    # ------------------------------------------------------------------
    def _install_vis_lora(self, tower: torch.nn.Module) -> list:
        """Register the bundled vision LoRA on a *card replica* of the ViT.

        The host tower (``self.vision``) is shared and never runs, so its hooks
        would never fire; the encode builds a private shell each batch and the
        LoRA rides on that shell, exactly as the donor VLM applied it.
        """
        handles: list = []
        scale = float(self.key.vis_lora_scale)
        for name, (a, b) in self.key.vis_lora.items():
            rel = name[len("visual."):] if name.startswith("visual.") else name
            module = get_module(tower, rel)
            a = a.to(self.device)
            b = b.to(self.device)

            def hook(_module, inp, out, a=a, b=b, scale=scale):
                x = inp[0]
                delta = (x.to(a.dtype) @ a.t()) @ b.t()
                return out + (delta.to(out.dtype) * scale)

            handles.append(module.register_forward_hook(hook))
        return handles

    # ------------------------------------------------------------------
    # forced Qwen-token segmentation: 1 donor grid row per native Qwen token
    # ------------------------------------------------------------------
    def _donor_sub(self, piece: str) -> list[int]:
        sub = self.tokenizer(piece, add_special_tokens=False)["input_ids"]
        if not sub:
            alt = piece if not piece or piece[0].isspace() else " " + piece
            sub = self.tokenizer(alt, add_special_tokens=False)["input_ids"]
        return sub or [self.tokenizer.pad_token_id or 0]

    def _forced_qwen_ids(self, text: str) -> tuple[list[int], list[int], list[int]]:
        enc = self.qwen_tok(text, add_special_tokens=False, return_offsets_mapping=True)
        qwen_ids = list(enc["input_ids"])
        offsets = enc["offset_mapping"]
        donor_ids: list[int] = []
        last: list[int] = []
        for qid, (start, end) in zip(qwen_ids, offsets):
            if end > start:
                piece = text[start:end]
            else:
                piece = self.qwen_tok.convert_tokens_to_string([self.qwen_tok.convert_ids_to_tokens(qid)])
            donor_ids.extend(self._donor_sub(piece))
            last.append(len(donor_ids) - 1)
        return qwen_ids, donor_ids, last

    def text_ids(self, text: str) -> list[int]:
        """Native Qwen ids when a Qwen tokenizer is loaded, else donor ids."""
        tok = self.qwen_tok or self.tokenizer
        return tok(text, add_special_tokens=False)["input_ids"]

    def _forward(self, ids: list[int], tap_indices: tuple[int, ...]) -> torch.Tensor:
        self._ensure_resident()
        with torch.inference_mode():
            ids_t = torch.as_tensor(ids, dtype=torch.long).view(1, -1)
            embeds = self.tower.embed(ids_t).to(self.device, self.compute_dtype)
            try:
                return self.tower(embeds, layer_hook=self.streamer.hook,
                                  tap_indices=tap_indices)
            finally:
                self.streamer.release()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

    def encode_text(self, text: str) -> torch.Tensor:
        """Raw prompt text -> ``[T, 5120]`` fp32 conditioning, one row per Qwen token."""
        if self.qwen_tok is not None:
            _qwen_ids, donor_ids, last = self._forced_qwen_ids(text)
            taps = self._forward(donor_ids, self.taps)  # [1, Sd, K*4096]
            sel = taps[0][torch.as_tensor(last, device=taps.device)]
        else:
            ids = self.tokenizer(text, add_special_tokens=False)["input_ids"] or [self.tokenizer.pad_token_id or 0]
            sel = self._forward(ids, self.taps)[0]  # [Sd, K*4096]
        cond = self.key.apply(sel.float())  # [T, 5120]
        if self.sink is not None and cond.shape[0] > 0:
            cond[0] = self.sink.to(cond.dtype)
        return cond

    def tap_states(self, text: str) -> torch.Tensor:
        """All ``num_layers+1`` hidden states (donor tokenization): ``[S, L+1, 4096]``."""
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"] or [self.tokenizer.pad_token_id or 0]
        all_taps = self._forward(ids, tuple(range(len(self.tower.layers) + 1)))
        return all_taps[0].float().reshape(all_taps.shape[1], -1, 4096)

    # ------------------------------------------------------------------
    # service contract: native Qwen ids -> [S, 5120] fp32 conditioning
    # ------------------------------------------------------------------
    def encode(self, input_ids) -> torch.Tensor:
        """Native Qwen token ids -> ``[S, 5120]`` fp32, one row per input id.

        Forced segmentation re-tokenizes each Qwen piece with the donor so every
        Qwen token boundary is an exact donor boundary; the donor hidden state at
        the last sub-token of each piece becomes that row, then PK projects it.
        """
        qwen_ids = list(input_ids)
        if self.qwen_tok is None:
            sel = self._forward(qwen_ids, self.taps)[0]
        else:
            donor_ids: list[int] = []
            last: list[int] = []
            for qid in qwen_ids:
                piece = self.qwen_tok.convert_tokens_to_string([self.qwen_tok.convert_ids_to_tokens(qid)])
                donor_ids.extend(self._donor_sub(piece))
                last.append(len(donor_ids) - 1)
            taps = self._forward(donor_ids, self.taps)
            sel = taps[0][torch.as_tensor(last, device=taps.device)]
        cond = self.key.apply(sel.float())
        if self.sink is not None and cond.shape[0] > 0:
            cond[0] = self.sink.to(cond.dtype)
        return cond

    # ------------------------------------------------------------------
    # vision: donor ViT -> merged tokens (text-width 4096) for the decoder
    # ------------------------------------------------------------------
    def image_features(self, items, progress=None):
        """Encode each reference/keystream block with the donor ViT.

        ``items`` is ``(cache_key, pixels, kind)``; ``kind`` is ``"image"``
        (``[B,H,W,C]``) or ``"video"`` (``[2,H,W,C]``). This is the *unified*
        path: features live in the same process-wide ``_VISION_FEATURES`` cache
        the native ViT uses (keyed by donor checkpoint + image), so a reference
        another card is already encoding is waited for rather than pushed
        through the ViT again, and a repeated reference never pays twice.
        """
        tag = self._vision_tag
        results: list[dict | None] = [None] * len(items)
        for position, (key, _image, _kind) in enumerate(items, 1):
            results[position - 1] = _VISION_FEATURES.get((tag, key))
            if progress is not None:
                progress(position, len(items))
        owned: list[tuple[int, tuple, torch.Tensor, str]] = []
        borrowed: list[tuple[int, tuple, torch.Tensor, str]] = []
        for slot, (key, image, kind) in enumerate(items):
            if results[slot] is not None:
                continue
            if _VISION_FEATURES.begin((tag, key)):
                owned.append((slot, key, image, kind))
            else:
                borrowed.append((slot, key, image, kind))
        encoded = 0
        if owned:
            self._encode_images(owned, results)
            encoded += len(owned)
        if borrowed:
            for slot, key, _image, _kind in borrowed:
                event = _VISION_FEATURES.pending((tag, key))
                if event is not None:
                    event.wait()
                results[slot] = _VISION_FEATURES.get((tag, key))
            retry = [item for item in borrowed if results[item[0]] is None]
            if retry:
                # the owner failed: claim whatever is still missing and do it here
                self._encode_images(retry, results, claim=True)
                encoded += len(retry)
        for slot, (key, _image, _kind) in enumerate(items):
            if results[slot] is None:
                results[slot] = _VISION_FEATURES.get((tag, key))
        return results, {"encoded": encoded, "cached": len(items) - encoded}

    def _encode_images(self, misses, results, *, claim: bool = False) -> None:
        tag = self._vision_tag
        with self._vision_lock:
            if claim:
                misses = [item for item in misses
                          if _VISION_FEATURES.begin((tag, item[1]))]
                for slot, key, _image, _kind in misses:
                    results[slot] = _VISION_FEATURES.get((tag, key))
                misses = [item for item in misses if results[item[0]] is None]
            if not misses:
                return
            host = _donor_vision_host(self.path, self.index, self.compute_dtype)
            # the shell is meta-built and adopts the shared host pointers; the
            # upload below is the only card copy, dropped once the batch encodes
            replica = _donor_vision_replica(host, self.compute_dtype)
            handles = self._install_vis_lora(replica)
            try:
                replica.to(self.device)
                with torch.inference_mode():
                    for slot, key, image, kind in misses:
                        feature = self._run_one(replica, image, kind)
                        _VISION_FEATURES.put((tag, key), feature)
                        results[slot] = feature
            finally:
                for handle in handles:
                    handle.remove()
                # waiters on another card need to be woken even if this encode
                # died, or they block forever on a reference nobody produced
                for _slot, key, _image, _kind in misses:
                    _VISION_FEATURES.settle((tag, key))
                del replica
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()

    def _run_one(self, replica: torch.nn.Module, image: torch.Tensor, kind: str) -> dict:
        # resize/normalize stays on the host, matching the native ViT path
        pixels = image.to("cpu", dtype=torch.float32)
        if kind == "video":
            patches, grid = prepare_video_patches(pixels)
        else:
            patches, grid = prepare_vision_patches(pixels)
        dtype = replica.patch_embed.proj.weight.dtype
        with torch.inference_mode():
            merged, deepstack = replica(patches.to(self.device, dtype=dtype),
                                        grid.to(self.device))
        merged = merged.detach().to("cpu", copy=True)
        layers = [layer.detach().to("cpu", copy=True) for layer in deepstack]
        grid = grid.to("cpu")
        size = merged.numel() * merged.element_size()
        size += sum(layer.numel() * layer.element_size() for layer in layers)
        return {"merged": merged, "deepstack": layers, "grid": grid, "bytes": size}

    # ------------------------------------------------------------------
    # forced-Qwen segmentation over the native ids, with vision runs spliced
    # ------------------------------------------------------------------
    def _donor_piece(self, qwen_id: int) -> list[int]:
        piece = self.qwen_tok.convert_tokens_to_string([self.qwen_tok.convert_ids_to_tokens(qwen_id)])
        return self._donor_sub(piece)

    def _donor_positions(self, units, device: torch.device) -> torch.Tensor:
        """Donor-domain ``(3, S)`` mRoPE positions (Qwen3.5 ``get_rope_index``).

        Text runs advance all three axes together; each image group gets the
        donor's ``(T,H,W)`` grid layout and advances the running position by
        ``max(H,W)//merge`` -- the exact rule the donor VLM applies, but over the
        forced-segmented (donor) token sequence rather than the Qwen one.
        """
        merge = self.vision.spatial_merge_size
        segments = []
        cursor = 0
        for kind, value in units:
            if kind == "text":
                n = int(value)
                seg = torch.arange(n, device=device, dtype=torch.long).view(1, -1).expand(3, -1)
                segments.append(seg + cursor)
                cursor += n
            else:
                t, h, w = (int(v) for v in value.reshape(-1).tolist())
                lt, lh, lw = t, h // merge, w // merge
                pt = torch.arange(lt, device=device, dtype=torch.long)
                ph = torch.arange(lh, device=device, dtype=torch.long) + cursor
                pw = torch.arange(lw, device=device, dtype=torch.long) + cursor
                tg, hg, wg = torch.meshgrid(pt, ph, pw, indexing="ij")
                vp = torch.stack([tg, hg, wg], dim=0).reshape(3, -1)
                vp[0] = vp[0] + cursor
                segments.append(vp)
                cursor += max(h, w) // merge
        return torch.cat(segments, dim=1)

    def _assemble(self, ids, spans, features):
        """Native ids + spans -> donor slots, mRoPE units and per-id row specs.

        ``row_specs[i]`` is ``(kind, donor_index)``: ``kind`` picks the text or
        vision projection, ``donor_index`` is the donor-sequence row to read.
        """
        n = len(ids)
        slots: list[tuple] = []          # ("tok", id) | ("img", merged, row)
        units: list[tuple] = []          # ("text", count) | ("image", grid)
        row_specs: list[tuple | None] = [None] * n
        cursor = 0

        def text_run(lo: int, hi: int) -> None:
            nonlocal cursor
            count = 0
            for i in range(lo, hi):
                subs = self._donor_piece(ids[i])
                for token in subs:
                    slots.append(("tok", token))
                row_specs[i] = ("text", cursor + len(subs) - 1)
                cursor += len(subs)
                count += len(subs)
            if count:
                units.append(("text", count))

        prev = 0
        for span, feature in zip(spans, features):
            start, size = int(span["index"]), int(span["size"])
            # plain text just before the vision block, then <|vision_start|>
            text_run(prev, start - 1)
            row_specs[start - 1] = ("vision", cursor)
            slots.append(("tok", self.vis_start_id))
            units.append(("text", 1))
            cursor += 1
            # the size merged ViT tokens replace the image_pad run one-for-one
            merged, grid = feature["merged"], feature["grid"]
            units.append(("image", grid))
            for j in range(size):
                row_specs[start + j] = ("vision", cursor)
                slots.append(("img", merged, j))
                cursor += 1
            # <|vision_end|>
            row_specs[start + size] = ("vision", cursor)
            slots.append(("tok", self.vis_end_id))
            units.append(("text", 1))
            cursor += 1
            prev = start + size + 1
        text_run(prev, n)
        if any(spec is None for spec in row_specs):
            raise ValueError("uncovered prompt positions: spans do not tile the ids")
        return slots, units, row_specs

    def encode_prompt(self, ids, spans, features) -> torch.Tensor:
        """Native ids (+ spans/vision) -> ``[len(ids), 5120]`` fp32 conditioning.

        The donor VLM runs end-to-end: text sub-tokens and the donor ViT's merged
        tokens share one decoder pass; text rows take the text key, the whole
        vision block (``<|vision_start|>`` + image tokens + ``<|vision_end|>``)
        takes the vision key, matching how the PK key was calibrated.
        """
        if not spans or self.key.vision is None:
            return self.encode(ids)
        self._ensure_resident()
        slots, units, row_specs = self._assemble(ids, spans, features)
        id_tensor = torch.tensor(
            [(slot[1] if slot[0] == "tok" else 0) for slot in slots], dtype=torch.long)
        embeds = self.tower.embed(id_tensor)  # host fp32 [S, 4096]
        for position, slot in enumerate(slots):
            if slot[0] == "img":
                embeds[position] = slot[1][slot[2]].to(embeds.dtype)
        embeds = embeds.to(self.device, self.compute_dtype).unsqueeze(0)
        position_ids = self._donor_positions(units, self.device)  # (3, S)
        with torch.inference_mode():
            try:
                hidden = self.tower(embeds, layer_hook=self.streamer.hook,
                                    position_ids=position_ids,
                                    tap_indices=self.taps)[0]
            finally:
                self.streamer.release()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
        # Two batched PK projections instead of one per row: ``key.apply`` stages
        # the 503 MB fp32 Ridge matrix on every call (it lives on the host), so a
        # row-by-row loop for a 3k-token prompt means ~1.5 TB of PCIe traffic.
        cond = torch.empty(len(row_specs), self.key.target_dim,
                           dtype=torch.float32, device=hidden.device)
        for kind_flag, want_vision in (("text", False), ("vision", True)):
            picks = torch.tensor([i for i, (kind, _) in enumerate(row_specs)
                                  if kind == kind_flag],
                                 device=hidden.device, dtype=torch.long)
            if picks.numel() == 0:
                continue
            donor = torch.tensor([row_specs[int(i)][1] for i in picks.tolist()],
                                 device=hidden.device, dtype=torch.long)
            cond[picks] = self.key.apply(hidden[donor].float(), vision=want_vision)
        if self.sink is not None and cond.shape[0] > 0:
            cond[0] = self.sink.to(cond.dtype)
        return cond


    def encode_prompt_batch(self, requests) -> list[torch.Tensor]:
        return [self.encode_prompt(r["ids"], r.get("spans", []), r.get("features", [])) for r in requests]

    # ------------------------------------------------------------------
    # residency: the block streamer keeps only one layer on the card at a
    # time; the pinned host copy is shared across replicas (native semantics)
    # ------------------------------------------------------------------
    def _ensure_resident(self) -> None:
        # the blocks are streamed per layer by ``streamer.hook``; only the tiny
        # final norm stays on the card. The ViT is a shared host tower and is
        # borrowed into a per-encode replica in ``_encode_images``.
        if self.device.type != "cuda":
            return
        if self.tower.norm.weight.device != self.device:
            self.tower.norm.to(self.device)

    def release_gpu(self) -> None:
        self.streamer.release_all()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def release_host(self) -> None:
        """Dismantle the encoder so no pinned host copy survives on this card.

        The blocks live in the streamer's pinned buffers and the int8 embedding
        table is ~2 GB of host memory; both must be detached, not merely dropped,
        or a lingering reference to the module keeps them resident. ``release()``
        only points the weights back at host; ``drop_host`` hands the pages back.
        The shared host vision tower is released by the pool when the last
        encode exits (``release_donor_vision_hosts``), not here.
        """
        self.streamer.drop_host()
        for param in self.tower.parameters():
            if param.numel():
                param.data = torch.empty(0, dtype=param.dtype, device=param.device)
        for buffer in self.tower.buffers():
            if buffer.numel():
                buffer.data = torch.empty(0, dtype=buffer.dtype, device=buffer.device)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def preload_layers(self, progress=None, should_cancel=None) -> None:
        """Read every block into the pinned host copy (idempotent)."""
        layers = self.tower.layers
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

    def start_preload(self, progress=None, should_cancel=None) -> threading.Thread:
        """Read the 32 blocks on a background thread while the first encode runs.

        The encode blocks on the layer it needs (``streamer.hook`` ->
        ``ensure_host``), so the ~9 GB host read overlaps the first forward
        instead of being a serial prefix -- and the result is the one pinned copy
        every replica card then adopts.
        """
        def run() -> None:
            try:
                self.preload_layers(progress, should_cancel)
                log.info("donor text tower host read finished: %d/%d layer(s)",
                         self.streamer.host_count(), len(self.tower.layers))
            except BaseException as exc:
                if self.streamer.preload_stopped or type(exc).__name__ == "JobCancelled":
                    return
                log.exception("donor text tower host read failed: %r", exc)

        thread = threading.Thread(target=run, name=f"donor-preload-{self.device}",
                                  daemon=True)
        thread.start()
        return thread

    def host_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for name, p in self.tower.named_parameters()
                   if name.startswith("layers."))

