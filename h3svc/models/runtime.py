"""Process-wide model bundle: every checkpoint is loaded once and reused.

The DiT stays in host memory and streams through the GPU a block at a time
(CPU offload); both VAEs live in host memory too and only the decoder is moved
onto the card for a decode (``to_compute`` / ``to_host``), never parked in VRAM
between jobs. They survive an idle release as a parked ``VAEBundle`` -- the
director's ``vae_pool.park_all`` contract -- so the next decode is an H2D, not
a checkpoint re-read. Jobs share one bundle and only the DiT changes when the
caller asks for a different checkpoint variant.

The text tower is deliberately *not* part of the bundle: pass 1 and pass 2 read
the same encoded ``context``, so it is rented for the prompt encode and dropped
as soon as no encode is in flight (``text_encoding``). Keeping it around for
the sampling passes pinned 22.7 GB of host RAM for nothing.
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import torch

from ..config import ServiceConfig
from ..materials import MaterialLatentCache
from .audio_vae import AudioVAE, load_audio_vae
from .dit_runtime import OffloadDiT, pick_dtype
from .lora import resolve_files
from .offload import adopt_module_state
from .plans import build_file_plan
from .specs import CHECKPOINT_SPECS, CheckpointSpec
from .te_runtime import OffloadTextEncoder
from .te_tokenizer import PromptTokenizer
from .tensor_index import CheckpointIndex, read_index
from .upscaler import LatentUpscaler
from .video_vae import VideoVAE, load_sol_vae, load_video_vae

log = logging.getLogger(__name__)

DIT_MODELS = {"ref2va": "dit_ref2va", "fl2va": "dit_fl2va", "hybrid": "dit_hybrid"}
SPECS = {spec.key: spec for spec in CHECKPOINT_SPECS}

LoadStage = Callable[[str, float], None]

#: One host-side latent cache for the whole process, not one per card: the same
#: reference image used by several replicas should only be VAE-encoded once.
#: Entries are keyed by content hash + canvas + fit, so a different upload or a
#: different checkpoint (via the cache tag) cannot collide.
_MATERIAL_CACHE = MaterialLatentCache()


def configure_material_cache(entries: int, max_bytes: int) -> None:
    _MATERIAL_CACHE.configure(entries, max_bytes)


def flush_host_cache() -> None:
    """Return freed pinned host blocks to the OS.

    PyTorch's pinned allocator keeps freed blocks cached, so dropping the
    tensors alone leaves the pages committed (measured: 58.6 GB stayed resident
    after an 18 GB DiT + 23 GB text tower bundle was released). The flush only
    drops blocks nothing references, so live host tensors on other replicas are
    untouched.
    """
    started = time.monotonic()
    gc.collect()
    flush = getattr(torch._C, "_host_emptyCache", None)
    if flush is not None:
        try:
            flush()
        except Exception:
            log.exception("flushing the pinned host cache failed")
    log.info("pinned host cache flushed in %.1fs", time.monotonic() - started)


def clear_material_cache() -> int:
    """Drop every host-side encoded latent; returns how many entries went."""
    return _MATERIAL_CACHE.clear()


@dataclass
class ModelBundle:
    config: ServiceConfig
    model: str
    dit: OffloadDiT
    tokenizer: PromptTokenizer
    video_vae: VideoVAE
    audio_vae: AudioVAE
    fingerprints: dict[str, dict[str, Any]]
    #: normalized ``(absolute path, strength)`` pairs merged into this DiT;
    #: ``None`` in the request means the service default, which still shows here
    lora: tuple[tuple[str, float], ...] = ()

    @property
    def device(self) -> torch.device:
        return torch.device(self.config.device)


def lora_signature(loras: Any) -> tuple[tuple[str, float], ...]:
    """Identity of a LoRA set: resolved paths + strengths, in order."""
    return tuple((str(Path(path).resolve()), float(strength))
                 for path, strength in (loras or ()))


@dataclass
class ModelIdentity:
    """What a request needs to key its cache before any weight is read.

    ``fingerprints`` and ``dtype`` are exactly what ``ModelBundle`` reports, so
    segment keys are unchanged; only the 18 GB DiT read is skipped.
    """

    model: str
    fingerprints: dict[str, dict[str, Any]]
    dtype: str


@dataclass
class VAEBundle:
    """Decode-only bundle: what ``decode_latents`` actually touches.

    A replica that only decodes never needs the DiT or the text tower; building
    those costs ~40 GB of host reads and about a minute per card.

    It is also where a dropped DiT bundle parks its VAEs: the pair stays in host
    RAM across idle releases (director's ``vae_pool.park_all`` contract), so the
    next decode is an H2D, not a checkpoint re-read.
    """

    config: ServiceConfig
    video_vae: VideoVAE
    audio_vae: AudioVAE
    #: ``video_vae`` / ``audio_vae`` entries of the bundle that loaded the pair,
    #: carried over so a rebuilt DiT does not have to stat them again
    fingerprints: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def device(self) -> torch.device:
        return torch.device(self.config.device)


def checkpoint_fingerprint(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"name": path.name, "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _empty_host_cache() -> None:
    """Hand freed pinned blocks back to the OS.

    PyTorch's pinned allocator keeps released blocks in a process-wide cache.
    On Windows every pinned page is GPU-visible system memory, so the next
    tower cannot be pinned while the previous one's cache lingers (measured:
    ``pin_failures: 1`` and a 2.5x slower load) and a later ``cudaMalloc`` then
    dies against the WDDM budget -- "CUDA error: out of memory" with only
    ~3 GB of 16 GB resident. Blocks still referenced are unaffected.
    """
    empty = getattr(torch._C, "_host_emptyCache", None)
    if empty is not None:
        empty()


def _spec_path(config: ServiceConfig, key: str) -> Path:
    spec = SPECS[key]
    return config.models_dir / spec.folder / spec.filename


def dit_spec(config: ServiceConfig, model: str) -> CheckpointSpec:
    """Resolve a DiT selector to its spec.

    Known short kinds map through ``DIT_MODELS``. Anything else must be a real
    ``.safetensors`` under ``<models>/unet`` (the same directory ``/v1/models``
    lists) and gets a spec built from that file -- so the whole unet folder is
    selectable, not just the hard-coded names. The plan check in :func:`_index`
    still refuses a file whose layout this DiT cannot map, with its concrete
    structural issues rather than a "not in whitelist" message.
    """
    key = DIT_MODELS.get(model)
    if key is not None:
        return SPECS[key]
    unet = (config.models_dir / "unet").resolve()
    try:
        candidate = (unet / model).resolve()
    except OSError:
        candidate = None
    if candidate is not None and candidate.is_file() and candidate.parent == unet:
        return CheckpointSpec(key=f"dit_{candidate.stem}", kind="dit",
                              folder="unet", filename=candidate.name, required=False)
    raise ValueError(
        f"unknown model {model!r}; expected one of {sorted(DIT_MODELS)} or a "
        f".safetensors file under {config.models_dir / 'unet'}")


def dit_derived(config: ServiceConfig, model: str) -> dict[str, Any] | None:
    """Structural facts of a DiT checkpoint (header only), or None.

    Request validation uses this to pick the sigma grid a few-step checkpoint
    was distilled on. A missing or foreign file returns None and the caller
    keeps its normal defaults; the load itself still refuses it later.
    """
    try:
        spec = dit_spec(config, model)
        path = config.models_dir / spec.folder / spec.filename
        index = read_index(path, config.cache_dir)
        plan = build_file_plan(spec.kind, spec, index)
    except Exception:  # noqa: BLE001 - validation must not crash on a bad file
        return None
    return dict(plan.get("derived") or {}) if plan.get("ok") else None


def _index(config: ServiceConfig, spec: CheckpointSpec, path: Path) -> tuple[CheckpointIndex, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"{spec.key}: checkpoint not found at {path}")
    index = read_index(path, config.cache_dir)
    plan = build_file_plan(spec.kind, spec, index)
    if not plan.get("ok"):
        issues = "; ".join(plan.get("issues") or []) or "unknown mapping issue"
        raise ValueError(f"{path.name}: checkpoint mapping failed: {issues}")
    return index, plan


def _dtype(config: ServiceConfig) -> torch.dtype | None:
    if config.dtype in ("", "auto"):
        return None
    dtype = getattr(torch, config.dtype, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"unsupported dtype {config.dtype!r}")
    return dtype


def _construct_dit(
    config: ServiceConfig,
    model: str,
    loras: Sequence[tuple[str | Path, float]],
    host_donor: "OffloadDiT | None" = None,
    merge_devices: (Sequence[str] | Callable[[], Sequence[str]] | None) = None,
) -> OffloadDiT:
    """Build the DiT shell on meta/CPU: no block read, no card residency."""
    spec = dit_spec(config, model)
    path = config.models_dir / spec.folder / spec.filename
    index, plan = _index(config, spec, path)
    return OffloadDiT(
        plan,
        path,
        dtype=_dtype(config),
        device=config.device,
        index=index,
        lora=[(str(lora_path), strength) for lora_path, strength in loras],
        host_donor=host_donor,
        merge_devices=merge_devices,
    )


def _load_dit(
    config: ServiceConfig,
    model: str,
    on_stage: LoadStage | None,
    should_cancel: Callable[[], None] | None,
    host_donor: "OffloadDiT | None" = None,
    loras: Sequence[tuple[str | Path, float]] | None = None,
    prebuilt: "OffloadDiT | None" = None,
    merge_devices: (Sequence[str] | Callable[[], Sequence[str]] | None) = None,
) -> tuple[OffloadDiT, CheckpointSpec, dict[str, Any]]:
    spec = dit_spec(config, model)
    path = config.models_dir / spec.folder / spec.filename
    if loras is None:
        loras = resolve_files(config, model)
    if prebuilt is None:
        dit = _construct_dit(config, model, loras, host_donor=host_donor,
                             merge_devices=merge_devices)
    else:
        # the shell (and possibly its pageable block read) was prepared during
        # the prompt phase; a replica that was built without a donor adopts the
        # anchor's host blocks now that they are merged and pinned
        dit = prebuilt
        if host_donor is not None:
            dit.adopt_blocks(host_donor)
        dit.set_merge_devices(merge_devices)

    def progress(done: int, total: int) -> None:
        if should_cancel is not None:
            should_cancel()
        if on_stage is not None and (done == total or done % 5 == 0):
            on_stage(f"loading DiT block {done}/{total}", 0.45 + 0.4 * done / max(total, 1))

    dit.preload_blocks(progress)
    log.info("DiT %s loaded: %s host, %s stats", path.name, _gb(dit.host_bytes()), dit.stats)
    fingerprint = checkpoint_fingerprint(path)
    fingerprint["lora"] = [
        {**checkpoint_fingerprint(Path(lora_path)), "strength": strength}
        for lora_path, strength in loras
    ]
    return dit, spec, fingerprint


def _load_text_encoder(
    config: ServiceConfig,
    on_stage: LoadStage | None,
    should_cancel: Callable[[], None] | None,
    host_donor: "OffloadTextEncoder | None" = None,
    backend: str | None = None,
) -> tuple[OffloadTextEncoder, dict[str, Any]]:
    backend = (backend or getattr(config, "te_backend", "native") or "native").lower()
    if backend == "pk":
        from .donor_runtime import DonorTextEncoder

        if on_stage is not None:
            on_stage("loading donor text encoder (Qwen3.5 + Plato's Key)", 0.1)
        encoder = DonorTextEncoder(
            config.pk_donor,
            config.pk_key,
            config.pk_donor_tokenizer,
            qwen_tokenizer_dir=config.tokenizer_dir,
            sink_path=config.pk_sink,
            device=config.device,
            host_donor=host_donor,
        )
        if host_donor is None:
            # The anchor reads the 32 blocks into one pinned host copy on a
            # background thread; the first encode overlaps that read, and every
            # replica card adopts those layers instead of reading the 9 GB again
            # -- exactly like the native tower's shared host copy.
            encoder.start_preload(
                (lambda done, total: on_stage(
                    f"loading donor text tower layer {done}/{total}",
                    0.02 + 0.4 * done / max(total, 1)))
                if on_stage is not None else None,
                should_cancel,
            )
        log.info("donor text encoder ready on %s: %s text, %s vision, "
                 "adopted %d layer(s)", config.device, encoder.stats,
                 encoder.vision_stats, encoder.adopted_layers)
        return encoder, checkpoint_fingerprint(config.pk_key)

    spec = SPECS["text_encoder"]
    path = _spec_path(config, "text_encoder")
    index, plan = _index(config, spec, path)
    encoder = OffloadTextEncoder(
        plan,
        path,
        dtype=torch.float32,
        device=config.device,
        index=index,
        host_donor=host_donor,
    )

    def progress(done: int, total: int) -> None:
        if should_cancel is not None:
            should_cancel()
        if on_stage is not None and (done == total or done % 5 == 0):
            on_stage(f"loading text tower layer {done}/{total}", 0.02 + 0.4 * done / max(total, 1))

    if host_donor is None:
        # the owner reads; a replica adopts each block as the owner publishes it
        encoder.start_preload(progress, should_cancel)
        log.info("text encoder shell ready on %s: the 50-layer host read is running in the "
                 "background, overlapped with the first encode (%s stats so far)",
                 config.device, encoder.stats)
    else:
        log.info("text encoder shell ready on %s: replicating %s's pinned layers as they land",
                 config.device, host_donor.device)
    return encoder, checkpoint_fingerprint(path)


def _gb(value: int) -> str:
    return f"{value / (1 << 30):.2f}GB"


def _host_state(module: torch.nn.Module) -> Callable[[torch.Tensor], torch.Tensor]:
    """Map a VAE tensor to the host copy ``capture_host`` recorded for it."""
    params = getattr(module, "_host_params", {})
    buffers = getattr(module, "_host_buffers", {})

    def resolve(tensor: torch.Tensor) -> torch.Tensor:
        table = params if isinstance(tensor, torch.nn.Parameter) else buffers
        return table.get(tensor, tensor)

    return resolve


#: Sol VAE (24-block decoder), one host copy per card: it decodes on its own
#: device, so a 4-card box keeps four pinned copies (~2 GB each) and nothing
#: else. Loaded only when a request actually asks for ``vae: sol``.
_SOL_VAES: dict[str, VideoVAE] = {}
_SOL_LOCK = threading.Lock()


def sol_vae(config: ServiceConfig) -> VideoVAE:
    device = torch.device(config.device)
    key = str(device)
    with _SOL_LOCK:
        model = _SOL_VAES.get(key)
        if model is not None:
            return model
        spec = SPECS["sol_vae"]
        path = _spec_path(config, spec.key)
        if not path.is_file():
            raise FileNotFoundError(f"{spec.key}: checkpoint not found at {path}")
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        index = read_index(path, config.cache_dir)
        model = VideoVAE(device=device, dtype=dtype, num_layers=24, init_weights=False, noncausal=True)
        stats = load_sol_vae(model, path, index, dtype=dtype, device=torch.device("cpu"))
        model.capture_host()
        log.info("Sol VAE (24-block whole-clip decoder) loaded on %s: %s", key, stats)
        _SOL_VAES[key] = model
        return model


def _load_vaes(
    config: ServiceConfig,
    on_stage: LoadStage | None,
    donor: tuple[VideoVAE, AudioVAE] | None = None,
) -> tuple[VideoVAE, AudioVAE, dict[str, dict[str, Any]]]:
    """Both VAEs in host memory, one copy per process.

    ``donor`` is another replica's host-resident pair: a second card adopts the
    pointers instead of reading and pinning 3.3 GB of the same checkpoint again.
    """
    device = torch.device(config.device)
    video_dtype = torch.float16 if device.type == "cuda" else torch.float32
    fingerprints: dict[str, dict[str, Any]] = {}
    # both VAEs load into host memory; the generate pipeline moves them to the
    # GPU only for the decode step so the DiT forward gets the whole card
    host = torch.device("cpu")

    video_spec = SPECS["video_vae"]
    video_path = _spec_path(config, video_spec.key)
    if not video_path.is_file():
        raise FileNotFoundError(f"{video_spec.key}: checkpoint not found at {video_path}")
    audio_spec = SPECS["audio_vae"]
    audio_path = _spec_path(config, audio_spec.key)
    if not audio_path.is_file():
        raise FileNotFoundError(f"{audio_spec.key}: checkpoint not found at {audio_path}")

    if donor is not None:
        if on_stage is not None:
            on_stage("adopting shared VAEs", 0.88)
        with torch.device("meta"):
            video_vae = VideoVAE(device=device, dtype=video_dtype, init_weights=False)
            audio_vae = AudioVAE()
        # the donor may be decoding on its own card right now, so adopt from its
        # recorded host copies instead of the tensors currently in the module
        adopt_module_state(donor[0], video_vae, label="video VAE",
                           resolve=_host_state(donor[0]))
        adopt_module_state(donor[1], audio_vae, label="audio VAE",
                           resolve=_host_state(donor[1]))
        video_vae.capture_host()
        audio_vae.capture_host()
        fingerprints[video_spec.key] = checkpoint_fingerprint(video_path)
        fingerprints[audio_spec.key] = checkpoint_fingerprint(audio_path)
        log.info("VAEs adopted from a replica donor (one host copy)")
        return video_vae, audio_vae, fingerprints

    if on_stage is not None:
        on_stage("loading video VAE", 0.88)
    index = read_index(video_path, config.cache_dir)
    video_vae = VideoVAE(device=device, dtype=video_dtype, init_weights=False)
    load_video_vae(video_vae, video_path, index, dtype=video_dtype, device=host)
    video_vae.capture_host()
    fingerprints[video_spec.key] = checkpoint_fingerprint(video_path)

    if on_stage is not None:
        on_stage("loading audio VAE", 0.95)
    index = read_index(audio_path, config.cache_dir)
    audio_vae = AudioVAE()
    load_audio_vae(audio_vae, audio_path, index, device=host)
    audio_vae.capture_host()
    fingerprints[audio_spec.key] = checkpoint_fingerprint(audio_path)
    return video_vae, audio_vae, fingerprints


class ModelRuntime:
    """Lazily built, process-wide ``ModelBundle`` guarded by a lock.

    ``host_donor(runtime, model, loras)`` lets a replica reuse another runtime's
    pinned host weights (same checkpoint and same LoRA set) instead of reading
    and pinning them again.
    """

    def __init__(
        self,
        config: ServiceConfig,
        host_donor: Callable[["ModelRuntime", str, Any], ModelBundle | None] | None = None,
        vae_donor: Callable[["ModelRuntime"], tuple[VideoVAE, AudioVAE] | None] | None = None,
    ) -> None:
        self.config = config
        self.host_donor = host_donor
        self.vae_donor = vae_donor
        self._lock = threading.Lock()
        #: every DiT this card has been asked for, keyed by ``(model, LoRA set)``.
        #: A pair run may sample pass 1 and pass 2 with different weights, and
        #: switching is then a dictionary lookup instead of an 18 GB re-read:
        #: the first card to need a set reads it once, the rest adopt its pinned
        #: host blocks (``host_donor``), exactly like a single-set run. Two sets
        #: cost 2 x 18 GB while both are alive, so the series returns them to
        #: the OS as soon as sampling ends (``release_dit_host``).
        self._bundles: dict[tuple[str, tuple[tuple[str, float], ...]], ModelBundle] = {}
        #: the signature ``get`` returned last; decode-only callers use it to
        #: pick which resident pair to borrow
        self._current: tuple[str, tuple[tuple[str, float], ...]] | None = None
        self._vae_lock = threading.Lock()
        self._vae_bundle: VAEBundle | None = None
        # rented text tower (``text_encoding``): not part of the bundle, so a
        # sampling job never pays for its 22.7 GB after the prompt encode
        self._te_lock = threading.Lock()
        self._te: OffloadTextEncoder | None = None
        #: which backend the resident tower came from ("native" / "pk"); a
        #: request that names a different one rebuilds instead of reusing it
        self._te_backend: str | None = None
        self._upscaler: LatentUpscaler | None = None
        self._upscaler_lock = threading.Lock()
        # job work in flight on this card (see JobManager.run_in_replica): a
        # bundle may only be dropped while nobody is sampling or building with
        # it, which is what keeps a signature switch from tearing down live
        # streamer state under another card
        self._users = 0
        self._users_lock = threading.Lock()
        #: a DiT shell (and, on the anchor card, its block read) prepared while
        #: the prompt phase runs; ``_build`` consumes it instead of rebuilding
        self._prewarm_lock = threading.Lock()
        self._prewarm: tuple[tuple[str, tuple[tuple[str, float], ...]], OffloadDiT] | None = None

    @property
    def material_cache(self) -> MaterialLatentCache:
        """Encoded keyframe / reference latents; shared by every replica."""
        return _MATERIAL_CACHE

    @property
    def loaded(self) -> bool:
        return bool(self._bundles)

    # ------------------------------------------------------------------
    # residency bookkeeping (pool-level signature switching)
    # ------------------------------------------------------------------
    def begin_use(self) -> None:
        with self._users_lock:
            self._users += 1

    def end_use(self) -> None:
        with self._users_lock:
            self._users = max(0, self._users - 1)

    @property
    def in_use(self) -> bool:
        return self._users > 0

    def bundle_key(self) -> tuple[str, tuple[tuple[str, float], ...]] | None:
        """``(model, lora signature)`` this card last sampled with, unlocked.

        Racy on purpose: the pool asks this while rebuilding its donor tables,
        and must not block behind a build that is itself waiting on the pool.
        """
        key = self._current
        return key if key in self._bundles else None

    def bundle_keys(self) -> list[tuple[str, tuple[tuple[str, float], ...]]]:
        """Every ``(model, LoRA set)`` resident on this card.

        A pair run may hold two of them at once (pass 1 and pass 2 with
        different weights); the pool registers each as its own donor.
        """
        return list(self._bundles)

    def _any_bundle(self) -> ModelBundle | None:
        bundle = self._bundles.get(self._current) if self._current is not None else None
        if bundle is not None:
            return bundle
        return next(iter(self._bundles.values()), None)

    def release_dit_resident(self) -> bool:
        """Return the DiT's resident block windows before this card decodes.

        The series samples every segment before the first decode starts, so the
        blocks kept on the card only crowd the VAE decoder; the host copies stay
        untouched and a later forward re-uploads them. Every resident signature
        is released: at most one holds a window at a time, but a leftover one
        would be invisible room the decoder needs.
        """
        released = False
        for bundle in list(self._bundles.values()):
            try:
                bundle.dit.release_resident()
                released = True
            except Exception:
                log.exception("failed to release the resident DiT window on %s",
                              self.config.device)
        return released

    def drop_bundle(self, release_host: bool = False) -> bool:
        """Release every DiT host copy on this card; the VAE pair stays parked.

        The text tower has its own lifecycle (``drop_text``): it is rented per
        encode, so it never has to survive a sampling pass.

        Only called while this card is idle: the pinned block tensors are shared
        read-only with the other replicas, so a drop that raced a sampler would
        pull the weights out from under it.

        ``release_host`` forces the 18 GB back to the OS even when the pipeline
        still holds the ``OffloadDiT`` (mid-job, after sampling): dropping the
        bundle alone only clears the registry, and refcount death never comes
        while a local variable outlives the call. The VAEs are not part of the
        DiT's 18 GB and do not depend on its checkpoint, so they are **parked,
        not freed** -- the director's ``vae_pool.park_all()`` contract
        ("还显存、但保住内存里那份权重"). They already live in host RAM
        (``_load_vaes``); dropping the bundle used to release that copy too, so
        the next decode paid a full 3.4 GB re-read. Now it is a ~0.5 s H2D.
        ``flush_host_cache`` still runs: it only drops blocks nothing
        references, so the parked pair survives.
        """
        if not self._lock.acquire(timeout=5.0):
            log.warning("drop_bundle: %s is still busy; keeping its copy", self.config.device)
            return False
        try:
            bundles = list(self._bundles.values())
            self._bundles = {}
            self._current = None
        finally:
            self._lock.release()
        dropped = bool(bundles)
        for bundle in bundles:
            self._park_vaes(bundle)
            if release_host:
                try:
                    bundle.dit.release_host()
                except Exception:
                    log.exception("failed to return the DiT host copy on %s",
                                  self.config.device)
        if torch.cuda.is_available():
            with torch.cuda.device(self.config.device):
                torch.cuda.empty_cache()
        if dropped:
            flush_host_cache()
            _empty_host_cache()
            log.info("released %d model bundle(s) on %s (VAE pair parked in host RAM)",
                     len(bundles), self.config.device)
        return dropped

    def release_dit_host(self) -> bool:
        """Hand the DiT checkpoint back to the OS mid-job, once sampling ends.

        Decode, encode and join need only the VAE pair, so the ~19.6 GB the
        streamer plus shell plus reader keep pinned has no further use in this
        job. The VAEs stay parked, so the next decode is still an H2D.
        """
        return self.drop_bundle(release_host=True)

    def _park_vaes(self, bundle: ModelBundle) -> None:
        """Keep a dropped bundle's VAE pair in host memory as a ``VAEBundle``.

        ``to_host`` is the director's park: the weights never left host RAM,
        this only re-points the module at the recorded host tensors (a no-op
        after ``decode_latents`` already parked it), so nothing is copied down.
        """
        try:
            bundle.video_vae.to_host()
            bundle.audio_vae.to_host()
        except Exception:
            log.exception("failed to park the VAEs in host memory on %s", self.config.device)
        parked = VAEBundle(
            self.config,
            bundle.video_vae,
            bundle.audio_vae,
            fingerprints={key: value for key, value in bundle.fingerprints.items()
                          if key in ("video_vae", "audio_vae")},
        )
        with self._vae_lock:
            if self._vae_bundle is None:
                self._vae_bundle = parked

    def _take_parked_vaes(
        self,
    ) -> tuple[VideoVAE, AudioVAE, dict[str, dict[str, Any]]] | None:
        """Take the parked pair so a rebuilt bundle does not re-read 3.4 GB."""
        with self._vae_lock:
            parked, self._vae_bundle = self._vae_bundle, None
        if parked is None:
            return None
        fingerprints = dict(parked.fingerprints)
        if not fingerprints:
            fingerprints = {
                "video_vae": checkpoint_fingerprint(_spec_path(self.config, "video_vae")),
                "audio_vae": checkpoint_fingerprint(_spec_path(self.config, "audio_vae")),
            }
        log.info("reusing the parked VAE pair on %s (no checkpoint re-read)",
                 self.config.device)
        return parked.video_vae, parked.audio_vae, fingerprints

    # ------------------------------------------------------------------
    # text tower: rented per prompt encode, never pinned by a sampler
    # ------------------------------------------------------------------
    def peek_text(self) -> OffloadTextEncoder | None:
        """The text tower currently alive on this card, if any."""
        return self._te

    def text_backend(self) -> str | None:
        """Which backend the resident tower came from (``None`` = none resident)."""
        return self._te_backend

    def build_text(
        self,
        on_stage: LoadStage | None = None,
        should_cancel: Callable[[], None] | None = None,
        donor: "OffloadTextEncoder | None" = None,
        backend: str | None = None,
    ) -> OffloadTextEncoder:
        """Read (or adopt ``donor``'s) text tower onto this card's streamer.

        ``backend`` selects the encoder for this encode: ``native`` (the shipped
        Qwen3-VL tower) or ``pk`` (Qwen3.5 donor + Plato's Key). A request may
        name either one regardless of how the service was launched; a request
        that switches backends rebuilds instead of reusing the resident tower.
        ``None`` falls back to the service default (``--te-backend``).
        """
        want = (backend or getattr(self.config, "te_backend", "native")
                or "native").lower()
        # a tower from another backend cannot serve this encode; the encode owns
        # the tower (it is dropped when the prompt is done), so swap it here
        if self._te is not None and self._te_backend != want:
            self.drop_text()
        with self._te_lock:
            if self._te is not None:
                return self._te
            encoder, _fingerprint = _load_text_encoder(
                self.config, on_stage, should_cancel, host_donor=donor,
                backend=want)
            self._te = encoder
            self._te_backend = want
            return encoder

    def drop_text(self, flush: bool = True) -> bool:
        """Release the text tower so its pinned host layers can go back.

        Both sampling passes consume the encoded ``context``, so nothing reads
        the tower after ``encode_prompt`` returns. ``flush=False`` is for a
        caller that drops several towers and flushes the host cache once.
        """
        with self._te_lock:
            encoder, self._te = self._te, None
            self._te_backend = None
        if encoder is None:
            return False
        # dismantle, don't just drop: the caller's ``with ... as encoder`` name
        # keeps the object alive and its parameters pin the host buffers
        encoder.release_host()
        del encoder
        if flush:
            flush_host_cache()
        else:
            gc.collect()
        _empty_host_cache()
        if torch.cuda.is_available():
            with torch.cuda.device(self.config.device):
                torch.cuda.empty_cache()
        log.info("released the text tower on %s", self.config.device)
        return True

    def drop_text_refs(self) -> bool:
        """Detach the tower from this card and leave the pinned pages cached.

        A replica set shares one pinned host copy, so the 22.7 GB only becomes
        free when the last detach runs, and returning those pages to the OS is
        the expensive part (a multi-second ``cudaHostFree`` storm). This detach
        is cheap by design; the pool flushes the host cache at sampling start
        (``ReplicaPool.flush_text_hosts``), where the first step hides it.
        """
        with self._te_lock:
            encoder, self._te = self._te, None
            self._te_backend = None
        if encoder is None:
            return False
        encoder.release_host()
        del encoder
        if torch.cuda.is_available():
            # the encode's block uploads are still cached on this card
            with torch.cuda.device(self.config.device):
                torch.cuda.empty_cache()
        log.info("released the text tower on %s (host pages kept cached)",
                 self.config.device)
        return True

    @contextmanager
    def text_encoding(
        self,
        on_stage: LoadStage | None = None,
        should_cancel: Callable[[], None] | None = None,
        backend: str | None = None,
    ) -> Iterator[OffloadTextEncoder]:
        """Standalone rental (no replica pool): build, encode, drop."""
        encoder = self.build_text(on_stage, should_cancel, backend=backend)
        try:
            yield encoder
        finally:
            self.drop_text()

    def _effective_loras(self, model: str,
                         loras: Any = None) -> list[tuple[str | Path, float]]:
        """``None`` keeps the service default (``--lora`` or the production set)."""
        return resolve_files(self.config, model) if loras is None else list(loras)

    # ------------------------------------------------------------------
    # prewarm: shell + host read off the sampling build's critical path
    # ------------------------------------------------------------------
    def prewarm_dit(
        self,
        model: str = "ref2va",
        loras: Any = None,
        read: bool = True,
        should_cancel: Callable[[], None] | None = None,
    ) -> bool:
        """Construct the DiT (and optionally read its blocks) before ``get``.

        The series runs this on a background thread while the prompt phase
        encodes: the construct is host work and the block read is pageable disk
        I/O -- no card, no pinned memory and no LoRA merge (the merge stays on
        the GPU inside ``preload_blocks`` so the numerics are untouched).
        Replicas pass ``read=False``: they adopt the anchor's merged host blocks
        when they actually sample, so a second 18 GB read would only be waste.
        """
        signature = lora_signature(self._effective_loras(model, loras))
        key = (model, signature)
        stale = None
        with self._prewarm_lock:
            current = self._prewarm
            if current is not None and current[0] == key:
                return False
            if current is not None:
                # different signature: hand its pageable blocks back first
                stale, self._prewarm = current, None
        if stale is not None:
            stale[1].release_gpu()
            del stale
            gc.collect()
        if self.peek(model, loras) is not None:
            return False
        effective = self._effective_loras(model, loras)
        dit = _construct_dit(self.config, model, effective)
        read_blocks = 0
        try:
            if read:
                read_blocks = dit.prewarm_host(should_cancel=should_cancel)
        except BaseException:
            dit.release_gpu()
            del dit
            gc.collect()
            raise
        with self._prewarm_lock:
            self._prewarm = (key, dit)
        log.info("DiT prewarmed for %s on %s: shell%s", model, self.config.device,
                 f" + {read_blocks} block(s) host-resident" if read else " only (adopts later)")
        return True

    def _take_prewarm(self, model: str, loras: Any = None) -> "OffloadDiT | None":
        signature = lora_signature(self._effective_loras(model, loras))
        with self._prewarm_lock:
            entry = self._prewarm
            if entry is None or entry[0] != (model, signature):
                return None
            self._prewarm = None
            return entry[1]

    def drop_prewarm(self) -> bool:
        """Cancel/discard an unused prewarmed DiT and free its host blocks."""
        with self._prewarm_lock:
            entry, self._prewarm = self._prewarm, None
        if entry is None:
            return False
        entry[1].release_gpu()
        gc.collect()
        _empty_host_cache()
        return True

    def peek(self, model: str, loras: Any = None) -> ModelBundle | None:
        """The loaded bundle for ``model`` (+ LoRA set), without building."""
        signature = lora_signature(self._effective_loras(model, loras))
        with self._lock:
            return self._bundles.get((model, signature))

    def peek_any(self) -> ModelBundle | VAEBundle | None:
        bundle = self._any_bundle()
        return bundle if bundle is not None else self._vae_bundle

    def peek_vaes(self) -> tuple[VideoVAE, AudioVAE] | None:
        """Host-resident VAE pair, whichever bundle loaded it first."""
        bundle = self.peek_any()
        return None if bundle is None else (bundle.video_vae, bundle.audio_vae)

    def vaes(self, on_stage: LoadStage | None = None) -> ModelBundle | VAEBundle:
        """What a decode needs: the loaded bundle, else a VAE-only one.

        Deliberately does not take ``_lock``: ``get()`` can hold it for a whole
        model build, and a decode card must not wait on another card's DiT.
        """
        bundle = self._any_bundle()
        if bundle is not None:
            return bundle
        with self._vae_lock:
            bundle = self._any_bundle()
            if bundle is not None:
                return bundle
            if self._vae_bundle is None:
                log.info("loading VAEs only (decode) on %s", self.config.device)
                donor = self.vae_donor(self) if self.vae_donor is not None else None
                video_vae, audio_vae, fingerprints = _load_vaes(self.config, on_stage, donor)
                self._vae_bundle = VAEBundle(
                    self.config, video_vae, audio_vae, fingerprints)
            return self._vae_bundle

    def park_vaes(self, vae: str = "video") -> None:
        """Send the decode decoders back to host RAM after a decode pool.

        A unified tail pool keeps the VAE resident across every segment it
        decodes on this card (``decode_latents(..., park=False)``); this is the
        single swap back at the end. ``vae="sol"`` parks the process-wide Sol
        decoder; the audio VAE comes from whichever bundle is loaded.
        """
        bundle = self.peek_any()
        try:
            if vae == "sol":
                model = _SOL_VAES.get(str(torch.device(self.config.device)))
                if model is not None:
                    model.to_host()
            elif bundle is not None:
                bundle.video_vae.to_host()
            if bundle is not None:
                bundle.audio_vae.to_host()
        except Exception:
            log.exception("parking the VAEs failed on %s", self.config.device)
        if torch.cuda.is_available():
            with torch.cuda.device(self.config.device):
                torch.cuda.empty_cache()

    def identity(self, model: str = "ref2va", loras: Any = None) -> ModelIdentity:
        """Checkpoint identity without staging a weight (stat only).

        The series keys its segment cache on ``fingerprints``/``dtype`` and then
        encodes every prompt on the shared text tower. Pinning that 22.7 GB
        tower beside an already-pinned 18 GB DiT fails once (``pin_failures: 1``)
        and the next sampling pass dies with a CUDA OOM against the WDDM budget
        (measured on this box, run A then B). Nothing here reads a checkpoint.
        """
        spec = dit_spec(self.config, model)
        loras = self._effective_loras(model, loras)
        dit_fingerprint = checkpoint_fingerprint(self.config.models_dir / spec.folder / spec.filename)
        dit_fingerprint["lora"] = [
            {**checkpoint_fingerprint(Path(lora_path)), "strength": strength}
            for lora_path, strength in loras
        ]
        fingerprints = {
            "dit": dit_fingerprint,
            "text_encoder": checkpoint_fingerprint(_spec_path(self.config, "text_encoder")),
            "video_vae": checkpoint_fingerprint(_spec_path(self.config, "video_vae")),
            "audio_vae": checkpoint_fingerprint(_spec_path(self.config, "audio_vae")),
        }
        dtype = str(pick_dtype(torch.device(self.config.device), _dtype(self.config)))
        return ModelIdentity(model=model, fingerprints=fingerprints, dtype=dtype)

    def get(
        self,
        model: str = "ref2va",
        on_stage: LoadStage | None = None,
        should_cancel: Callable[[], None] | None = None,
        loras: Any = None,
        merge_devices: (Sequence[str] | Callable[[], Sequence[str]] | None) = None,
    ) -> ModelBundle:
        """Resident bundle for ``(model, loras)``, building or switching if needed."""
        signature = lora_signature(self._effective_loras(model, loras))
        key = (model, signature)
        with self._lock:
            bundle = self._bundles.get(key)
            if bundle is not None:
                # A pair run alternates weight sets per segment: pass 1 -> pass 2
                # on one card, then the *next* segment comes back for pass 1.
                # That return is a cache hit, but the card still holds the
                # pass-2 set's resident window (~13 GB); preloading pass 1 on
                # top of it exceeds the card and dies with a CUDA OOM. Hand the
                # window over exactly like a fresh build does.
                if self._current != key:
                    self._hand_over_window(key, model, signature)
                self._current = key
                return bundle
            # A different weight set (checkpoint and/or LoRA) was asked for.
            # Inside one job this is the pass-2 set of a ``pair``: the two sets
            # stay side by side in ``_bundles`` and switching is a lookup. Only
            # the card's resident window has to change hands (two 12-block
            # windows do not fit on a 15.83 GiB card); the old host copy stays
            # pinned for the next segment's pass 1, shared read-only with the
            # cards that adopted it, and is freed by ``release_dit_host`` /
            # ``drop_bundle`` when sampling ends.
            for other_key, other in list(self._bundles.items()):
                if other_key == key:
                    continue
                # the VAE pair does not depend on the DiT checkpoint: park it
                # so the new bundle adopts it instead of re-reading 3.4 GB
                self._park_vaes(other)
            self._hand_over_window(key, model, signature)
            bundle = self._build(model, on_stage, should_cancel, loras,
                                 merge_devices=merge_devices)
            self._bundles[key] = bundle
            self._current = key
            return bundle

    def _hand_over_window(
        self,
        keep: tuple[str, tuple[tuple[str, float], ...]],
        model: str,
        signature: tuple[tuple[str, float], ...],
    ) -> None:
        """Return every other signature's resident window before a preload.

        Only one block window fits on a card, and sampling alternates between
        the two sets in both directions; the outgoing window has to go back
        first. ``get`` needs this on cache hits too — releasing only while
        *building* the other set left a stale window behind and the next
        segment's pass 1 died with a CUDA OOM.
        """
        for other_key, other in list(self._bundles.items()):
            if other_key == keep:
                continue
            log.info("switching DiT from %s%s to %s%s",
                     other.model, f"+{len(other.lora)}lora" if other.lora else "",
                     model, f"+{len(signature)}lora" if signature else "")
            try:
                other.dit.release_resident()
            except Exception:
                log.exception("failed to release the resident window on %s",
                              self.config.device)
        if torch.cuda.is_available():
            with torch.cuda.device(self.config.device):
                torch.cuda.empty_cache()

    def _build(
        self,
        model: str,
        on_stage: LoadStage | None,
        should_cancel: Callable[[], None] | None,
        loras: Any = None,
        merge_devices: (Sequence[str] | Callable[[], Sequence[str]] | None) = None,
    ) -> ModelBundle:
        log.info("building model bundle for %s on %s", model, self.config.device)
        effective_loras = self._effective_loras(model, loras)
        donor = self.host_donor(self, model, effective_loras) if self.host_donor is not None else None
        prebuilt = self._take_prewarm(model, effective_loras)
        if prebuilt is not None:
            log.info("using the prewarmed DiT shell for %s on %s", model, self.config.device)
        if on_stage is not None:
            on_stage("loading text tokenizer", 0.0)
        tokenizer = PromptTokenizer(self.config.tokenizer_dir)
        dit, _spec, dit_fingerprint = _load_dit(
            self.config, model, on_stage, should_cancel,
            host_donor=donor.dit if donor is not None else None,
            loras=effective_loras,
            prebuilt=prebuilt,
            merge_devices=merge_devices,
        )
        # The text tower is not part of the bundle: it is rented for the prompt
        # encode and dropped once no encode is in flight (``text_encoding``),
        # so a sampling job does not pin its 22.7 GB.
        te_fingerprint = checkpoint_fingerprint(_spec_path(self.config, "text_encoder"))
        if should_cancel is not None:
            should_cancel()
        vae_fingerprints: dict[str, dict[str, Any]]
        parked = self._take_parked_vaes()
        if parked is not None:
            video_vae, audio_vae, vae_fingerprints = parked
        else:
            vae_donor = (donor.video_vae, donor.audio_vae) if donor is not None else None
            video_vae, audio_vae, vae_fingerprints = _load_vaes(
                self.config, on_stage, vae_donor)
        fingerprints = {"dit": dit_fingerprint, "text_encoder": te_fingerprint, **vae_fingerprints}
        if on_stage is not None:
            on_stage("models ready", 1.0)
        return ModelBundle(
            config=self.config,
            model=model,
            dit=dit,
            tokenizer=tokenizer,
            video_vae=video_vae,
            audio_vae=audio_vae,
            fingerprints=fingerprints,
            lora=lora_signature(effective_loras),
        )

    # ------------------------------------------------------------------
    # Second-pass latent upscaler (independent of the DiT variant)
    # ------------------------------------------------------------------
    def upscaler_path(self) -> Path:
        return _spec_path(self.config, "latent_upscaler")

    def upscaler_fingerprint(self) -> dict[str, Any]:
        path = self.upscaler_path()
        if not path.is_file():
            raise FileNotFoundError(
                f"latent_upscaler: checkpoint not found at {path}; disable "
                "`upscale_megapixels` or place the 3D upscaler under "
                f"{self.config.models_dir / 'latent_upscale_models'}"
            )
        return checkpoint_fingerprint(path)

    def upscaler(self) -> LatentUpscaler:
        """Load the resizer once; it lives on the CPU until an upscale call."""
        with self._upscaler_lock:
            if self._upscaler is None:
                self.upscaler_fingerprint()  # raises the same FileNotFoundError
                self._upscaler = LatentUpscaler(self.upscaler_path(), self.config.device)
            return self._upscaler

    def release_upscaler(self) -> bool:
        """Forget the resizer after a job; nothing pays 690 MB between jobs."""
        with self._upscaler_lock:
            if self._upscaler is None:
                return False
            self._upscaler.release()
            self._upscaler = None
            return True
