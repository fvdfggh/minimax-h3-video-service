"""Process-wide model bundle: every checkpoint is loaded once and reused.

The text tower and the DiT stay in host memory and stream through the GPU a
block at a time (CPU offload); both VAEs are small enough to stay resident on
the GPU. Jobs share one bundle and only the DiT changes when the caller asks for
a different checkpoint variant.
"""

from __future__ import annotations

import gc
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import torch

from ..config import ServiceConfig
from ..materials import MaterialLatentCache
from .audio_vae import AudioVAE, load_audio_vae
from .dit_runtime import OffloadDiT
from .lora import resolve_files
from .offload import adopt_module_state
from .plans import build_file_plan
from .specs import CHECKPOINT_SPECS, CheckpointSpec
from .te_runtime import OffloadTextEncoder
from .te_tokenizer import PromptTokenizer
from .tensor_index import CheckpointIndex, read_index
from .upscaler import LatentUpscaler
from .video_vae import VideoVAE, load_video_vae

log = logging.getLogger(__name__)

DIT_MODELS = {"ref2va": "dit_ref2va", "fl2va": "dit_fl2va"}
SPECS = {spec.key: spec for spec in CHECKPOINT_SPECS}

LoadStage = Callable[[str, float], None]

#: One host-side latent cache for the whole process, not one per card: the same
#: reference image used by several replicas should only be VAE-encoded once.
#: Entries are keyed by content hash + canvas + fit, so a different upload or a
#: different checkpoint (via the cache tag) cannot collide.
_MATERIAL_CACHE = MaterialLatentCache()


def configure_material_cache(entries: int, max_bytes: int) -> None:
    _MATERIAL_CACHE.configure(entries, max_bytes)


def clear_material_cache() -> int:
    """Drop every host-side encoded latent; returns how many entries went."""
    return _MATERIAL_CACHE.clear()


@dataclass
class ModelBundle:
    config: ServiceConfig
    model: str
    dit: OffloadDiT
    text_encoder: OffloadTextEncoder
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

    def release_text_gpu(self) -> None:
        self.text_encoder.release_gpu()


def lora_signature(loras: Any) -> tuple[tuple[str, float], ...]:
    """Identity of a LoRA set: resolved paths + strengths, in order."""
    return tuple((str(Path(path).resolve()), float(strength))
                 for path, strength in (loras or ()))


@dataclass
class VAEBundle:
    """Decode-only bundle: what ``decode_latents`` actually touches.

    A replica that only decodes never needs the DiT or the text tower; building
    those costs ~40 GB of host reads and about a minute per card.
    """

    config: ServiceConfig
    video_vae: VideoVAE
    audio_vae: AudioVAE

    @property
    def device(self) -> torch.device:
        return torch.device(self.config.device)


def checkpoint_fingerprint(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"name": path.name, "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _spec_path(config: ServiceConfig, key: str) -> Path:
    spec = SPECS[key]
    return config.models_dir / spec.folder / spec.filename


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


def _load_dit(
    config: ServiceConfig,
    model: str,
    on_stage: LoadStage | None,
    should_cancel: Callable[[], None] | None,
    host_donor: "OffloadDiT | None" = None,
    loras: Sequence[tuple[str | Path, float]] | None = None,
) -> tuple[OffloadDiT, CheckpointSpec, dict[str, Any]]:
    dit_key = DIT_MODELS.get(model)
    if dit_key is None:
        raise ValueError(f"unknown model {model!r}; expected one of {sorted(DIT_MODELS)}")
    spec = SPECS[dit_key]
    path = _spec_path(config, dit_key)
    index, plan = _index(config, spec, path)
    if loras is None:
        loras = resolve_files(config, model)
    dit = OffloadDiT(
        plan,
        path,
        dtype=_dtype(config),
        device=config.device,
        index=index,
        lora=[(str(lora_path), strength) for lora_path, strength in loras],
        host_donor=host_donor,
    )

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
) -> tuple[OffloadTextEncoder, dict[str, Any]]:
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

    encoder.preload_layers(progress)
    log.info("text encoder loaded: %s host, %s stats", _gb(encoder.host_bytes()), encoder.stats)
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
        self._bundle: ModelBundle | None = None
        self._vae_lock = threading.Lock()
        self._vae_bundle: VAEBundle | None = None
        self._upscaler: LatentUpscaler | None = None
        self._upscaler_lock = threading.Lock()

    @property
    def material_cache(self) -> MaterialLatentCache:
        """Encoded keyframe / reference latents; shared by every replica."""
        return _MATERIAL_CACHE

    @property
    def loaded(self) -> bool:
        return self._bundle is not None

    def _effective_loras(self, model: str,
                         loras: Any = None) -> list[tuple[str | Path, float]]:
        """``None`` keeps the service default (``--lora`` or the production set)."""
        return resolve_files(self.config, model) if loras is None else list(loras)

    def peek(self, model: str, loras: Any = None) -> ModelBundle | None:
        """The loaded bundle for ``model`` (+ LoRA set), without building."""
        signature = lora_signature(self._effective_loras(model, loras))
        with self._lock:
            bundle = self._bundle
            if bundle is None or bundle.model != model:
                return None
            return bundle if lora_signature(bundle.lora) == signature else None

    def peek_any(self) -> ModelBundle | VAEBundle | None:
        bundle = self._bundle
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
        if self._bundle is not None:
            return self._bundle
        with self._vae_lock:
            if self._bundle is not None:
                return self._bundle
            if self._vae_bundle is None:
                log.info("loading VAEs only (decode) on %s", self.config.device)
                donor = self.vae_donor(self) if self.vae_donor is not None else None
                video_vae, audio_vae, _ = _load_vaes(self.config, on_stage, donor)
                self._vae_bundle = VAEBundle(self.config, video_vae, audio_vae)
            return self._vae_bundle

    def get(
        self,
        model: str = "ref2va",
        on_stage: LoadStage | None = None,
        should_cancel: Callable[[], None] | None = None,
        loras: Any = None,
    ) -> ModelBundle:
        signature = lora_signature(self._effective_loras(model, loras))
        with self._lock:
            bundle = self._bundle
            if (bundle is not None and bundle.model == model
                    and lora_signature(bundle.lora) == signature):
                return bundle
            if bundle is None:
                bundle = self._build(model, on_stage, should_cancel, loras)
                self._bundle = bundle
                return bundle
            # a different DiT variant (or LoRA set) replaces the old one; the
            # rest is shared. Drop the old blocks before reading new ones: two
            # 50-block DiTs would need ~38 GB of host RAM at once.
            log.info("switching DiT from %s%s to %s%s",
                     bundle.model, f"+{len(bundle.lora)}lora" if bundle.lora else "",
                     model, f"+{len(signature)}lora" if signature else "")
            self._bundle = None
            del bundle
            gc.collect()
            if torch.cuda.is_available():
                with torch.cuda.device(self.config.device):
                    torch.cuda.empty_cache()
            self._bundle = self._build(model, on_stage, should_cancel, loras)
            return self._bundle

    def _build(
        self,
        model: str,
        on_stage: LoadStage | None,
        should_cancel: Callable[[], None] | None,
        loras: Any = None,
    ) -> ModelBundle:
        log.info("building model bundle for %s on %s", model, self.config.device)
        effective_loras = self._effective_loras(model, loras)
        donor = self.host_donor(self, model, effective_loras) if self.host_donor is not None else None
        if on_stage is not None:
            on_stage("loading text tokenizer", 0.0)
        tokenizer = PromptTokenizer(self.config.tokenizer_dir)
        dit, _spec, dit_fingerprint = _load_dit(
            self.config, model, on_stage, should_cancel,
            host_donor=donor.dit if donor is not None else None,
            loras=effective_loras,
        )
        text_encoder, te_fingerprint = _load_text_encoder(
            self.config, on_stage, should_cancel,
            host_donor=donor.text_encoder if donor is not None else None,
        )
        if should_cancel is not None:
            should_cancel()
        vae_donor = (donor.video_vae, donor.audio_vae) if donor is not None else None
        video_vae, audio_vae, vae_fingerprints = _load_vaes(self.config, on_stage, vae_donor)
        fingerprints = {"dit": dit_fingerprint, "text_encoder": te_fingerprint, **vae_fingerprints}
        if on_stage is not None:
            on_stage("models ready", 1.0)
        return ModelBundle(
            config=self.config,
            model=model,
            dit=dit,
            text_encoder=text_encoder,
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
