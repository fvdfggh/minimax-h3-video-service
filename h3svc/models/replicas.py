"""Replica pool: one full model copy per GPU, one job per card.

Every device gets its own ``ModelRuntime`` (its own GPU-side copy of the 50
blocks, text tower, VAEs and streams). The pinned host weights are shared: the
first replica to load a checkpoint keeps the block/layer tensors, later replicas
adopt them read-only, so N cards cost one host copy, not N.

This is data parallelism, not model parallelism: no layer is split across
cards and no P2P traffic is needed. Jobs are dispatched to the least loaded
replica.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable

from ..config import ServiceConfig
from .runtime import ModelBundle, ModelRuntime, lora_signature

log = logging.getLogger(__name__)


class ReplicaRuntime:
    """The ``app_runtime`` a job sees: its own device, shared host weights."""

    def __init__(self, pool: "ReplicaPool", runtime: ModelRuntime) -> None:
        self.pool = pool
        self.runtime = runtime
        self.device = runtime.config.device

    @property
    def config(self) -> ServiceConfig:
        return self.runtime.config

    @property
    def loaded(self) -> bool:
        return self.runtime.loaded

    @property
    def material_cache(self):
        # the cache object is process-wide (see runtime._MATERIAL_CACHE); the
        # handle must forward it or pipelines would silently encode every image
        return self.runtime.material_cache

    def get(
        self,
        model: str = "ref2va",
        on_stage: Callable[[str, float], None] | None = None,
        should_cancel: Callable[[], None] | None = None,
        loras: Any = None,
    ) -> ModelBundle:
        return self.pool.acquire(self.runtime, model, on_stage, should_cancel, loras)

    def vaes(self, on_stage: Callable[[str, float], None] | None = None):
        """Decode-only bundle for this card (VAEs alone on a cold replica)."""
        return self.pool.vaes(self.runtime, on_stage)

    def upscaler(self):
        return self.runtime.upscaler()

    def release_upscaler(self) -> bool:
        return self.runtime.release_upscaler()

    def upscaler_fingerprint(self):
        return self.runtime.upscaler_fingerprint()


class ReplicaPool:
    def __init__(self, config: ServiceConfig) -> None:
        self.config = config
        self.devices = config.replica_devices
        self._build_lock = threading.Lock()
        # (model, lora signature) -> runtime that owns the pinned host weights.
        # The key must include the LoRA set: adoption drops the adopter's own
        # block LoRA entries, so donating across different LoRA sets silently
        # runs the donor's weights.
        self._owners: dict[tuple[str, tuple[tuple[str, float], ...]], ModelRuntime] = {}
        # first runtime whose VAEs reached host memory; later cards share them
        self._vae_owner: ModelRuntime | None = None
        self._vae_lock = threading.Lock()
        self.runtimes = [
            ModelRuntime(config.for_device(device), host_donor=self._donor_for,
                         vae_donor=self._vae_donor_for)
            for device in self.devices
        ]
        self.handles = [ReplicaRuntime(self, runtime) for runtime in self.runtimes]

    def _donor_for(self, runtime: ModelRuntime, model: str, loras: Any = None) -> ModelBundle | None:
        owner = self._owners.get((model, lora_signature(loras)))
        if owner is None or owner is runtime:
            return None
        return owner.peek(model, loras)

    def _vae_donor_for(self, runtime: ModelRuntime):
        owner = self._vae_owner
        if owner is None or owner is runtime:
            return None
        return owner.peek_vaes()

    def vaes(self, runtime: ModelRuntime, on_stage: Callable[[str, float], None] | None = None):
        """Decode bundle for ``runtime``; VAE loads are serialized so only the
        first cold card reads and pins the checkpoint."""
        if runtime.peek_any() is not None:
            return runtime.vaes(on_stage)
        with self._vae_lock:
            bundle = runtime.vaes(on_stage)
            if self._vae_owner is None:
                self._vae_owner = runtime
            return bundle

    def acquire(
        self,
        runtime: ModelRuntime,
        model: str,
        on_stage: Callable[[str, float], None] | None,
        should_cancel: Callable[[], None] | None,
        loras: Any = None,
    ) -> ModelBundle:
        bundle = runtime.peek(model, loras)
        if bundle is not None:
            return bundle
        # the key must be the *effective* set (``None`` means the service
        # default / production LoRA), or the owner is registered under an empty
        # signature and no other replica ever finds it to adopt its host blocks
        key = (model, lora_signature(runtime._effective_loras(model, loras)))
        # one build at a time: a second replica must find the donor's pinned
        # host tensors ready, not race it through a duplicate 18 GB read
        with self._build_lock:
            bundle = runtime.peek(model, loras)
            if bundle is None:
                bundle = runtime.get(
                    model, on_stage=on_stage, should_cancel=should_cancel, loras=loras,
                )
            owner = self._owners.get(key)
            if owner is None or owner.peek(model, loras) is None:
                self._owners[key] = runtime
            if self._vae_owner is None:
                self._vae_owner = runtime
            return bundle
