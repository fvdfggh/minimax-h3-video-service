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
from contextlib import AbstractContextManager, contextmanager
from typing import Any, Callable, Iterator, Sequence

from ..config import ServiceConfig
from .runtime import (
    ModelBundle,
    ModelRuntime,
    flush_host_cache,
    lora_signature,
)
from .te_runtime import OffloadTextEncoder, release_vision_hosts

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
        merge_devices: (list[str] | Callable[[], list[str]] | None) = None,
    ) -> ModelBundle:
        return self.pool.acquire(self.runtime, model, on_stage, should_cancel, loras,
                                 merge_devices=merge_devices)

    def identity(self, model: str = "ref2va", loras: Any = None):
        """Cache identity of this replica's checkpoints (stat only, no weights)."""
        return self.runtime.identity(model, loras)

    def vaes(self, on_stage: Callable[[str, float], None] | None = None):
        """Decode-only bundle for this card (VAEs alone on a cold replica)."""
        return self.pool.vaes(self.runtime, on_stage)

    def text_encoding(
        self,
        on_stage: Callable[[str, float], None] | None = None,
        should_cancel: Callable[[], None] | None = None,
        backend: str | None = None,
    ) -> AbstractContextManager[OffloadTextEncoder]:
        """Rent the text tower for one prompt encode (pool coordinates the copy)."""
        return self.pool.text_encoding(self.runtime, on_stage, should_cancel,
                                       backend=backend)

    def build_text(
        self,
        on_stage: Callable[[str, float], None] | None = None,
        should_cancel: Callable[[], None] | None = None,
        donor: Any = None,
        backend: str | None = None,
    ) -> OffloadTextEncoder:
        """Hold the shared text tower across several encodes.

        The series encodes every segment's prompt before sampling starts, so it
        borrows the tower once and hands it back with :meth:`drop_text`; the
        pool still owns the one host copy and the cross-card adoption.
        """
        return self.pool.acquire_text(self.runtime, on_stage, should_cancel,
                                      backend=backend)

    def drop_text(self, flush: bool = True) -> bool:
        self.pool.release_text()
        return True

    def upscaler(self):
        return self.runtime.upscaler()

    def prewarm_dit(
        self,
        model: str = "ref2va",
        loras: Any = None,
        read: bool = True,
        should_cancel: Callable[[], None] | None = None,
    ) -> bool:
        """Prepare this card's DiT shell (and its blocks, anchor only) ahead."""
        return self.runtime.prewarm_dit(model, loras, read=read, should_cancel=should_cancel)

    def drop_prewarm(self) -> bool:
        return self.runtime.drop_prewarm()

    def release_dit_resident(self) -> bool:
        """Free the DiT's resident block window before this card decodes."""
        return self.runtime.release_dit_resident()

    def release_dit_host(self) -> bool:
        """Hand this card's DiT checkpoint back to the OS once sampling is over."""
        return self.runtime.release_dit_host()

    def park_vaes(self, vae: str = "video") -> None:
        """Send this card's decoders (including the Sol one) back to host RAM."""
        self.runtime.park_vaes(vae)

    def release_upscaler(self) -> bool:
        return self.runtime.release_upscaler()

    def upscaler_fingerprint(self):
        return self.runtime.upscaler_fingerprint()


class ReplicaPool:
    def __init__(self, config: ServiceConfig) -> None:
        self.config = config
        self.devices = config.replica_devices
        self._build_lock = threading.Lock()
        #: serializes "read a new 18 GB host copy" so two checkpoints are never
        #: streamed off the disk at the same time. A ``pair`` whose pass-2 set
        #: differs keeps both signatures resident -- the first card that reaches
        #: its pass 2 reads the second set while the others keep sampling pass 1,
        #: and they adopt its pinned host copy instead of reading it again.
        #: ``release_dit_host`` takes the same gate, so a free cannot land in
        #: the middle of a read.
        self._switch_lock = threading.Lock()
        # (model, lora signature) -> runtime that owns the pinned host weights.
        # The key must include the LoRA set: adoption drops the adopter's own
        # block LoRA entries, so donating across different LoRA sets silently
        # runs the donor's weights.
        self._owners: dict[tuple[str, tuple[tuple[str, float], ...]], ModelRuntime] = {}
        # a key being built right now: adopters wait for this event instead of
        # queueing behind the donor's 18 GB read, then adopt in parallel
        self._builds: dict[tuple[str, tuple[tuple[str, float], ...]], threading.Event] = {}
        self._build_errors: dict[tuple[str, tuple[tuple[str, float], ...]], BaseException] = {}
        # replicas blocked on a donor's build right now. Their executor threads
        # are parked in ``acquire``, so their cards are idle: the donor spreads
        # the PCIe-bound LoRA merge over them (see ``_merge_devices``).
        self._waiters: dict[tuple[str, tuple[tuple[str, float], ...]], dict[ModelRuntime, None]] = {}
        # first runtime whose VAEs reached host memory; later cards share them
        self._vae_owner: ModelRuntime | None = None
        self._vae_lock = threading.Lock()
        # text tower lifetime: coordinates the one shared host copy across
        # cards and counts encodes in flight; the copy is dropped the moment
        # the last one finishes (sampling never reads it again)
        self._te_lock = threading.Lock()
        self._te_active = 0
        #: the post-encode teardown is already running on its own thread; a
        #: release that lands meanwhile must not post a second one
        self._te_dropping = False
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

    def prewarm_dit(
        self,
        anchor: int,
        model: str = "ref2va",
        loras: Any = None,
        should_cancel: Callable[[], None] | None = None,
    ) -> dict[int, bool]:
        """Prepare every replica's DiT before sampling, off the critical path.

        The series calls this on a background thread once the prompt phase's
        text tower exists, and joins it before building the sampling bundles.
        Only the anchor reads the 50 blocks (pageable host memory: no card, no
        pin, no merge); the other cards just construct their shells, then adopt
        the anchor's merged blocks when they sample -- a second 18 GB read would
        be pure waste. The read is deliberately *not* under ``_switch_lock``:
        that gate serializes two pinned copies and the 22.7 GB tower read, and
        by the time this runs the tower is already host-resident.
        """
        order = [anchor] + [i for i in range(len(self.runtimes)) if i != anchor]
        done: dict[int, bool] = {}
        for index in order:
            if should_cancel is not None:
                should_cancel()
            done[index] = self.runtimes[index].prewarm_dit(
                model, loras, read=(index == anchor), should_cancel=should_cancel)
        return done

    def drop_prewarm(self) -> int:
        """Discard any prewarmed DiT whose build never happened."""
        dropped = 0
        for runtime in self.runtimes:
            try:
                if runtime.drop_prewarm():
                    dropped += 1
            except Exception:
                log.exception("failed to drop the prewarmed DiT on %s",
                              runtime.config.device)
        return dropped

    def release_idle(self) -> int:
        """Drop every replica's DiT and text tower while the pool has nothing to do.

        An idle pool still pins the whole ~42 GB host working set (18 GB DiT +
        23 GB text tower + VAEs) plus each card's streamed copy, and nothing
        reads the DiT or the tower until the next job. The VAE pair is the
        exception: ``drop_bundle`` parks it in host RAM (director's
        ``vae_pool.park_all``), so only its 3.4 GB stays resident and the next
        decode is an H2D instead of a re-read. The text and vision towers go
        with the rest -- a sampling job never needs either.

        Refuses to free while a card is rendering (``in_use``) or a signature is
        mid-read (``_builds``): a drop racing a sampler would pull pinned host
        tensors out from under it, which is exactly what took the host down on
        2026-11-22. Both checks happen under ``_switch_lock`` together with the
        drops, so a build cannot slip in between.
        """
        with self._switch_lock:
            if any(rt.in_use for rt in self.runtimes):
                return 0
            with self._build_lock:
                if self._builds:
                    return 0
            freed = 0
            for rt in self.runtimes:
                try:
                    if rt.drop_bundle():
                        freed += 1
                except Exception:
                    log.exception("failed to release the idle bundle on %s",
                                  rt.config.device)
            with self._te_lock:
                self._drop_text_all()
            # the Sol decoder is a VAE too: it stays parked in host memory like
            # the bundle pair, so a ``vae: sol`` job never re-reads it
            # rebuild the donor tables from whatever is still resident (a drop
            # that was refused keeps its key adoptable instead of orphaning it)
            with self._build_lock:
                self._build_errors.clear()
                self._owners = {}
                for rt in self.runtimes:
                    for key in rt.bundle_keys():
                        self._owners.setdefault(key, rt)
                self._vae_owner = next(
                    (rt for rt in self.runtimes if rt.peek_vaes() is not None), None)
        if freed:
            log.info("service idle: released %d replica DiT bundle(s); VAE pairs stay parked",
                     freed)
        return freed

    def release_dit_host(self, devices: Sequence[str] | None = None) -> int:
        """Return this job's DiT checkpoints to the OS once sampling ends.

        The series calls this once sampling has finished: decode, encode and
        join only ever touch the VAE pair, so the ~19.6 GB per card that the
        streamer, shell and reader keep pinned (and that a two-signature run
        would otherwise hold twice over) has no further use in this job. The
        VAEs stay parked, so the first decode after the drop is still an H2D.

        ``devices`` names the cards the job rendered on. The pool spans every
        replica and ``in_use`` is only true while a stage is in flight, so an
        unfiltered drop would free the DiT of a *different* job that happens to
        sit between stages on a card this series never claimed. Only the named
        cards are touched; ``None`` means every replica (single-runtime use).
        ``in_use`` is still checked per card -- it costs nothing and covers a
        release that races a late stage on our own card. The caller is
        responsible for ordering: the drop must happen after every sampler and
        decoder on those cards has finished, because a card's adopted block
        views point into the donor's pinned buffer. ``_builds`` still refuses
        outright: a read in flight would be publishing blocks into a buffer we
        are freeing.
        """
        wanted = None if devices is None else {str(device) for device in devices}
        # best effort: another job may be streaming a checkpoint off the disk
        # under the same gate, and this drop sits in the join's path. Skip and
        # let the idle release catch it rather than stall the tail for a read.
        if not self._switch_lock.acquire(timeout=1.0):
            log.info("keeping the DiT host copies: a checkpoint read is in flight")
            return 0
        try:
            with self._build_lock:
                if self._builds:
                    log.info("keeping the DiT host copies: a checkpoint read is in flight")
                    return 0
            freed = 0
            for rt in self.runtimes:
                if wanted is not None and str(rt.config.device) not in wanted:
                    continue
                if rt.in_use:
                    log.info("keeping the DiT host copy on %s: a job is using it",
                             rt.config.device)
                    continue
                try:
                    if rt.release_dit_host():
                        freed += 1
                except Exception:
                    log.exception("failed to return the DiT host copy on %s",
                                  rt.config.device)
            # no bundle holds a DiT any more; keep only what still has one (a
            # refused drop) so the next pass adopts a live donor, not a ghost
            with self._build_lock:
                self._build_errors.clear()
                self._owners = {}
                for rt in self.runtimes:
                    for key in rt.bundle_keys():
                        self._owners.setdefault(key, rt)
                self._vae_owner = next(
                    (rt for rt in self.runtimes if rt.peek_vaes() is not None), None)
        finally:
            self._switch_lock.release()
        if freed:
            log.info("sampling done: returned the DiT host copy on %d replica(s); "
                     "VAE pairs stay parked", freed)
        return freed

    # ------------------------------------------------------------------
    # text tower: one host copy, rented per prompt encode
    # ------------------------------------------------------------------
    @contextmanager
    def text_encoding(
        self,
        runtime: ModelRuntime,
        on_stage: Callable[[str, float], None] | None = None,
        should_cancel: Callable[[], None] | None = None,
        backend: str | None = None,
    ) -> Iterator[OffloadTextEncoder]:
        """Lend ``runtime`` the text tower until the with-block exits.

        Pass 1 and pass 2 read the same ``context`` tensor, so the tower is only
        needed until ``encode_prompt`` returns; pinning it through both sampling
        passes cost 22.7 GB of host RAM per segment for nothing. Every card
        shares one host copy (an encode that overlaps another adopts the
        resident streamer buffers for free) and the copy is dropped the moment
        the last encode exits.
        """
        encoder = self._acquire_text(runtime, on_stage, should_cancel,
                                     backend=backend)
        try:
            yield encoder
        finally:
            self._release_text_slot()

    def acquire_text(
        self,
        runtime: ModelRuntime,
        on_stage: Callable[[str, float], None] | None = None,
        should_cancel: Callable[[], None] | None = None,
        backend: str | None = None,
    ) -> OffloadTextEncoder:
        """Build/adopt the one shared text tower and keep it until released."""
        return self._acquire_text(runtime, on_stage, should_cancel, backend=backend)

    def release_text(self) -> None:
        """Hand the held tower back; the last holder drops it from every card."""
        self._release_text_slot()

    def _acquire_text(
        self,
        runtime: ModelRuntime,
        on_stage: Callable[[str, float], None] | None,
        should_cancel: Callable[[], None] | None,
        backend: str | None = None,
    ) -> OffloadTextEncoder:
        # A DiT build may be reading 18 GB right now; reading a second 22.7 GB
        # checkpoint on top of it is what took the host down on 2026-11-22, so
        # the two host reads are serialized by the same gate. The build itself
        # happens under the text lock so the other cards wait and then adopt.
        want = (backend or getattr(runtime.config, "te_backend", "native")
                or "native").lower()
        while not self._switch_lock.acquire(timeout=0.1):
            if should_cancel is not None:
                should_cancel()
        try:
            while not self._te_lock.acquire(timeout=0.1):
                if should_cancel is not None:
                    should_cancel()
            try:
                encoder = runtime.peek_text()
                # a tower built for another backend cannot answer this encode;
                # the encode owns the tower, so swap it (cross-job switches only,
                # since the tower is dropped when each prompt finishes)
                if encoder is not None and runtime.text_backend() != want:
                    runtime.drop_text()
                    encoder = None
                if encoder is None:
                    donor = next(
                        (rt.peek_text() for rt in self.runtimes
                         if rt is not runtime and rt.peek_text() is not None
                         and rt.text_backend() == want),
                        None,
                    )
                    encoder = runtime.build_text(on_stage, should_cancel,
                                                 donor=donor, backend=want)
                self._te_active += 1
                return encoder
            finally:
                self._te_lock.release()
        finally:
            self._switch_lock.release()

    def _release_text_slot(self) -> None:
        """The encode is done: once the last one exits, detach the tower.

        The detach itself is cheap: the three replicas share one pinned host
        copy, so the 22.7 GB only becomes free on the last one, and returning
        those pages to the OS is a ``cudaHostFree`` storm (measured 6 s here).
        It runs on its own thread, and the OS-side return is deferred to
        ``flush_text_hosts`` at sampling start so neither the DiT merge nor the
        materials phase waits behind it.
        """
        with self._te_lock:
            self._te_active = max(0, self._te_active - 1)
            if self._te_active or getattr(self.config, "keep_models", False):
                return
            if self._te_dropping:
                return
            self._te_dropping = True
        threading.Thread(target=self._drop_text_later, name="te-drop",
                         daemon=True).start()

    def _drop_text_later(self) -> None:
        with self._te_lock:
            try:
                # an encode may have claimed the tower while this thread waited
                # for the lock; that encode's release posts the next drop
                if self._te_active:
                    return
                self._drop_text_all()
            finally:
                self._te_dropping = False

    def _drop_text_all(self) -> int:
        """Detach every card's text tower and the shared vision weights.

        Caller holds ``_te_lock``: an encode that is being acquired must not
        adopt host buffers that are about to be released. Detaching does not
        return the pages to the OS -- ``flush_text_hosts`` does, later.
        """
        dropped = 0
        for rt in self.runtimes:
            try:
                if rt.drop_text_refs():
                    dropped += 1
            except Exception:
                log.exception("failed to release the text tower on %s", rt.config.device)
        vision = release_vision_hosts()
        try:
            # the pk backend shares its own host vision tower the same way
            from .donor_runtime import release_donor_vision_hosts
            vision += release_donor_vision_hosts()
        except ImportError:
            pass
        if dropped or vision:
            log.info("text tower released on %d replica(s), %d vision tower(s); "
                     "host pages go back at sampling start", dropped, vision)
        return dropped

    def flush_text_hosts(self) -> None:
        """Return the detached tower's pinned pages to the OS.

        Called once sampling starts: the merge is done, so the ``cudaHostFree``
        bill for the 22.7 GB tower no longer sits in front of it. Unconditional
        on purpose -- a flush with nothing pending is a cheap no-op, and the
        detach runs on its own thread, so a "was anything dropped?" check here
        could see the flag unset and leave the pages committed for good.
        """
        flush_host_cache()
        log.info("text tower host pages returned to the OS (sampling window)")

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
        merge_devices: (list[str] | Callable[[], list[str]] | None) = None,
    ) -> ModelBundle:
        bundle = runtime.peek(model, loras)
        if bundle is not None:
            return bundle
        # the key must be the *effective* set (``None`` means the service
        # default / production LoRA), or the owner is registered under an empty
        # signature and no other replica ever finds it to adopt its host blocks
        key = (model, lora_signature(runtime._effective_loras(model, loras)))
        while True:
            with self._build_lock:
                bundle = runtime.peek(model, loras)
                if bundle is not None:
                    return bundle
                owner = self._owners.get(key)
                adopt = (owner is not None and owner is not runtime
                         and owner.peek(model, loras) is not None)
                elected = False
                event = None
                if not adopt:
                    event = self._builds.get(key)
                    elected = event is None
                    if elected:
                        event = threading.Event()
                        self._builds[key] = event
                        self._build_errors.pop(key, None)
            if adopt:
                # the donor's pinned host tensors are ready: build this shell
                # outside the lock so N replicas adopt in parallel
                return runtime.get(
                    model, on_stage=on_stage, should_cancel=should_cancel, loras=loras)
            if elected:
                return self._build_donor(
                    runtime, key, model, on_stage, should_cancel, loras, event,
                    merge_devices=merge_devices)
            # another replica is reading the checkpoint; a second 18 GB read
            # would only double the host traffic, so wait for its pinned copy
            self._add_waiter(key, runtime)
            try:
                while not event.wait(0.05):
                    if should_cancel is not None:
                        should_cancel()
            finally:
                self._remove_waiter(key, runtime)
            error = self._build_errors.get(key)
            if error is not None:
                raise RuntimeError(
                    f"the donor replica failed to load {model!r}: {error}") from error

    def _add_waiter(self, key: tuple[str, tuple[tuple[str, float], ...]],
                    runtime: ModelRuntime) -> None:
        with self._build_lock:
            self._waiters.setdefault(key, {})[runtime] = None

    def _remove_waiter(self, key: tuple[str, tuple[tuple[str, float], ...]],
                       runtime: ModelRuntime) -> None:
        with self._build_lock:
            waiters = self._waiters.get(key)
            if waiters is None:
                return
            waiters.pop(runtime, None)
            if not waiters:
                self._waiters.pop(key, None)

    def _merge_devices(self, key: tuple[str, tuple[tuple[str, float], ...]],
                       runtime: ModelRuntime) -> list[str]:
        """Cards the donor's LoRA merge may spread over: itself + its waiters.

        A waiter is blocked inside ``acquire`` waiting for this very build, so
        its card has no job work in flight; merging a block there cannot steal
        a card from another job. The merge happens before the build event is
        set, so a waiter can never start adopting the host blocks mid-merge.
        """
        with self._build_lock:
            waiters = list(self._waiters.get(key, ()))
        return [runtime.config.device] + [rt.config.device for rt in waiters
                                          if rt is not runtime]

    def _build_donor(
        self,
        runtime: ModelRuntime,
        key: tuple[str, tuple[tuple[str, float], ...]],
        model: str,
        on_stage: Callable[[str, float], None] | None,
        should_cancel: Callable[[], None] | None,
        loras: Any,
        event: threading.Event,
        merge_devices: (list[str] | Callable[[], list[str]] | None) = None,
    ) -> ModelBundle:
        try:
            bundle = self._read_and_register(
                runtime, key, model, on_stage, should_cancel, loras,
                merge_devices=merge_devices)
        except BaseException as exc:
            with self._build_lock:
                self._build_errors[key] = exc
                self._builds.pop(key, None)
            event.set()
            raise
        event.set()
        return bundle

    def _read_and_register(
        self,
        runtime: ModelRuntime,
        key: tuple[str, tuple[tuple[str, float], ...]],
        model: str,
        on_stage: Callable[[str, float], None] | None,
        should_cancel: Callable[[], None] | None,
        loras: Any,
        merge_devices: (list[str] | Callable[[], list[str]] | None) = None,
    ) -> ModelBundle:
        """Read the donor's 18 GB and record it, holding the gate throughout.

        The gate serializes *reads*: two checkpoints streaming off the disk at
        once would double the host traffic for nothing. A ``pair`` with a
        different pass-2 set reaches this while its other cards still sample
        pass 1: the second set is read once here, adopted by the cards waiting
        on this key, and both sets stay resident until ``release_dit_host``
        returns them when sampling ends.
        """
        with self._switch_lock:
            # the caller may have named cards; otherwise borrow every replica
            # parked on this build to spread the merge over. The waiter set is
            # read when the merge starts, not now: the other replicas only
            # reach ``acquire`` a moment later.
            devices = merge_devices or (lambda: self._merge_devices(key, runtime))
            bundle = runtime.get(
                model, on_stage=on_stage, should_cancel=should_cancel,
                loras=loras, merge_devices=devices,
            )
            with self._build_lock:
                owner = self._owners.get(key)
                if owner is None or owner.peek(model, loras) is None:
                    self._owners[key] = runtime
                if self._vae_owner is None:
                    self._vae_owner = runtime
                self._builds.pop(key, None)
            return bundle
