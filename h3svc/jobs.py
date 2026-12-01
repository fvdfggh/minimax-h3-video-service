from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Sequence

import torch

from .bus import EventLog
from .config import ServiceConfig
from .pipelines import PIPELINES
from .pipelines.base import JobCancelled, JobContext
from .store import CANCELLED, QUEUED, RUNNING, INTERRUPTED, JobStore
from .util import new_job_id, utcnow

log = logging.getLogger(__name__)


class JobManager:
    """One worker per replica: each GPU runs one generation at a time.

    With a single runtime this is the original one-job-at-a-time behaviour;
    with several, submissions are routed to the least loaded replica so N cards
    render N segments concurrently.
    """

    def __init__(
        self,
        config: ServiceConfig,
        store: JobStore,
        bus: EventLog,
        runtimes: Any = None,
    ) -> None:
        self.config = config
        self.store = store
        self.bus = bus
        if runtimes is None:
            runtimes = [None]
        elif not isinstance(runtimes, (list, tuple)):
            runtimes = [runtimes]
        self.runtimes: list[Any] = list(runtimes)
        self._devices = [getattr(runtime, "device", config.device) for runtime in self.runtimes]
        self._configs = [getattr(runtime, "config", config) for runtime in self.runtimes]
        self._queues: list[asyncio.Queue[str | None]] = [asyncio.Queue() for _ in self.runtimes]
        self._pending = [0 for _ in self.runtimes]
        self._executors = [
            ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"h3job{i}")
            for i in range(len(self.runtimes))
        ]
        self._cancel_events: dict[str, threading.Event] = {}
        self._workers: list[asyncio.Task] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._current: list[str | None] = [None for _ in self.runtimes]
        #: replica -> job id that borrowed it for a multi-segment series; new
        #: submissions keep away from these cards until the series ends
        self._claims: dict[int, str] = {}

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        orphans = self.store.mark_orphans()
        for job_id in orphans:
            self.bus.append(job_id, "status", status=INTERRUPTED, finished_at=utcnow())
        if orphans:
            log.warning("marked %d job(s) interrupted after restart", len(orphans))
        self._workers = [
            asyncio.create_task(self._run_worker(i), name=f"h3svc-worker-{i}")
            for i in range(len(self._queues))
        ]

    async def stop(self) -> None:
        for event in list(self._cancel_events.values()):
            event.set()
        for queue in self._queues:
            queue.put_nowait(None)
        for worker in self._workers:
            worker.cancel()
        for worker in self._workers:
            try:
                await worker
            except (asyncio.CancelledError, Exception):
                pass
        self._workers = []
        for executor in self._executors:
            executor.shutdown(wait=False, cancel_futures=True)

    def submit(self, kind: str, params: dict[str, Any]) -> dict[str, Any]:
        if kind not in PIPELINES:
            raise KeyError(kind)
        job = {
            "id": new_job_id(),
            "kind": kind,
            "status": QUEUED,
            "created_at": utcnow(),
            "queued_at": utcnow(),
            "started_at": None,
            "finished_at": None,
            "cancel_requested": False,
            "progress": {"percent": 0.0, "stage": "queued", "message": None},
            "params": params,
            "result": None,
            "error": None,
        }
        index = self._pick_replica()
        job["device"] = self._devices[index]
        self.store.create(job)
        self.bus.append(job["id"], "status", status=QUEUED, created_at=job["created_at"])
        self._pending[index] += 1
        self._queues[index].put_nowait(job["id"])
        return job

    def _pick_replica(self) -> int:
        indexes = list(range(len(self._queues)))
        free = [i for i in indexes if i not in self._claims]
        pool = free or indexes
        return min(pool, key=lambda i: self._pending[i])

    @property
    def replica_cards(self) -> list[int]:
        return list(range(len(self._queues)))

    def replica_available(self, index: int, token: str | None = None) -> bool:
        """Card is free for ``token``: no job running, queued, or claimed elsewhere."""
        if not 0 <= index < len(self._queues):
            return False
        if self._current[index] is not None or not self._queues[index].empty():
            return False
        owner = self._claims.get(index)
        return owner is None or owner == token

    def claim_replica(self, index: int, token: str) -> bool:
        """Reserve a card for one series so new jobs are not routed to it."""
        if not self.replica_available(index, token):
            return False
        self._claims[index] = token
        return True

    def release_claims(self, token: str) -> list[int]:
        released = [index for index, owner in self._claims.items() if owner == token]
        for index in released:
            self._claims.pop(index, None)
        return released

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        job = self.store.get(job_id)
        if job is None:
            return None
        status = job.get("status")
        if status == QUEUED:
            self.store.update(job_id, status=CANCELLED, finished_at=utcnow(), error="cancelled before start")
            self.bus.append(job_id, "status", status=CANCELLED, finished_at=utcnow())
            return self.store.get(job_id)
        if status == RUNNING:
            event = self._cancel_events.get(job_id)
            if event is not None and not event.is_set():
                event.set()
                self.store.update(job_id, cancel_requested=True)
                self.bus.append(job_id, "cancel_requested")
            return self.store.get(job_id)
        return job

    @property
    def queue_size(self) -> int:
        return sum(queue.qsize() for queue in self._queues)

    @property
    def current_job(self) -> str | None:
        running = [job_id for job_id in self._current if job_id is not None]
        return running[0] if running else None

    @property
    def runtime(self) -> Any:
        return self.runtimes[0] if self.runtimes else None

    def replica_status(self) -> list[dict[str, Any]]:
        return [
            {
                "device": self._devices[i],
                "waiting": self._queues[i].qsize(),
                "load": self._pending[i],
                "current": self._current[i],
                "claimed_by": self._claims.get(i),
                "models_loaded": bool(getattr(self.runtimes[i], "loaded", False)),
            }
            for i in range(len(self._queues))
        ]

    async def _run_worker(self, index: int) -> None:
        assert self._loop is not None
        queue = self._queues[index]
        while True:
            job_id = await queue.get()
            if job_id is None:
                queue.task_done()
                break
            try:
                await self._execute(job_id, index)
            except Exception:  # never let one bad job kill the worker
                log.exception("worker %d crashed on job %s", index, job_id)
            finally:
                self._pending[index] -= 1
                queue.task_done()
                if self._pending[index] == 0 and not self._claims.get(index):
                    self._release_gpu_cache(index)
                if not self.config.keep_models:
                    self._release_idle_models()

    def _release_idle_models(self) -> None:
        """Hand back the pinned DiT/text weights once the queue is drained.

        Nothing in the pipeline reads the DiT or the text tower again before
        the next job, and an idle pool keeps ~42 GB pinned (18 GB DiT + 23 GB
        text tower). The VAE pair is parked, not freed, exactly like the
        director's ``vae_pool.park_all``: its host copy stays, so a cold decode
        does not re-read 3.4 GB. Runs on the loop with no await between the
        idle check and the drops, so a submission cannot slip in and have its
        weights freed under it. ``--keep-models`` skips this to keep the next
        job warm.
        """
        if self.current_job is not None or self.queue_size:
            return
        pools = {id(handle.pool): handle.pool for handle in self.runtimes
                 if getattr(handle, "pool", None) is not None}
        released = sum(pool.release_idle() for pool in pools.values())
        if released:
            log.info("queue drained: released the DiT of %d idle replica(s); "
                     "VAE pairs stay parked in host RAM", released)


    def _release_gpu_cache(self, index: int) -> None:
        """Hand the allocator's reserved blocks back once a card goes idle.

        Every tensor is already back on the host after a job, but the CUDA
        caching allocator would otherwise keep ~16 GB per card reserved for a
        job that may never come.
        """
        if not torch.cuda.is_available():
            return
        try:
            with torch.cuda.device(self._devices[index]):
                torch.cuda.empty_cache()
        except Exception:
            log.exception("emptying the CUDA cache on %s failed", self._devices[index])

    async def _execute(self, job_id: str, index: int) -> None:
        job = self.store.get(job_id)
        if job is None or job.get("status") != QUEUED:
            return
        func: Callable[[JobContext, dict[str, Any]], dict[str, Any]] = PIPELINES[job["kind"]]
        cancel_event = threading.Event()
        self._cancel_events[job_id] = cancel_event
        self._current[index] = job_id
        ctx = JobContext(
            job, self._configs[index], self.bus, self.store, cancel_event,
            app_runtime=self.runtimes[index], manager=self, replica_index=index,
        )
        ctx.record_start()
        try:
            assert self._loop is not None
            result = await self._loop.run_in_executor(
                self._executors[index], self._call_pipeline, func, ctx,
                job.get("params") or {}, self._devices[index],
            )
            # a coroutine pipeline (the series coordinator) hands its GPU work
            # to run_in_replica; the executor slot above is free again.
            if inspect.isawaitable(result):
                result = await result
            if cancel_event.is_set():
                ctx.record_cancelled()
            else:
                ctx.record_success(result)
        except JobCancelled:
            ctx.record_cancelled()
        except Exception as exc:
            detail = traceback.format_exc()
            log.error("job %s failed: %s", job_id, exc)
            ctx.record_failure(f"{type(exc).__name__}: {exc}", detail)
        finally:
            self._cancel_events.pop(job_id, None)
            self._current[index] = None
            # a series hands back the cards it borrowed; if it died mid-way the
            # claims would otherwise strand replicas for the rest of the process
            self.release_claims(job_id)
            release = getattr(self.runtimes[index], "release_upscaler", None)
            if release is not None:
                try:
                    release()
                except Exception:
                    log.exception("releasing the upscaler failed")
            try:
                pruned = self.store.prune(self.config.keep_jobs)
                for old in pruned:
                    self.bus.clear(old)
            except Exception:
                log.exception("pruning job records failed")

    @staticmethod
    def _call_pipeline(
        func: Callable[[JobContext, dict[str, Any]], dict[str, Any]],
        ctx: JobContext,
        params: dict[str, Any],
        device: str,
    ) -> dict[str, Any]:
        # CUDA's current device is per thread; int8 kernels export DLPack and
        # refuse a tensor whose index differs from the thread's current device
        if torch.cuda.is_available():
            torch.cuda.set_device(device)
        return func(ctx, params)

    async def run_in_replica(self, index: int, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Run ``fn`` on replica ``index``'s worker thread with its device bound.

        The series coordinator is a coroutine, so it hands every GPU stage to a
        replica explicitly. Only the queue may start jobs, so this cannot race
        another job on the same thread.
        """
        call = functools.partial(fn, *args, **kwargs)
        assert self._loop is not None, "JobManager.start() has not run"
        runtime = getattr(self.runtimes[index], "runtime", self.runtimes[index])
        # marks the card busy for the pool's signature switch: dropping the
        # shared pinned weights under a live sampler is not recoverable
        if runtime is not None and hasattr(runtime, "begin_use"):
            runtime.begin_use()
        try:
            return await self._loop.run_in_executor(
                self._executors[index], self._bind_device(index, call),
            )
        finally:
            if runtime is not None and hasattr(runtime, "end_use"):
                runtime.end_use()

    def _bind_device(self, index: int, call: Callable[[], Any]) -> Callable[[], Any]:
        device = self._devices[index]

        def run() -> Any:
            if torch.cuda.is_available():
                torch.cuda.set_device(device)
            return call()

        return run

    # ------------------------------------------------------------------
    # prewarm: host-side DiT preparation that overlaps the prompt phase
    # ------------------------------------------------------------------
    def prewarm_dit(
        self,
        anchor: int,
        model: str,
        loras: Any = None,
        should_cancel: Callable[[], None] | None = None,
    ) -> dict[int, bool]:
        """Construct every replica's DiT shell ahead of sampling (blocking).

        Must run off the card workers -- the series hands it to a background
        thread while the prompt phase encodes on all cards. No GPU work, no
        pinned memory and no LoRA merge happen here.
        """
        pool = getattr(self.runtimes[anchor], "pool", None)
        if pool is not None:
            return pool.prewarm_dit(anchor, model, loras, should_cancel)
        runtime = getattr(self.runtimes[anchor], "runtime", self.runtimes[anchor])
        return {anchor: runtime.prewarm_dit(model, loras, should_cancel=should_cancel)}

    def drop_prewarm(self) -> int:
        dropped = 0
        seen: set[int] = set()
        for handle in self.runtimes:
            pool = getattr(handle, "pool", None)
            if pool is not None:
                if id(pool) in seen:
                    continue
                seen.add(id(pool))
                dropped += pool.drop_prewarm()
                continue
            runtime = getattr(handle, "runtime", handle)
            if runtime is not None and hasattr(runtime, "drop_prewarm"):
                dropped += int(runtime.drop_prewarm())
        return dropped

    def flush_text_hosts(self) -> None:
        """Return the detached text tower's pinned pages to the OS (pool-wide).

        The pool only detaches when the last encode releases the tower; the
        ``cudaHostFree`` storm that follows is paid here, in the sampling
        window, instead of in front of the DiT merge.
        """
        seen: set[int] = set()
        for handle in self.runtimes:
            pool = getattr(handle, "pool", None)
            if pool is None or id(pool) in seen:
                continue
            seen.add(id(pool))
            pool.flush_text_hosts()

    def release_dit_hosts(self, devices: Sequence[str] | None = None) -> int:
        """Hand this job's DiT checkpoints back to the OS once sampling is over.

        Blocking (the host free is a multi-second ``cudaHostFree`` storm), so
        the series dispatches it to a thread. ``devices`` limits the drop to
        the cards the job rendered on -- see ``ReplicaPool.release_dit_host``.
        """
        wanted = None if devices is None else {str(device) for device in devices}
        freed = 0
        seen: set[int] = set()
        for handle in self.runtimes:
            pool = getattr(handle, "pool", None)
            if pool is not None:
                if id(pool) in seen:
                    continue
                seen.add(id(pool))
                freed += int(pool.release_dit_host(devices))
                continue
            runtime = getattr(handle, "runtime", handle)
            release = getattr(runtime, "release_dit_host", None)
            if release is None:
                continue
            if wanted is not None:
                device = getattr(handle, "device", None) or getattr(runtime, "device", None)
                if device is None or str(device) not in wanted:
                    continue
            freed += int(bool(release()))
        return freed
