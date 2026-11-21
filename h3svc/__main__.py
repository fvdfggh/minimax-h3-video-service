from __future__ import annotations

import logging
import sys

from aiohttp import web

from . import SERVICE_NAME, __version__, diskcache
from .api import create_app
from .bus import EventLog
from .config import config_from_args
from .jobs import JobManager
from .models.replicas import ReplicaPool
from .models.runtime import configure_material_cache
from .models.te_runtime import configure_vision_cache
from .pipelines import PIPELINES
from .store import JobStore


def _size(num: int) -> str:
    if num >= 1 << 30:
        return f"{num / (1 << 30):.2f} GB"
    return f"{num / (1 << 20):.1f} MB"


def main(argv: list[str] | None = None) -> int:
    config = config_from_args(argv)
    logging.basicConfig(
        level=getattr(logging, config.log_level, logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("h3svc")
    config.ensure_dirs()

    configure_material_cache(config.material_cache_entries, config.material_cache_bytes)
    configure_vision_cache(config.vision_cache_bytes, config.vision_cache_items)
    stale = diskcache.cleanup_temp(config.cache_dir)
    swept = diskcache.sweep(config.cache_dir, config.cache_max_bytes, force=True)
    if config.cache_max_bytes:
        log.info(
            "disk cache %s budget, %s in use, %d stale temp files removed",
            _size(config.cache_max_bytes), _size(swept.get("bytes", 0)), stale,
        )
    else:
        log.info("disk result/segment cache disabled (--cache-none)")
    log.info(
        "memory cache material %d entries / %.0f MB, vision %d entries / %.0f MB",
        config.material_cache_entries, config.material_cache_bytes / (1 << 20),
        config.vision_cache_items, config.vision_cache_bytes / (1 << 20),
    )

    store = JobStore(config.jobs_dir)
    store.load()
    bus = EventLog(config.events_dir)
    pool = ReplicaPool(config)
    manager = JobManager(config, store, bus, pool.handles)
    app = create_app(config, store, bus, manager)

    log.info("%s %s", SERVICE_NAME, __version__)
    log.info("listen  http://%s:%d", config.host, config.port)
    log.info("data    %s", config.data_dir)
    log.info("comfyui %s", config.comfyui_dir)
    log.info("models  %s", config.models_dir)
    log.info("device  %s (%s), replicas %d", config.device, config.dtype, len(pool.devices))
    log.info("pipelines %s", sorted(PIPELINES))
    for label, path in (("models", config.models_dir), ("tokenizer", config.tokenizer_dir)):
        if not path.is_dir():
            log.warning("%s dir not found: %s "
                        "(point --comfyui-dir at the ComfyUI portable root)", label, path)
    try:
        web.run_app(
            app,
            host=config.host,
            port=config.port,
            access_log=logging.getLogger("h3svc.access"),
            shutdown_timeout=5.0,
        )
    except KeyboardInterrupt:
        log.info("interrupted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
