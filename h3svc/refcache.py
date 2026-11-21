"""Global, cross-run cache of VAE-encoded material image latents.

The in-process :class:`~h3svc.materials.MaterialLatentCache` already avoids
re-encoding a reference image that several segments of one run share, but its
keys carry a per-process tag: restart the service (or run on another replica
that has not encoded that file yet) and the same upload is encoded again.

This layer is keyed by the *file bytes* (sha256 computed at upload validation)
plus everything that changes the encoder's output — canvas, reference sizing,
the video-VAE checkpoint fingerprint and dtype — so the lookup does not need a
loaded VAE at all.  ``render_clip`` probes it before ``runtime.get()`` builds
the bundle, attaches every hit to its block, and only the misses ever move the
encoder onto a card.  Entries are fp32 CPU latents in ``cache/ref_latents`` and
share the disk LRU budget with results / segments / latents / slots.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import torch

from . import diskcache
from .models.specs import CHECKPOINT_SPECS

log = logging.getLogger(__name__)

SPECS = {spec.key: spec for spec in CHECKPOINT_SPECS}

KIND = "ref_latents"
LATENT_NAME = "latent.pt"
META_NAME = "meta.json"
VERSION = 1


def entry_key(*parts: Any) -> str:
    raw = json.dumps([VERSION, *parts], sort_keys=True, ensure_ascii=False,
                     default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def encoder_tag(config) -> dict[str, Any]:
    """Video-VAE identity without loading it: the checkpoint's stat + dtype.

    Mirrors ``_load_vaes``: both VAEs live on the host and the encoder dtype is
    fp16 on CUDA, fp32 otherwise.  A missing checkpoint leaves the tag unused —
    the build fails later with the usual message.
    """
    spec = SPECS["video_vae"]
    path = config.models_dir / spec.folder / spec.filename
    try:
        stat = path.stat()
        fingerprint = {"name": path.name, "bytes": stat.st_size,
                       "mtime_ns": stat.st_mtime_ns}
    except OSError:
        fingerprint = {"name": path.name, "missing": True}
    device = torch.device(config.device)
    dtype = "float16" if device.type == "cuda" else "float32"
    return {"video_vae": fingerprint, "dtype": dtype}


class RefLatentStore:
    """One directory per entry; no-op when the disk cache is disabled."""

    def __init__(self, config) -> None:
        self.config = config
        self.root = config.cache_dir / KIND
        self.enabled = config.cache_max_bytes > 0

    def _dir(self, key: str) -> Path:
        return self.root / key

    def get(self, key: str) -> torch.Tensor | None:
        if not self.enabled:
            return None
        root = self._dir(key)
        path = root / LATENT_NAME
        if not path.is_file():
            return None
        with diskcache.lease(root):
            try:
                payload = torch.load(str(path), map_location="cpu", weights_only=False)
            except Exception as exc:
                log.warning("ref latent %s unreadable (%s); dropping it", key[:16], exc)
                path.unlink(missing_ok=True)
                return None
            if not isinstance(payload, dict) or "latent" not in payload:
                path.unlink(missing_ok=True)
                return None
            diskcache.touch(root)
            return payload["latent"]

    def put(self, key: str, latent: torch.Tensor, meta: dict[str, Any]) -> bool:
        if not self.enabled:
            return False
        root = self._dir(key)
        try:
            with diskcache.lease(root):
                root.mkdir(parents=True, exist_ok=True)
                tmp = root / f".{LATENT_NAME}.{os.getpid()}.tmp"
                torch.save({"latent": latent.detach().to("cpu", torch.float32)}, str(tmp))
                tmp.replace(root / LATENT_NAME)
                (root / META_NAME).write_text(
                    json.dumps({"version": VERSION, "key": key, **meta},
                               ensure_ascii=False, sort_keys=True),
                    encoding="utf-8")
            diskcache.sweep(self.config.cache_dir, self.config.cache_max_bytes,
                            keep=(root,))
            return True
        except Exception as exc:
            log.warning("ref latent %s publish failed: %s", key[:16], exc)
            return False
