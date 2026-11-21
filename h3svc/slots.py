"""Timeline-position slots for stage latents (the director's ``segment_slots``).

The segment cache is content-addressed: its key carries the prompt, materials,
seed and the upstream segment's key.  That is right for "same inputs -> same
render", but it means editing one segment's prompt orphans every cached
pass-1 latent — a second pass then has nothing to start from and re-renders
the whole first pass.

The director solves this with ``segment_slots__<scope>.json``: a slot table
maps a timeline position to its current file group and to the immediately
previous group (``prev``); second-pass reads pass ``allow_stale=True`` and
fall back to ``prev``.  This module is the same idea for h3svc, stored as one
latent file per position:

    cache/slots/<scope>/pass1/0003.pt   (+ 0003.json)
    cache/slots/<scope>/pass2/0003.pt

``scope`` is the caller's episode/project id when it sends one; without it a
structural digest (model, canvas, fps, per-segment frame geometry, continuity
knobs) plays the role, so a prompt edit keeps the same scope.  Every render
writes its slots; only a request that actually runs a second pass
(``upscale`` set) *reads* a positional pass-1 latent, and only when its own
content key missed.  A plain re-run with an edited prompt therefore renders
pass 1 fresh, while「改了提示词做二采」finds the previous pass-1 render.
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

log = logging.getLogger(__name__)

SLOT_VERSION = 1
STAGE_PASS1 = "pass1"
STAGE_PASS2 = "pass2"
META_NAME = "meta.json"

#: plan fields that make two timelines different, without making them
#: different *generations* of the same timeline: prompt / seed / materials /
#: pass-2 knobs stay out on purpose.
_STRUCT_KEYS = ("model", "fps", "enabled", "continuity_mode", "seam_min",
                "write_head", "audio_context_frames", "x0_lag")


def _digest(body: dict[str, Any]) -> str:
    raw = json.dumps(body, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def scope_digest(plan: dict[str, Any], explicit: Any = None) -> str:
    """Namespace for the slot table: explicit caller scope, else structure."""
    if explicit is not None and str(explicit).strip():
        return "x" + _digest({"version": SLOT_VERSION, "scope": str(explicit).strip()})[:23]
    body = {
        "version": SLOT_VERSION,
        "canvas": [int(plan["width"]), int(plan["height"])],
        "geometry": [
            [int(spec["trim_frames"]), int(spec["export_frames"]),
             int(spec["context_frames"]), bool(spec["pinned"])]
            for spec in plan["segments"]
        ],
    }
    for key in _STRUCT_KEYS:
        body[key] = plan.get(key)
    return _digest(body)[:24]


def _scope_dir(config, scope: str) -> Path:
    return config.cache_dir / "slots" / scope


def slot_paths(config, scope: str, stage: str, index: int) -> tuple[Path, Path]:
    """``(latent_path, meta_path)`` for one position of one stage."""
    root = _scope_dir(config, scope) / stage
    stem = f"{int(index):04d}"
    return root / f"{stem}.pt", root / f"{stem}.json"


def load(config, scope: str, stage: str, index: int) -> dict[str, torch.Tensor] | None:
    """A positional stage latent, or ``None`` when the slot is empty/unreadable."""
    if config.cache_max_bytes <= 0:
        return None
    latent_path, meta_path = slot_paths(config, scope, stage, index)
    if not latent_path.is_file():
        return None
    # sweep evicts at the scope level, so the lease belongs to the scope dir
    with diskcache.lease(_scope_dir(config, scope)):
        try:
            payload = torch.load(str(latent_path), map_location="cpu", weights_only=False)
        except Exception as exc:
            log.warning("slot %s/%s/%d unreadable (%s); dropping it",
                        scope[:12], stage, int(index), exc)
            latent_path.unlink(missing_ok=True)
            return None
        if not isinstance(payload, dict) or "video" not in payload or "audio" not in payload:
            latent_path.unlink(missing_ok=True)
            return None
        meta_path.touch(exist_ok=True)
    return payload


def store(
    config,
    scope: str,
    stage: str,
    index: int,
    video: torch.Tensor,
    audio: torch.Tensor,
    meta: dict[str, Any],
) -> bool:
    """Publish one positional stage latent (best effort, never fatal)."""
    if config.cache_max_bytes <= 0:
        return False
    latent_path, meta_path = slot_paths(config, scope, stage, index)
    try:
        with diskcache.lease(_scope_dir(config, scope)):
            latent_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = latent_path.with_name(
                f".{latent_path.stem}.{os.getpid()}.tmp")
            torch.save({"video": video.detach().to("cpu", torch.float32),
                        "audio": audio.detach().to("cpu", torch.float32)}, str(tmp))
            tmp.replace(latent_path)
            meta_path.write_text(
                json.dumps({"version": SLOT_VERSION, "scope": scope, "stage": stage,
                            "index": int(index), **meta}, ensure_ascii=False),
                encoding="utf-8")
        # one LRU entry per scope: the stamp lives at the scope root
        _scope_dir(config, scope).joinpath(META_NAME).touch(exist_ok=True)
        diskcache.sweep(config.cache_dir, config.cache_max_bytes,
                        keep=(_scope_dir(config, scope),))
        return True
    except Exception as exc:
        log.warning("slot %s/%s/%d publish failed: %s", scope[:12], stage, int(index), exc)
        return False


def describe(config, scope: str) -> dict[str, Any]:
    """Probe a scope for the status endpoint / diagnostics."""
    root = _scope_dir(config, scope)
    out: dict[str, Any] = {"scope": scope, "dir": str(root), "stages": {}}
    for stage in (STAGE_PASS1, STAGE_PASS2):
        files = sorted((root / stage).glob("*.pt")) if (root / stage).is_dir() else []
        out["stages"][stage] = len(files)
    return out
