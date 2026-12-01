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

``<scope>`` for pass-1 slots never carries the pass-2 weights (that is what
lets a 「仅一采」 run feed the 「仅二采」 run that follows it, and those two are
the documented way to switch weight sets); pass-2 slots use
:func:`scope_digest_pass2`, which adds the pass-2 checkpoint / LoRA when it
differs, so a pass-2 latent is never reused as an anchor by other weights.

``scope`` is the caller's episode/project id when it sends one; without it a
structural digest (model, canvas, fps, per-segment frame geometry, continuity
knobs) plays the role, so a prompt edit keeps the same scope.  Every render
writes its pass-1 slot; only a request that actually runs a second pass
(``upscale`` set) writes pass-2 slots and *reads* a positional pass-1 latent,
and only when its own content key missed.  A plain re-run with an edited prompt
therefore renders pass 1 fresh, while「改了提示词做二采」finds the previous
pass-1 render.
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

#: 2: the slot namespace now carries the continuity structure (mode / seam /
#: write_head / x0_lag) even when the caller sends an explicit scope, so a
#: continue run can never start its second pass from a guide-era pass-1 latent.
SLOT_VERSION = 2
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


def _lora_names(value: Any) -> list[list[Any]]:
    return [[Path(path).name, strength] for path, strength in (value or ())]


def _second_structure(plan: dict[str, Any]) -> dict[str, Any] | None:
    """Pass-2 model config when it differs and a second pass actually runs.

    Same rule as ``series.second_plan_key`` (kept local: series imports this
    module). ``None`` leaves the historical scope digest untouched.
    """
    if plan.get("upscale") is None:
        return None
    model2 = plan.get("second_model") or plan.get("model")
    loras2 = plan.get("second_loras")
    backend2 = plan.get("second_attention_backend") or ""
    differs = (model2 != plan.get("model")
               or (loras2 is not None and _lora_names(loras2) != _lora_names(plan.get("loras")))
               or backend2 != (plan.get("attention_backend") or ""))
    if not differs:
        return None
    return {
        "model": model2,
        "attention_backend": backend2,
        "loras": None if loras2 is None else _lora_names(loras2),
    }


def _structure(plan: dict[str, Any]) -> dict[str, Any]:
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
    return body


def _scope_name(structure: dict[str, Any], explicit: Any) -> str:
    if explicit is not None and str(explicit).strip():
        return "x" + _digest({"scope": str(explicit).strip(), "structure": structure})[:23]
    return _digest(structure)[:24]


def scope_digest(plan: dict[str, Any], explicit: Any = None) -> str:
    """Pass-1 slot namespace: explicit caller scope, else structure.

    Pass-1 latents do not depend on the pass-2 weights, so those stay out of
    this digest: a 「仅一采」 run and the 「仅二采」 run that follows it (with a
    different checkpoint / LoRA) must land in the same namespace, otherwise
    the second pass cannot find the first pass's latents at all.  The
    structure is part of both variants: the latents in one position are only
    interchangeable when they were rendered by the same continuity mechanism,
    no matter which episode id the caller names.
    """
    return _scope_name(_structure(plan), explicit)


def scope_digest_pass2(plan: dict[str, Any], explicit: Any = None) -> str:
    """Pass-2 slot namespace: the pass-1 structure plus the pass-2 weights.

    A pass-2 latent *is* produced by the pass-2 checkpoint / LoRA, so a
    differing set gets its own namespace and can never be reused as an anchor
    by a run that resamples with other weights.
    """
    structure = _structure(plan)
    second = _second_structure(plan)
    if second is not None:
        structure["second"] = second
    return _scope_name(structure, explicit)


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
