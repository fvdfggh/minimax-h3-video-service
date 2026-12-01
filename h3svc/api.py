from __future__ import annotations

import asyncio
import functools
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

from aiohttp import web

from . import SERVICE_NAME, __version__
from . import diskcache
from . import export as export_mod
from . import materials
from . import transfer
from .bus import EventLog
from .config import ServiceConfig
from .continuity import (
    DEFAULT_CONTEXT_FRAMES,
    DEFAULT_X0_LAG,
    X0_LAG_FINAL,
    normalize_x0_lag,
    resolve_continuity_mode,
    snap_context_frames,
)
from .jobs import JobManager
from .models.runtime import clear_material_cache, dit_derived
from .models.specs import CHECKPOINT_SPECS
from .models.upscaler import (
    MODE_MEGAPIXELS,
    MODE_P,
    MODE_SCALE,
    MODE_TARGET_DIMENSIONS,
    target_final_pixels,
)
from .pipelines import PIPELINES
from .pipelines.inventory import dependencies, scan_models
from .pipelines.series import segment_geometry
from .sampling import (
    DEFAULT_SAMPLER,
    DEFAULT_SCHEDULER,
    SAMPLER_NAMES,
    SCHEDULER_NAMES,
    fewstep_sigmas,
    normalize_sampler,
    normalize_scheduler,
)
from .store import TERMINAL, JobStore
from .util import monotonic, safe_filename, safe_subfolder, utcnow, valid_job_id, within

log = logging.getLogger(__name__)


def _json(payload: Any, status: int = 200) -> web.Response:
    return web.json_response(payload, status=status, dumps=lambda obj: json.dumps(obj, ensure_ascii=False))


def _error(message: str, status: int = 400, **extra: Any) -> web.Response:
    payload = {"ok": False, "error": message}
    payload.update(extra)
    return _json(payload, status=status)


def _config(request: web.Request) -> ServiceConfig:
    return request.app["config"]


def _store(request: web.Request) -> JobStore:
    return request.app["store"]


def _bus(request: web.Request) -> EventLog:
    return request.app["bus"]


def _manager(request: web.Request) -> JobManager:
    return request.app["manager"]


def _public_job(app: web.Application, job: dict[str, Any]) -> dict[str, Any]:
    item = dict(job)
    job_id = item["id"]
    item["url"] = f"/v1/generations/{job_id}"
    result = item.get("result")
    if isinstance(result, dict):
        files = []
        for entry in result.get("files") or []:
            if not isinstance(entry, dict):
                continue
            row = dict(entry)
            name = row.get("name")
            subfolder = row.get("subfolder") or job_id
            if name:
                row["url"] = f"/v1/generations/{job_id}/files/{quote(str(name))}"
                row["view_url"] = (
                    f"/view?filename={quote(str(name))}&subfolder={quote(str(subfolder))}&type=output"
                )
            files.append(row)
        item["result"] = {**result, "files": files}
    return item


def _comfy_modules_loaded() -> list[str]:
    prefixes = ("comfy", "comfy_extras", "comfy_api_nodes", "folder_paths")
    loaded = set()
    for name in sys.modules:
        if name in prefixes or any(name.startswith(prefix + ".") for prefix in prefixes):
            loaded.add(name.split(".")[0])
        elif name.startswith("ComfyUI_MiniMaxH3_Director"):
            loaded.add(name.split(".")[0])
    return sorted(loaded)


_CUDA_INVENTORY: dict[int, dict[str, Any]] | None = None


def _cuda_inventory() -> dict[int, dict[str, Any]]:
    """本机每张可见 CUDA 卡的序号 / 名字 / 显存（进程内只探测一次）。

    ``/v1/health`` 要告诉剧本台「这台机器插了哪几张卡、服务只用了其中几张」。
    以前只回设备串（``cuda:0``），前端只能拿本机 nvidia-smi 的名字去凑 ——
    多机部署时那是另一台机器的名字。名字由服务自己在目标机上取。
    """
    global _CUDA_INVENTORY
    if _CUDA_INVENTORY is not None:
        return _CUDA_INVENTORY
    info: dict[int, dict[str, Any]] = {}
    try:
        import torch

        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                info[i] = {"index": i, "name": str(props.name), "vramTotal": int(props.total_memory)}
    except Exception:  # noqa: BLE001 - 探显卡失败不能让健康检查 500
        info = {}
    _CUDA_INVENTORY = info
    return info


def _device_index(device: str) -> int | None:
    """``cuda:2`` → 2；``cuda`` → 0；``cpu`` → None。"""
    text = str(device or "").strip().lower()
    if not text.startswith("cuda"):
        return None
    tail = text.partition(":")[2]
    if not tail:
        return 0
    try:
        return int(tail)
    except ValueError:
        return None


def _gpu_free(index: int | None) -> int | None:
    """这张卡此刻还剩多少显存（字节）；读不到返回 ``None``。

    ``vramTotal`` 是装机的固定值（``_cuda_inventory`` 缓存一次）；空闲显存
    随任务起伏，必须每次现读。剧本台的「谁空着」读的是这里，不是剧本台
    后端那台机器的 nvidia-smi —— 多机部署时那是另一台。
    """
    if index is None:
        return None
    try:
        import torch

        if torch.cuda.is_available():
            free, _total = torch.cuda.mem_get_info(index)
            return int(free)
    except Exception:  # noqa: BLE001 - 探显存失败不能让健康检查 500
        return None
    return None


def _gpu_rows(devices: tuple[str, ...], replicas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """每个副本一行：副本号（= pipeline_cards 里的号）、物理卡号、名字、显存。"""
    inventory = _cuda_inventory()
    rows: list[dict[str, Any]] = []
    for i, device in enumerate(devices):
        index = _device_index(device)
        meta = inventory.get(index) if index is not None else None
        row = replicas[i] if i < len(replicas) else {}
        rows.append(
            {
                "replica": i,
                "device": device,
                "index": index,
                "name": (meta or {}).get("name") or device,
                "vramTotal": int((meta or {}).get("vramTotal") or 0),
                "vramFree": _gpu_free(index),
                "loaded": bool(row.get("models_loaded")),
                "current": row.get("current"),
            }
        )
    return rows


async def health(request: web.Request) -> web.Response:
    config = _config(request)
    manager = _manager(request)
    counts = _store(request).counts()
    replicas = manager.replica_status()
    devices = list(config.replica_devices)
    return _json(
        {
            "ok": True,
            "service": SERVICE_NAME,
            "version": __version__,
            "uptime_s": round(monotonic() - request.app["started"], 1),
            "queue": {"waiting": manager.queue_size, "current": manager.current_job},
            "replicas": replicas,
            "jobs": counts,
            "pipelines": sorted(PIPELINES),
            "paths": {
                "data": str(config.data_dir),
                "output": str(config.output_dir),
                "cache": str(config.cache_dir),
                "models": str(config.models_dir),
            },
            "device": config.device,
            "devices": devices,
            # 副本明细（UI 的选卡勾选 = replica 号，显示物理卡号 + 卡名）
            "gpus": _gpu_rows(tuple(devices), replicas),
            # 这台机器上全部可见 CUDA 卡；比 gpus 多 = 有卡没被服务用上
            "cuda_devices": [
                {**meta, "vramFree": _gpu_free(meta.get("index"))}
                for _, meta in sorted(_cuda_inventory().items())
            ],
            "dtype": config.dtype,
            "models_loaded": any(row["models_loaded"] for row in replicas),
            "comfy_modules_loaded": _comfy_modules_loaded(),
        }
    )


async def index(request: web.Request) -> web.Response:
    return _json(
        {
            "service": SERVICE_NAME,
            "version": __version__,
            "endpoints": [
                "GET /v1/health",
                "POST /upload/image (multipart image/file -> {name, subfolder, type: input})",
                "POST /v1/generations {prompt, width?, height?, num_frames?, steps?, seed?,"
                " guidance?, sampler?, scheduler?, model?: unet file name|ref2va|fl2va,"
                " upscale?: {mode: megapixels|p|'scale by multiplier'|'target dimensions',"
                " megapixels?, p?, scale?, width?, height?, align?},"
                " second_stage?: off|pair|direct, second?: {steps?, seed?, sigmas?,"
                " shift_video?, shift_audio?, sampler?,"
                " model?: same|unet file name|ref2va|fl2va,"
                " loras?, attention_backend?},"
                " second_seed?/second_sigmas?/second_sampler?/second_run_model?,"
                " loras?: [name|{name, strength}], run_model?,"
                " attention_backend?: existing|comfy_kitchen_int8|sol_sm75_all_int8,"
                " vae?: sol|video (pixel decoder, default sol), "
                " upscale_megapixels? (legacy scalar),"
                " keyframes?: [{image|video|audio|text, frame_index?, noise_aug?, fit?}],"
                " references?: [{image}],"
                " videos?: [{video, audio?}], audios?: [{audio}],"
                " pass1?: {steps?, sigmas?, seed?, shift_video?, shift_audio?,"
                " sampler?, scheduler?},"
                " pass2?: {sigmas?|steps?, seed?, shift_video?, shift_audio?},"
                " ref_image_size? (= match|max), ref_max_size? (alias)}",
                "POST /v1/generations {kind: series, segments: [{prompt, seed?, keyframes?, references?}],"
                " references?, ref_image_size?, upscale?, second_stage?: off|pair|direct,"
                " continuity?: {...}, indices?: [0-based selection, the"
                " director's runSelectEnabled+runSelection],"
                " vae?: sol|video (pixel decoder, default sol), "
                " pipeline_cards?: '关闭' or [replica indices], pipeline_split?: 'auto'}",
                "POST /v1/generations {kind: probe|mapping}",
                "GET /v1/generations",
                "GET /v1/generations/{id}",
                "POST /v1/generations/{id}/cancel",
                "GET /v1/generations/{id}/events",
                "GET /v1/generations/{id}/files/{name}",
                "POST /v1/generations/{id}/export {indices?, mode?: piecewise|continuous,"
                " source?: 1st|2nd} -> {files, skipped, export_dir, mode, source}",
                "GET|POST /v1/generations/{id}/export/status {indices?, source?}",
                "GET /v1/generations/{id}/second_sample_status",
                "GET /v1/generations/{id}/exports/{name}",
                "POST /v1/cache/clear {clear_all?: bool} -> {cleared}",
                "GET /v1/models",
                "POST /v1/probe",
                "GET /view?filename=&subfolder=&type=output",
                "POST /upload/image",
            ],
        }
    )


GENERATE_DEFAULTS: dict[str, Any] = {
    "model": "ref2va",
    "width": 864,
    "height": 480,
    "num_frames": 197,
    "fps": 24,
    "steps": 3,
    "seed": 0,
    "guidance": 1.0,
    "sampler": "res_multistep",
    "scheduler": "simple",
    "shift_video": 12.0,
    "shift_audio": 3.0,
    # legacy scalar for the megapixel mode (0 = single pass); the `upscale`
    # object below is the full four-mode form and wins over nothing else
    "upscale_megapixels": 0.0,
    # reference-image canvas fit, the director's two stills modes: "match" =
    # downscale into the canvas budget, "max" = cap the short edge at 2048 px
    "ref_image_size": "match",
}

#: Second-pass knobs the director exposes (``second_seed`` / ``second_sigmas``
#: / ``second_sampler`` / ``second_run_model`` plus the ``second`` object).
SECOND_FIELDS = {"steps", "seed", "shift_video", "shift_audio", "sigmas",
                 "sampler", "model", "loras", "attention_backend"}
SECOND_STAGES = ("off", "pair", "direct")
SECOND_STAGE_ALIASES = {"only_first": "off", "first": "off",
                        "first_and_second": "pair", "both": "pair",
                        "only_second": "direct", "second_only": "direct"}
#: Follow values for ``second_sampler`` (the director's SECOND_SAMPLER_FOLLOW).
SECOND_SAMPLER_FOLLOW = ("", "跟随一采")
#: The director's "use the same model as pass 1" choices (``RUN_MODEL_CHOICES[0]``).
#: The two passes now carry independent model configs (checkpoint / LoRAs /
#: attention backend), so ``second.model`` also takes a concrete checkpoint.
SECOND_MODEL_SAME = ("", "same", "model", "主模型", "主模型 (model)")
#: The director's model-branch widget. Only the main branch exists here: the
#: checkpoint is picked with ``model``, so the backup branches are rejected
#: instead of silently rendering with the main one.
RUN_MODEL_MAIN = SECOND_MODEL_SAME
RUN_MODEL_BACKUP = ("model_b", "备用模型 1", "备用模型 1 (model_b)",
                    "model_c", "备用模型 2", "备用模型 2 (model_c)")

#: DiT attention backends this build can actually run: the vendored Star7 SM75
#: Sol all-int8 kernel, Comfy Kitchen's int8 path, and plain SDPA ("existing").
#: The rest of the director's ``STAR7_ATTENTION_BACKENDS`` list needs binaries
#: this service does not ship and is rejected rather than silently downgraded.
ATTENTION_BACKENDS = {"": "", "existing": "existing",
                      "comfy_kitchen_int8": "comfy_kitchen_int8",
                      "sol": "sol_sm75_all_int8",
                      "sol_sm75_all_int8": "sol_sm75_all_int8"}

#: Pixel decoders: the stock 36-block video VAE and the 24-block Sol variant.
#: Both map the same normalized latents, so the choice only affects decode.
VAE_CHOICES = {"video": "video", "video_vae": "video",
               "sol": "sol", "sol_vae": "sol"}

#: Text-encoder backends a request may name, independent of how the service was
#: launched. ``native`` is the shipped Qwen3-VL tower; ``pk`` is the optional
#: Qwen3.5 donor + Plato's Key projection (needs the donor / key files on disk).
TE_BACKENDS = {"native": "native", "pk": "pk"}

UPSCALE_FIELDS = {"mode", "megapixels", "p", "scale", "width", "height", "align"}
UPSCALE_MODES = {MODE_MEGAPIXELS, MODE_P, MODE_SCALE, MODE_TARGET_DIMENSIONS}
UPSCALE_MODE_ALIASES = {"scale by multiplier": MODE_SCALE, "multiplier": MODE_SCALE}

GENERATE_FIELDS = {"kind", "prompt", "references", "keyframes", "videos", "audios",
                   "pass1", "pass2", "second", "second_stage", "second_only",
                   "second_seed", "second_sigmas", "second_sampler",
                   "second_run_model", "run_model", "attention_backend", "vae",
                   "te_backend",
                   "upscale", "loras", "ref_max_size",
                   *GENERATE_DEFAULTS}

SERIES_FIELDS = {
    "kind", "segments", "continuity", "model", "width", "height", "num_frames",
    "fps", "steps", "seed", "guidance", "sampler", "scheduler",
    "shift_video", "shift_audio",
    "upscale_megapixels", "upscale", "ref_image_size", "ref_max_size",
    "references", "videos", "audios", "pass1", "pass2", "second",
    "second_stage", "second_only", "second_seed", "second_sigmas",
    "second_sampler", "second_run_model", "run_model", "attention_backend",
    "vae", "te_backend", "loras", "scope", "indices", "pipeline_cards", "pipeline_split",
}
SEGMENT_FIELDS = {"prompt", "seed", "num_frames", "continuity", "keyframes",
                  "references", "videos", "audios"}

#: The official R2V node's input budget.
MAX_REFERENCE_IMAGES = 9
MAX_REFERENCE_VIDEOS = 3
MAX_REFERENCE_AUDIOS = 3
PASS1_FIELDS = {"steps", "seed", "shift_video", "shift_audio", "sigmas",
                "sampler", "scheduler"}
CONTINUITY_FIELDS = {"enabled", "mode", "context_frames", "seam_min", "write_head",
                     "audio_context_frames", "x0_lag"}


def _number(data: dict[str, Any], name: str, cast: type, low: float, high: float) -> Any:
    value = data.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"`{name}` must be a number")
    value = cast(value)
    if not (low <= value <= high):
        raise ValueError(f"`{name}` must be within [{low}, {high}]")
    return value


_DIT_KEY_TO_SHORT = {"dit_ref2va": "ref2va", "dit_fl2va": "fl2va", "dit_hybrid": "hybrid"}
_DIT_SHORT_KINDS = frozenset(_DIT_KEY_TO_SHORT.values())


def _model_kind(value: Any, config: ServiceConfig) -> str | None:
    """``model`` → a canonical selector the runtime can load, else None.

    Accepts the short kinds (``ref2va`` / ``fl2va`` / ``hybrid``), the spec keys
    (``dit_ref2va`` …), any DiT filename listed in ``CHECKPOINT_SPECS``, or **any**
    ``.safetensors`` actually present in ``<models>/unet``. Bare filenames resolve
    to their file so the剧本台's dropdown (the directory listing) round-trips: what
    ``/v1/models`` reports is exactly what ``model`` accepts. A file that is not on
    disk is still refused here -- selecting the wrong checkpoint must fail up front.
    """
    text = str(value or "").strip()
    if not text:
        return None
    low = text.lower()
    if low in _DIT_SHORT_KINDS:
        return low
    for key, short in _DIT_KEY_TO_SHORT.items():
        if low == key:
            return short
    for spec in CHECKPOINT_SPECS:
        if spec.kind == "dit" and spec.filename.lower() == low:
            return _DIT_KEY_TO_SHORT.get(spec.key, spec.filename)
    unet = (config.models_dir / "unet")
    try:
        candidate = (unet / text).resolve()
        root = unet.resolve()
    except OSError:
        return None
    if candidate.is_file() and candidate.parent == root:
        return candidate.name
    return None


def _render_params(data: dict[str, Any], config: ServiceConfig) -> dict[str, Any]:
    """Validate the render knobs ``generate`` and ``series`` share."""
    params: dict[str, Any] = {}

    raw_model = data.get("model") or GENERATE_DEFAULTS["model"]
    model = _model_kind(raw_model, config)
    if model is None:
        raise ValueError(
            f"`model`={str(raw_model)!r} is not a runnable checkpoint; use "
            "'ref2va' / 'fl2va' / 'hybrid' or a unet file name from "
            "`/v1/models` capabilities.model_files")
    params["model"] = model

    for name, cast, low, high in (
        ("width", int, 64, 4096),
        ("height", int, 64, 4096),
        ("num_frames", int, 5, 2000),
        ("fps", int, 1, 60),
        ("seed", int, 0, 2**63 - 1),
        ("steps", int, 1, 200),
        ("guidance", float, 0.0, 50.0),
        ("shift_video", float, 0.0, 100.0),
        ("shift_audio", float, 0.0, 100.0),
        ("upscale_megapixels", float, 0.0, 4.0),
    ):
        value = _number(data, name, cast, low, high)
        params[name] = GENERATE_DEFAULTS[name] if value is None else value

    for name in ("width", "height"):
        if params[name] % 32:
            raise ValueError(f"`{name}` must be a multiple of 32, got {params[name]}")
    if params["fps"] != 24:
        raise ValueError(f"the H3 checkpoint renders 24 fps; got fps={params['fps']}")
    for name in ("shift_video", "shift_audio"):
        if params[name] <= 0.0:
            raise ValueError(f"`{name}` must be greater than 0")

    for name, normalize in (("sampler", normalize_sampler),
                            ("scheduler", normalize_scheduler)):
        value = data.get(name)
        if value is None:
            params[name] = GENERATE_DEFAULTS[name]
            continue
        if not isinstance(value, str):
            raise ValueError(f"`{name}` must be a string")
        try:
            params[name] = normalize(value)
        except ValueError as exc:
            raise ValueError(str(exc)) from None

    legacy_upscale = params.pop("upscale_megapixels")
    # Reject a second pass that would not grow the canvas before spending a
    # whole first-pass render on it (checked inside the normalizer).
    params["upscale"] = _upscale_spec(
        {"upscale": data.get("upscale"), "upscale_megapixels": legacy_upscale},
        params["width"], params["height"])

    params["ref_image_size"] = _ref_image_size(data)
    return params


def _ref_image_size(data: dict[str, Any]) -> str:
    """Reference-image fit: ``match`` / ``max`` — the director's vocabulary.

    Mirrors ``director/plan_types.normalize_ref_image_size``: only ``max``
    survives, everything else becomes ``match``. The old numeric long-edge cap
    (and the director's legacy 1024) is folded to ``match`` because the director
    has no long-edge mode for stills, so keeping it made the same nominal
    setting produce different reference tensors on the two stacks.
    """
    raw = data.get("ref_image_size")
    alias = data.get("ref_max_size")
    if raw is not None and alias is not None:
        raise ValueError("give either `ref_image_size` or `ref_max_size`, not both")
    if alias is not None:
        raw = alias
    if raw is None:
        return GENERATE_DEFAULTS["ref_image_size"]
    text = str(raw).strip().lower()
    if text in ("match", "max"):
        return text
    log.warning("ref_image_size=%r has no director equivalent; using 'match'", raw)
    return "match"


def _upscale_pixels(spec: dict[str, Any], width: int, height: int) -> tuple[int, int, float]:
    return target_final_pixels(
        width // 16, height // 16, spec["mode"],
        scale=spec["scale"], target_w=spec["width"], target_h=spec["height"],
        megapixels=spec["megapixels"], p=spec["p"], align=spec["align"])


def _upscale_spec(data: dict[str, Any], width: int, height: int) -> dict[str, Any] | None:
    """Normalize the second-pass canvas request.

    Accepts the director's ``upscale`` object (``mode`` + its sub-keys + ``align``)
    and the historical scalar ``upscale_megapixels``. The four modes are the
    upscaler node's four: megapixels, p, scale (a.k.a. "scale by multiplier")
    and target dimensions.
    """
    raw = data.get("upscale")
    legacy = data.get("upscale_megapixels")
    legacy_on = legacy is not None and float(legacy) > 0.0
    if raw is not None and legacy_on:
        raise ValueError("give either `upscale` or `upscale_megapixels`, not both")
    if raw is None:
        if not legacy_on:
            return None
        spec = {"mode": MODE_MEGAPIXELS, "megapixels": float(legacy), "p": 720,
                "scale": 2.0, "width": 1280, "height": 720, "align": 16}
    else:
        if not isinstance(raw, dict):
            raise ValueError("`upscale` must be an object")
        extra = sorted(key for key in raw if key not in UPSCALE_FIELDS)
        if extra:
            raise ValueError(f"`upscale` has unsupported field(s): {', '.join(extra)}")
        mode = str(raw.get("mode") or MODE_MEGAPIXELS).strip()
        mode = UPSCALE_MODE_ALIASES.get(mode, mode)
        if mode not in UPSCALE_MODES:
            raise ValueError(
                "`upscale.mode` must be 'megapixels', 'p', 'scale' or 'target dimensions'"
            )
        spec = {
            "mode": mode,
            "megapixels": _number(raw, "megapixels", float, 0.01, 16.0) or 1.0,
            "p": _number(raw, "p", int, 16, 4096) or 720,
            "scale": _number(raw, "scale", float, 1.0, 8.0) or 2.0,
            "width": _number(raw, "width", int, 64, 8192) or 1280,
            "height": _number(raw, "height", int, 64, 8192) or 720,
            "align": _number(raw, "align", int, 1, 128) or 32,
        }
        if mode == MODE_P:
            # the p tiers are defined on the 16-px grid (720 = 45x16)
            spec["align"] = 16
        if mode == MODE_SCALE and spec["scale"] < 1.0:
            raise ValueError("`upscale.scale` must be at least 1.0")

    w_px, h_px, _ = _upscale_pixels(spec, width, height)
    if w_px < width or h_px < height:
        raise ValueError(
            f"`upscale` resolves to {w_px}x{h_px}, smaller than the "
            f"{width}x{height} canvas; drop it (single pass) or pick a larger target"
        )
    return spec


def _check_keyframe_second_pass(params: dict[str, Any],
                                keyframe_lists: list[list[dict[str, Any]]]) -> None:
    """Anchors are encoded on the DiT's 2x2 patch grid, so an odd latent edge cannot pack.

    Only image and clip anchors occupy video rows; audio and text anchors are
    canvas-independent, so they never demand the 32-px final canvas.
    """
    spec = params.get("upscale")
    if spec is None:
        return
    if not any(spec.get("mode", "image") in ("image", "video")
               for specs in keyframe_lists for spec in specs):
        return
    w_px, h_px, _ = _upscale_pixels(spec, params["width"], params["height"])
    if w_px % 32 or h_px % 32:
        raise ValueError(
            f"the second pass resolves to {w_px}x{h_px}, not a multiple of 32; "
            "keyframe anchors need the 2x2 patch grid, so pick an upscale "
            "target that lands on one"
        )


def _sigmas(value: Any, name: str) -> list[float]:
    """A descending sigma schedule, as a list or the director's "0.85, 0.5" text."""
    if isinstance(value, str):
        try:
            values = [float(part) for part in re.split(r"[,\s;]+", value.strip()) if part]
        except ValueError:
            raise ValueError(f"`{name}` text must be comma-separated numbers") from None
        if values and values[-1] != 0.0:
            values.append(0.0)
    elif isinstance(value, list):
        values = []
        for entry in value:
            if isinstance(entry, bool) or not isinstance(entry, (int, float)):
                raise ValueError(f"`{name}` entries must be numbers")
            values.append(float(entry))
    else:
        raise ValueError(f"`{name}` must be a list of numbers or a comma-separated string")
    if len(values) < 2:
        raise ValueError(f"`{name}` must have at least two numbers")
    if any(entry < 0.0 or entry > 1.0 for entry in values):
        raise ValueError(f"`{name}` entries must be within [0, 1]")
    if values[-1] != 0.0:
        raise ValueError(f"`{name}` must end at 0")
    if any(values[i] <= values[i + 1] for i in range(len(values) - 1)):
        raise ValueError(f"`{name}` must be strictly decreasing")
    return values


def _second_params(
    data: dict[str, Any], model: str, config: ServiceConfig
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """Validate the second-pass block: ``pass2`` (legacy), ``second`` and the
    director's flat aliases ``second_seed`` / ``second_sigmas`` /
    ``second_sampler`` / ``second_run_model``.

    Returns the sampling block, the sampler and the pass-2 **model
    configuration** (``model`` / ``loras`` / ``attention_backend``). The
    sampler may be any KSampler name this service implements; the director's
    "跟随一采" follow value is left as ``""`` for the pipeline to resolve.
    ``second.model`` defaults to pass 1's checkpoint; ``second.loras`` /
    ``second.attention_backend`` default to pass 1's set (``None`` / ``""``
    here). A differing checkpoint or LoRA set inside ``pair`` is accepted by
    ``series`` (it runs as two phases, one weight set at a time) and refused by
    a single ``generate`` call (see :func:`_pair_weights_differ`). An
    attention-kernel swap is always a single render.
    """
    merged: dict[str, Any] = {}
    legacy = data.get("pass2")
    if legacy is not None:
        if not isinstance(legacy, dict):
            raise ValueError("`pass2` must be an object")
        extra = sorted(key for key in legacy
                       if key not in {"steps", "seed", "shift_video", "shift_audio", "sigmas"})
        if extra:
            raise ValueError(f"`pass2` has unsupported field(s): {', '.join(extra)}")
        merged.update(legacy)
    raw = data.get("second")
    explicit: set[str] = set()
    if raw is not None:
        if not isinstance(raw, dict):
            raise ValueError("`second` must be an object")
        extra = sorted(key for key in raw if key not in SECOND_FIELDS)
        if extra:
            raise ValueError(f"`second` has unsupported field(s): {', '.join(extra)}")
        merged.update(raw)
        explicit = set(raw)
    # flat director aliases fill only what the `second` object did not spell out
    for key, name in (("seed", "second_seed"), ("sigmas", "second_sigmas"),
                      ("sampler", "second_sampler"), ("model", "second_run_model")):
        if data.get(name) is not None and key not in explicit:
            merged[key] = data[name]

    block: dict[str, Any] = {}
    for key, cast, low, high in (
        ("steps", int, 1, 200),
        ("seed", int, 0, 2**63 - 1),
        ("shift_video", float, 0.0, 100.0),
        ("shift_audio", float, 0.0, 100.0),
    ):
        if merged.get(key) is not None:
            block[key] = _number(merged, key, cast, low, high)
    for key in ("shift_video", "shift_audio"):
        if key in block and block[key] <= 0.0:
            raise ValueError(f"`second.{key}` must be greater than 0")
    if merged.get("sigmas") is not None:
        block["sigmas"] = _sigmas(merged["sigmas"], "second.sigmas")

    sampler = merged.get("sampler")
    if sampler is None:
        sampler = ""
    if not isinstance(sampler, str):
        raise ValueError("`second.sampler` must be a string")
    sampler = sampler.strip()
    if sampler == "res_multistep (eta=0)":
        sampler = "res_multistep"
    if sampler not in SECOND_SAMPLER_FOLLOW:
        try:
            sampler = normalize_sampler(sampler)
        except ValueError as exc:
            raise ValueError(
                f"`second.sampler`={sampler!r} is not available; {exc}") from None
    else:
        sampler = ""

    second_model = merged.get("model")
    if second_model is None:
        second_model = "same"
    if not isinstance(second_model, str):
        raise ValueError("`second.model` must be a string")
    second_model = second_model.strip()
    if second_model in SECOND_MODEL_SAME:
        second_model = model
    else:
        kind = _model_kind(second_model, config)
        if kind is None:
            raise ValueError(
                f"`second.model`={second_model!r} is not available; use 'same' "
                "(pass 1's checkpoint), 'ref2va' / 'fl2va' / 'hybrid' or a unet "
                "file name from `/v1/models` capabilities.model_files"
            )
        second_model = kind

    second: dict[str, Any] = {"sampler": sampler, "model": second_model}
    if "loras" in merged:
        # explicit [] = no LoRA on pass 2, absent = follow pass 1
        second["loras"] = _loras_param({"loras": merged["loras"]}, config)
    if merged.get("attention_backend") is not None:
        second["attention_backend"] = _attention_backend(merged)
    return block, sampler, second


def _pair_weights_differ(params: dict[str, Any], second: dict[str, Any]) -> bool:
    """Whether pass 2 names a different weight set than pass 1.

    ``second.loras`` absent = follow pass 1; an explicit list (including
    ``[]``) is a set of its own. Attention-backend swaps are kernel-only and
    do not count.
    """
    if second["model"] != params["model"]:
        return True
    if "loras" in second:
        return second["loras"] != params["loras"]
    return False


_PAIR_WEIGHTS_ONE_SET = (
    "pass 1 and pass 2 use different weights (checkpoint / LoRA); one generate "
    "call holds one weight set at a time. Send this as a `series` request -- a "
    "`pair` series with a different pass-2 set runs as two phases in one "
    "submission (pass 1 for the whole film, release its weights, then pass 2 "
    "from the pass-1 slots)."
)


def _second_stage(data: dict[str, Any], upscale: dict[str, Any] | None) -> str:
    raw = data.get("second_stage")
    only = data.get("second_only")
    if raw is not None:
        raw = str(raw).strip()
        if raw not in SECOND_STAGES and raw not in SECOND_STAGE_ALIASES:
            raise ValueError(
                "`second_stage` must be 'off', 'pair', 'direct' "
                "(aliases: only_first, first_and_second, only_second)"
            )
        stage = SECOND_STAGE_ALIASES.get(raw, raw)
    elif only is not None:
        if not isinstance(only, bool):
            raise ValueError("`second_only` must be a boolean")
        stage = "pair" if only else "off"
    else:
        stage = "pair" if upscale is not None else "off"
    if stage != "off" and upscale is None:
        raise ValueError(
            f"`second_stage`={stage!r} needs an `upscale` target "
            "(the second pass is upscale + resample)"
        )
    if stage == "off" and upscale is not None:
        raise ValueError(
            "`second_stage`='off' contradicts `upscale`; "
            "use 'pair' (one render) or 'direct' (reuse the cached pass-1 latent)"
        )
    return stage


def _pass1_params(data: dict[str, Any]) -> dict[str, Any]:
    """Validate the ``pass1`` override object (first-pass sampling)."""
    raw = data.get("pass1")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("`pass1` must be an object")
    extra = sorted(key for key in raw if key not in PASS1_FIELDS)
    if extra:
        raise ValueError(f"`pass1` has unsupported field(s): {', '.join(extra)}")
    block: dict[str, Any] = {}
    for key, cast, low, high in (
        ("steps", int, 1, 200),
        ("seed", int, 0, 2**63 - 1),
        ("shift_video", float, 0.0, 100.0),
        ("shift_audio", float, 0.0, 100.0),
    ):
        value = _number(raw, key, cast, low, high)
        if value is not None:
            block[key] = value
    for key in ("shift_video", "shift_audio"):
        if key in block and block[key] <= 0.0:
            raise ValueError(f"`pass1.{key}` must be greater than 0")
    if raw.get("sigmas") is not None:
        block["sigmas"] = _sigmas(raw["sigmas"], "pass1.sigmas")
    for name, normalize in (("sampler", normalize_sampler),
                            ("scheduler", normalize_scheduler)):
        value = raw.get(name)
        if value is not None:
            if not isinstance(value, str):
                raise ValueError(f"`pass1.{name}` must be a string")
            try:
                block[name] = normalize(value)
            except ValueError as exc:
                raise ValueError(str(exc)) from None
    return block


#: H3-Tiny few-step students: the HF card's default is six evaluations
#: ("4 or more work").
FEWSTEP_DEFAULT_STEPS = 6


def _apply_fewstep_schedule(data: dict[str, Any], params: dict[str, Any],
                            config: ServiceConfig) -> None:
    """Put a few-step student on its distilled sigma grid when none was given.

    An explicit ``pass1.sigmas`` always wins. Otherwise the grid is
    ``shift_video(linspace(1, 0, steps + 1))`` -- the interval the student was
    trained on -- at the request's step count (six when the request named
    none). KSampler's ``simple`` table samples the 1000-point schedule instead
    and lands a ulp off every step's endpoint ``r``.
    """
    derived = dit_derived(config, params["model"])
    if not derived or not derived.get("interval_time_embedding"):
        return
    override = dict(params.get("pass1") or {})
    if override.get("sigmas") is not None:
        return
    if override.get("steps") is not None:
        steps = override["steps"]
    elif data.get("steps") is not None:
        steps = params["steps"]
    else:
        steps = FEWSTEP_DEFAULT_STEPS
    shift = override.get("shift_video") or params.get("shift_video") or GENERATE_DEFAULTS["shift_video"]
    params["steps"] = int(steps)
    override["sigmas"] = list(fewstep_sigmas(int(steps), float(shift)))
    params["pass1"] = override


def _lora_file(folder: Path, name: str, index: int) -> str:
    """Resolve one LoRA name under ``<models>/loras``; return the full path."""
    raw = Path(name)
    if raw.is_absolute() or ".." in raw.parts:
        raise ValueError(f"`loras[{index}]` must be a file name inside {folder}")
    # a bare name may omit ".safetensors"; Path.suffix would misread the dot in
    # a version tag like "x_v0.1_bf16" as an extension, so always try both
    candidates = [raw, Path(str(raw) + ".safetensors")]
    for candidate in candidates:
        path = folder / candidate
        if path.is_file():
            return str(path)
    raise ValueError(f"`loras[{index}]`={name!r} not found under {folder}")


def _lora_dit_depth(path: Path, cache_dir: Path | None) -> int | None:
    """Highest DiT block index a LoRA file names, from its header only."""
    from .models.tensor_index import read_index

    try:
        index = read_index(path, cache_dir)
    except Exception:  # noqa: BLE001 - an unreadable LoRA fails at merge time
        return None
    best = None
    for key in index.tensors:
        name = key[len("diffusion_model."):] if key.startswith("diffusion_model.") else key
        if not name.startswith("blocks."):
            continue
        part = name.split(".")[1]
        if part.isdigit():
            number = int(part)
            best = number if best is None else max(best, number)
    return best


def _check_lora_fits(model: str, loras: list[tuple[str, float]] | None,
                     config: ServiceConfig, where: str) -> None:
    """Refuse, before any weight is loaded, a LoRA deeper than the checkpoint.

    The pruned 42-block students and the 50-block exports share module names,
    so a 50-block LoRA would look valid and then silently apply nothing to the
    missing blocks -- or burn a full load/merge before the runtime refuses it.
    """
    if not loras:
        return
    layers = int((dit_derived(config, model) or {}).get("layers") or 0)
    if not layers:
        return
    for path, _ in loras:
        depth = _lora_dit_depth(Path(path), config.cache_dir)
        if depth is not None and depth >= layers:
            raise ValueError(
                f"`{where}` LoRA {Path(path).name!r} targets DiT block {depth}, but "
                f"{Path(model).name} has {layers} blocks (0..{layers - 1}); it was "
                "trained on a deeper checkpoint and cannot be applied")


def _loras_param(data: dict[str, Any], config: ServiceConfig) -> list[tuple[str, float]] | None:
    """Per-request LoRA set.

    ``None`` (the field absent) keeps the service default (``--lora`` or the
    production set); ``[]`` explicitly runs without one. Entries are file names
    under ``<models>/loras`` (a bare name may omit ``.safetensors``) or
    ``{name|path, strength}`` objects. The list order is the merge order.
    """
    value = data.get("loras")
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError(
            "`loras` must be a list of file names or {name, strength} objects")
    folder = config.models_dir / "loras"
    out: list[tuple[str, float]] = []
    for index, entry in enumerate(value):
        if isinstance(entry, str):
            name, strength = entry, 1.0
        elif isinstance(entry, dict):
            extra = sorted(key for key in entry if key not in ("name", "path", "strength"))
            if extra:
                raise ValueError(
                    f"`loras[{index}]` has unsupported field(s): {', '.join(extra)}")
            name = entry.get("name") or entry.get("path")
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"`loras[{index}]` needs a `name` (or `path`)")
            strength = entry.get("strength", 1.0)
            if isinstance(strength, bool) or not isinstance(strength, (int, float)):
                raise ValueError(f"`loras[{index}].strength` must be a number")
            strength = float(strength)
        else:
            raise ValueError(f"`loras[{index}]` must be a file name or an object")
        if not -10.0 <= float(strength) <= 10.0:
            raise ValueError(f"`loras[{index}].strength` must be within [-10, 10]")
        out.append((_lora_file(folder, name.strip(), index), float(strength)))
    return out


def _run_model(data: dict[str, Any]) -> str:
    """The director's model-branch widget; only the main branch can run here."""
    value = data.get("run_model")
    if value is None:
        return "model"
    if not isinstance(value, str):
        raise ValueError("`run_model` must be a string")
    text = value.strip()
    if text in RUN_MODEL_MAIN:
        return "model"
    if text in RUN_MODEL_BACKUP:
        raise ValueError(
            f"`run_model`={text!r} is not available: this build loads one DiT per "
            "request (`model`: 'ref2va' or 'fl2va'); the director's backup model "
            "branches would need a second checkpoint slot")
    raise ValueError("`run_model` must be '主模型 (model)'")


def _video_decoder(data: dict[str, Any]) -> str:
    """``vae``: which pixel decoder renders the latents (``video`` | ``sol``)."""
    value = data.get("vae")
    if value is None:
        # the 24-block Sol decoder is the house default: same latent space and
        # ~4x faster than the stock 36-block causal decoder (3.42 s vs 13.97 s
        # on a 90-frame 480x864 segment, 2026-11-24). It is a *different*
        # network, so its pixels are NOT bit-identical to stock — measured
        # 2026-11-30 on real pass-1 latents: ndiff 109.7M/112.0M, max|d|=0.687.
        # Ask for ``vae="video"`` when pixel parity with a stock-decoder run
        # is required; otherwise the parity target is comfy's own sol decode.
        return "sol"
    if not isinstance(value, str):
        raise ValueError("`vae` must be a string")
    text = value.strip().lower()
    if text not in VAE_CHOICES:
        raise ValueError(
            f"`vae`={value!r} is not available in this build; implemented: "
            + ", ".join(sorted(set(VAE_CHOICES.values()))))
    return VAE_CHOICES[text]


def _pk_available(config: ServiceConfig) -> bool:
    """Whether this service can serve a ``pk`` text-encoder request."""
    paths = (getattr(config, "pk_donor", None), getattr(config, "pk_key", None),
             getattr(config, "pk_donor_tokenizer", None))
    return all(p is not None and Path(p).exists() for p in paths)


def _te_backend(data: dict[str, Any], config: ServiceConfig) -> str:
    """``te_backend``: which text encoder this request encodes with.

    Job-level (both passes share one encoded context). ``native`` is the shipped
    Qwen3-VL tower, ``pk`` the optional Qwen3.5 donor + Plato's Key. ``None``
    (or ``""``) follows the service default (``--te-backend``). Either choice is
    allowed regardless of how the service was launched, but ``pk`` is refused
    when the donor / key files are not on this service's disk.
    """
    default = (getattr(config, "te_backend", "native") or "native").lower()
    value = data.get("te_backend")
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    if not isinstance(value, str):
        raise ValueError("`te_backend` must be a string")
    text = value.strip().lower()
    if text not in TE_BACKENDS:
        raise ValueError(
            f"`te_backend`={value!r} is not available; implemented: native, pk")
    backend = TE_BACKENDS[text]
    if backend == "pk" and not _pk_available(config):
        raise ValueError(
            "`te_backend`='pk' needs the Qwen3.5 donor / Plato's Key files on "
            "this service; they are missing (launch it with --te-backend pk or "
            "point --pk-donor / --pk-key / --pk-donor-tokenizer at them)")
    return backend


def _attention_backend(data: dict[str, Any]) -> str:
    """The Star7 加速类型 widget, restricted to the kernels actually shipped."""
    value = data.get("attention_backend")
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("`attention_backend` must be a string")
    text = value.strip()
    if text in ATTENTION_BACKENDS:
        return ATTENTION_BACKENDS[text]
    raise ValueError(
        f"`attention_backend`={text!r} is not available in this build; implemented: "
        "'existing' (plain SDPA), 'comfy_kitchen_int8', 'sol_sm75_all_int8' (the "
        "vendored Star7 SM75 Sol all-int8 kernel). Not implemented: SLA / VSA / "
        "hybrid backends, every sm80+ variant, and the pack's "
        "sol_sm75_all_int8_local binary")


def _material_params(
    raw_keyframes: Any,
    raw_references: Any,
    raw_videos: Any,
    raw_audios: Any,
    *,
    config: ServiceConfig,
    prompt: str,
) -> tuple[str, dict[str, Any], int]:
    """Resolve every reference material and rewrite the prompt's ``<Picture N>`` tags.

    Returns ``(prompt, materials, dropped)`` where ``materials`` holds the parsed
    ``keyframes`` / ``references`` / ``videos`` / ``audios``. Images the prompt
    does not name as ``<Picture N>`` are dropped (director contract) and the
    survivors renumbered gap-free; videos and audios are never filtered.
    """
    references = materials.parse_specs(raw_references, config.upload_dir, kind="reference")
    keyframes = materials.parse_specs(raw_keyframes, config.upload_dir, kind="keyframe")
    videos = materials.parse_specs(raw_videos, config.upload_dir, kind="reference_video")
    audios = materials.parse_specs(raw_audios, config.upload_dir, kind="reference_audio")
    dropped = 0
    for label, rows, limit in (
        ("references", references, MAX_REFERENCE_IMAGES),
        ("videos", videos, MAX_REFERENCE_VIDEOS),
        ("audios", audios, MAX_REFERENCE_AUDIOS),
    ):
        if len(rows) > limit:
            raise ValueError(f"`{label}` is limited to {limit} entries, got {len(rows)}")
    if references:
        prompt, references, dropped = materials.filter_and_renumber(prompt, references)
    return prompt, {"keyframes": keyframes, "references": references,
                    "videos": videos, "audios": audios}, dropped


def _validate_generate(data: dict[str, Any], config: ServiceConfig) -> dict[str, Any]:
    """Validate one text/image-to-video-audio request and resolve its defaults.

    The pipeline stores exactly what it will render, so a job record never needs
    the defaults applied a second time.
    """
    prompt = data.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("`prompt` must be a non-empty string")
    if len(prompt) > 20000:
        raise ValueError("`prompt` exceeds 20000 characters")

    unknown = sorted(key for key in data if key not in GENERATE_FIELDS)
    if unknown:
        raise ValueError(
            f"unsupported field(s) for text-to-video: {', '.join(unknown)}; "
            "keyframe image/video/audio/text anchors, reference images/videos/audio,"
            " per-pass parameters (`pass1` / `pass2`) and LoRAs are the accepted extras"
        )

    params = {"prompt": prompt, **_render_params(data, config)}
    params["loras"] = _loras_param(data, config)
    _check_lora_fits(params["model"], params["loras"], config, "loras")
    params["run_model"] = _run_model(data)
    params["attention_backend"] = _attention_backend(data)
    params["vae"] = _video_decoder(data)
    params["te_backend"] = _te_backend(data, config)
    params["pass1"] = _pass1_params(data)
    _apply_fewstep_schedule(data, params, config)
    pass2, _sampler, second = _second_params(data, params["model"], config)
    params["pass2"] = pass2
    params["second_stage"] = _second_stage(data, params["upscale"])
    if params["second_stage"] == "pair" and _pair_weights_differ(params, second):
        raise ValueError(_PAIR_WEIGHTS_ONE_SET)
    params["second"] = second
    _check_lora_fits(second["model"], second.get("loras"), config, "second.loras")

    prompt, resolved, dropped = _material_params(
        data.get("keyframes"), data.get("references"),
        data.get("videos"), data.get("audios"),
        config=config, prompt=prompt,
    )
    params["prompt"] = prompt
    params.update(resolved)
    params["reference_drops"] = dropped
    _check_keyframe_second_pass(params, [params["keyframes"]])
    return params


def _selection_param(data: dict[str, Any], count: int) -> list[int] | None:
    """「选择运行」: 0-based segment indices, or ``None`` for the whole timeline.

    Mirrors the director's ``parse_run_selection``: a disabled switch, an empty
    check list and "everything checked" all mean run all; out-of-range entries
    are dropped (a stale picker after segments were split/merged), and a
    selection that survives with nothing is an error rather than a silent
    no-op run.
    """
    raw = data.get("indices")
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (list, tuple)):
        raise ValueError("`indices` must be a list of 0-based segment indices")
    keep: set[int] = set()
    for entry in raw:
        if isinstance(entry, bool) or not isinstance(entry, int):
            raise ValueError("`indices` must contain integers only")
        if 0 <= entry < count:
            keep.add(entry)
    if not keep:
        raise ValueError(
            "「选择运行」 selected nothing: `indices` has no entry inside "
            f"0..{count - 1}")
    if len(keep) >= count:
        return None
    return sorted(keep)


#: the director's combo value for "no multi-GPU pipeline": one card runs all
PIPELINE_CARDS_OFF = {"关闭", "off", "none", "single"}


def _pipeline_cards_param(data: dict[str, Any], config: ServiceConfig) -> list[int] | None:
    """``pipeline_cards``: restrict the scheduler to a subset of replicas.

    The director's selector names visible GPUs (``关闭`` / ``0`` / ``1`` /
    ``0,1``); here an entry is a **replica index**, the order ``/health``
    reports in ``devices``.  ``None`` = every replica (the service default),
    ``[]`` = the director's ``关闭`` (one card, the job's own), a non-empty
    list = exactly those replicas.

    Unlike a bad `indices` entry, an out-of-range card is an error: the
    director also refuses cards the machine does not have instead of quietly
    falling back to one card (that usually means ``--device`` was not widened).
    """
    raw = data.get("pipeline_cards")
    if raw is None:
        return None
    replicas = len(config.replica_devices)
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        if text.lower() in PIPELINE_CARDS_OFF:
            return []
        parts = [part for part in text.replace(",", " ").split() if part]
        try:
            cards: list[Any] = [int(part) for part in parts]
        except ValueError:
            raise ValueError(
                "`pipeline_cards` must be '关闭' or replica indices like '0,1'"
            ) from None
    elif isinstance(raw, (list, tuple)):
        cards = list(raw)
    else:
        raise ValueError("`pipeline_cards` must be '关闭' or a list of replica indices")
    keep: set[int] = set()
    for entry in cards:
        if isinstance(entry, bool) or not isinstance(entry, int):
            raise ValueError("`pipeline_cards` must contain integers only")
        if not 0 <= entry < replicas:
            raise ValueError(
                f"`pipeline_cards` names replica {entry}, but this service exposes "
                f"{replicas} replica(s) (indices 0..{replicas - 1}, "
                f"devices {list(config.replica_devices)})")
        keep.add(entry)
    if not cards:
        return []
    if len(keep) >= replicas:
        return None
    return sorted(keep)


def _pipeline_split_param(data: dict[str, Any]) -> str:
    """``pipeline_split``: accepted as ``auto`` only, and that is the whole truth.

    The director's split-type engine cuts a model across cards (``"24,26"``
    blocks per card).  h3svc has no such engine: every replica holds a full
    copy and parallelism is data-parallel.  Silently ignoring a block list
    would make a caller believe a 22 GB model was split when it was replicated.
    """
    raw = data.get("pipeline_split")
    if raw is None:
        return "auto"
    if isinstance(raw, str) and raw.strip().lower() in ("", "auto"):
        return "auto"
    raise ValueError(
        "`pipeline_split` only accepts 'auto' on this service: replicas each hold "
        f"a full model (data parallel), there is no block-split engine to honour "
        f"a per-card block list like {raw!r}"
    )


def _validate_series(data: dict[str, Any], config: ServiceConfig) -> dict[str, Any]:
    """Validate a multi-segment request; geometry follows the director's budget."""
    unknown = sorted(key for key in data if key not in SERIES_FIELDS)
    if unknown:
        raise ValueError(f"unsupported field(s) for series: {', '.join(unknown)}")

    segments = data.get("segments")
    if not isinstance(segments, list) or not segments:
        raise ValueError("`segments` must be a non-empty list of {prompt, keyframes?, references?} objects")

    params = _render_params(data, config)
    params["loras"] = _loras_param(data, config)
    _check_lora_fits(params["model"], params["loras"], config, "loras")
    params["run_model"] = _run_model(data)
    params["attention_backend"] = _attention_backend(data)
    params["vae"] = _video_decoder(data)
    params["te_backend"] = _te_backend(data, config)
    params["pass1"] = _pass1_params(data)
    _apply_fewstep_schedule(data, params, config)
    pass2, _sampler, second = _second_params(data, params["model"], config)
    params["pass2"] = pass2
    params["second_stage"] = _second_stage(data, params["upscale"])
    if params["second_stage"] == "direct" and config.cache_max_bytes <= 0:
        # 仅二采 reads each segment's pass-1 latent from disk instead of sampling
        # it; without the cache there is nothing to start from
        raise ValueError(
            "`second_stage`='direct' (仅二采) reads the pass-1 latents from the "
            "on-disk segment cache; this service runs with caching disabled"
        )
    if (params["second_stage"] == "pair" and _pair_weights_differ(params, second)
            and config.cache_max_bytes <= 0):
        # a differing pass-2 weight set makes the pair run two phases: the
        # pass-1 latents are staged in the on-disk slot cache for phase 2
        raise ValueError(
            "`second_stage`='pair' with a different pass-2 checkpoint / LoRA "
            "runs as two phases (pass 1, then pass 2 from the pass-1 slots in "
            "the on-disk cache); this service runs with caching disabled"
        )
    params["second"] = second
    _check_lora_fits(second["model"], second.get("loras"), config, "second.loras")

    # reference materials are usually shared by the whole series; a segment may
    # override them with its own set
    shared_refs = data.get("references")
    shared_videos = data.get("videos")
    shared_audios = data.get("audios")
    clean: list[dict[str, Any]] = []
    for index, row in enumerate(segments):
        if not isinstance(row, dict):
            raise ValueError(f"`segments[{index}]` must be an object")
        extra = sorted(key for key in row if key not in SEGMENT_FIELDS)
        if extra:
            raise ValueError(f"`segments[{index}]` has unsupported field(s): {', '.join(extra)}")
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"`segments[{index}].prompt` must be a non-empty string")
        if len(prompt) > 20000:
            raise ValueError(f"`segments[{index}].prompt` exceeds 20000 characters")
        seed = row.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)
                                 or not 0 <= seed <= 2**63 - 1):
            raise ValueError(f"`segments[{index}].seed` must be an integer in [0, 2**63-1]")
        num_frames = row.get("num_frames")
        if num_frames is not None and (isinstance(num_frames, bool)
                                       or not isinstance(num_frames, int)
                                       or not 5 <= num_frames <= 2000):
            raise ValueError(f"`segments[{index}].num_frames` must be an integer in [5, 2000]")
        seg_continuity = row.get("continuity")
        if seg_continuity is not None and not isinstance(seg_continuity, bool):
            raise ValueError(f"`segments[{index}].continuity` must be a boolean")
        seg_refs = row.get("references") if row.get("references") is not None else shared_refs
        seg_videos = row.get("videos") if row.get("videos") is not None else shared_videos
        seg_audios = row.get("audios") if row.get("audios") is not None else shared_audios
        prompt, resolved, dropped = _material_params(
            row.get("keyframes"), seg_refs, seg_videos, seg_audios,
            config=config, prompt=prompt,
        )
        clean.append({"prompt": prompt, "seed": seed,
                      "num_frames": num_frames, "continuity": seg_continuity,
                      **resolved, "reference_drops": dropped})

    params["segments"] = clean
    params["indices"] = _selection_param(data, len(clean))
    params["pipeline_cards"] = _pipeline_cards_param(data, config)
    params["pipeline_split"] = _pipeline_split_param(data)
    if params["indices"] is not None and config.cache_max_bytes <= 0:
        # an unchecked segment is filled from disk; without a cache the
        # timeline position could only be reconstructed by re-rendering it
        raise ValueError(
            "`indices` (「选择运行」) needs the on-disk segment cache; this "
            "service runs with caching disabled"
        )
    scope = data.get("scope")
    if scope is not None:
        # episode/project id for the positional pass-1 slots; optional, and the
        # structural digest stands in when the caller does not send one
        if not isinstance(scope, str) or not scope.strip() or len(scope) > 200:
            raise ValueError("`scope` must be a non-empty string (max 200 chars)")
        params["scope"] = scope.strip()
    _check_keyframe_second_pass(params, [row["keyframes"] for row in clean])
    raw = data.get("continuity")
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("`continuity` must be an object")
    extra = sorted(key for key in raw if key not in CONTINUITY_FIELDS)
    if extra:
        raise ValueError(f"unsupported `continuity` field(s): {', '.join(extra)}")

    continuity: dict[str, Any] = {
        "enabled": True,
        "mode": "guide",
        "context_frames": DEFAULT_CONTEXT_FRAMES,
        "seam_min": 0.10,
        "write_head": True,
        "audio_context_frames": 24,
        "x0_lag": DEFAULT_X0_LAG,
    }
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("`continuity.enabled` must be a boolean")
    continuity["enabled"] = enabled

    if "mode" in raw:
        value = raw["mode"]
        if not isinstance(value, str):
            raise ValueError(
                "`continuity.mode` must be 'guide' (尾帧引导) or 'continue' (引导+重绘)")
        continuity["mode"] = resolve_continuity_mode(value)

    if "context_frames" in raw:
        value = raw["context_frames"]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("`continuity.context_frames` must be a number")
        snapped = snap_context_frames(value)
        if snapped < 22:
            raise ValueError(
                "`continuity.context_frames` must be at least 22 (one whole latent cycle)"
            )
        continuity["context_frames"] = snapped

    if "seam_min" in raw:
        seam = _number(raw, "seam_min", float, 0.0, 0.95)
        continuity["seam_min"] = 0.10 if seam is None else seam

    if "write_head" in raw:
        write_head = raw["write_head"]
        if not isinstance(write_head, bool):
            raise ValueError("`continuity.write_head` must be a boolean")
        continuity["write_head"] = write_head

    if "audio_context_frames" in raw:
        frames = raw["audio_context_frames"]
        if isinstance(frames, bool) or not isinstance(frames, int) or not 5 <= frames <= 200:
            raise ValueError("`continuity.audio_context_frames` must be an integer in [5, 200]")
        continuity["audio_context_frames"] = frames

    if "x0_lag" in raw:
        lag = raw["x0_lag"]
        # director ``x0_lag()``: ``成品|final|-1`` waits for the upstream's
        # finished x0 (serial, bitwise single-card); 0 is rejected to 1 because
        # the downstream would start with no upstream x0 at all.
        if isinstance(lag, bool) or not isinstance(lag, (int, str)):
            raise ValueError(
                "`continuity.x0_lag` must be an integer or one of "
                "auto|final|full|step|done|成品|-1")
        resolved = normalize_x0_lag(lag)
        if resolved != X0_LAG_FINAL and not 1 <= resolved <= 32:
            raise ValueError(
                "`continuity.x0_lag` must be 1..32 or one of "
                "auto|final|full|step|done|成品|-1")
        continuity["x0_lag"] = resolved

    params["continuity"] = continuity

    if continuity["enabled"] and len(clean) > 1:
        geo = segment_geometry(params["num_frames"], continuity["context_frames"])
        # a pinned segment must still contribute at least two latent cycles of
        # new content beyond the window it re-draws, or the export is all seam
        if geo["export_frames"] < 34:
            raise ValueError(
                f"`num_frames`={params['num_frames']} exports only {geo['export_frames']} "
                f"frames beyond the {continuity['context_frames']}-frame continuity window; "
                "ask for at least 34 exported frames (e.g. num_frames=39)"
            )
    return params


async def create_generation(request: web.Request) -> web.Response:
    try:
        data = await request.json()
    except json.JSONDecodeError:
        return _error("request body must be valid JSON")
    if not isinstance(data, dict):
        return _error("request body must be a JSON object")

    kind = data.get("kind") or "generate"
    if not isinstance(kind, str):
        return _error("`kind` must be a string")
    if kind not in PIPELINES:
        return _error(
            f"pipeline '{kind}' is not available in this build",
            status=501,
            available=sorted(PIPELINES),
            stage="service skeleton; diffusion pipeline not wired yet",
        )

    try:
        if kind == "generate":
            params = _validate_generate(data, _config(request))
        elif kind == "series":
            params = _validate_series(data, _config(request))
        else:
            params = data.get("params") if isinstance(data.get("params"), dict) else {}
    except ValueError as exc:
        return _error(str(exc))

    job = _manager(request).submit(kind, params)
    return _json({"ok": True, "job": _public_job(request.app, job)}, status=202)


async def create_probe(request: web.Request) -> web.Response:
    if "probe" not in PIPELINES:
        return _error("probe pipeline is not available", status=501)
    job = _manager(request).submit("probe", {})
    return _json({"ok": True, "job": _public_job(request.app, job)}, status=202)


async def list_generations(request: web.Request) -> web.Response:
    try:
        limit = int(request.query.get("limit", "50"))
    except ValueError:
        return _error("`limit` must be an integer")
    status = request.query.get("status")
    jobs = _store(request).list(status=status, limit=max(1, min(limit, 500)))
    return _json({"ok": True, "jobs": [_public_job(request.app, job) for job in jobs]})


async def get_generation(request: web.Request) -> web.Response:
    job_id = request.match_info["job_id"]
    job = _store(request).get(job_id) if valid_job_id(job_id) else None
    if job is None:
        return _error("job not found", status=404)
    return _json({"ok": True, "job": _public_job(request.app, job)})


async def cancel_generation(request: web.Request) -> web.Response:
    job_id = request.match_info["job_id"]
    if not valid_job_id(job_id):
        return _error("job not found", status=404)
    job = _manager(request).cancel(job_id)
    if job is None:
        return _error("job not found", status=404)
    return _json({"ok": True, "job": _public_job(request.app, job)})


async def generation_events(request: web.Request) -> web.StreamResponse:
    job_id = request.match_info["job_id"]
    if not valid_job_id(job_id) or _store(request).get(job_id) is None:
        return _error("job not found", status=404)

    raw_since = request.query.get("from") or request.headers.get("Last-Event-ID") or "0"
    try:
        since = max(0, int(raw_since))
    except ValueError:
        since = 0

    response = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
    await response.prepare(request)
    store = _store(request)
    bus = _bus(request)
    last = since
    last_beat = monotonic()
    try:
        while True:
            for event in bus.read_since(job_id, last):
                last = int(event.get("seq", last))
                chunk = (
                    f"id: {last}\n"
                    f"event: {event.get('type', 'message')}\n"
                    f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                )
                await response.write(chunk.encode("utf-8"))
            job = store.get(job_id)
            if job is None:
                break
            terminal = job.get("status") in TERMINAL
            if terminal and bus.last_seq(job_id) <= last:
                break
            await asyncio.sleep(0.25)
            if monotonic() - last_beat > 15:
                await response.write(b": ping\n\n")
                last_beat = monotonic()
    except (ConnectionResetError, asyncio.CancelledError):
        pass
    except Exception:
        log.exception("SSE stream for %s failed", job_id)
    return response


async def _serve_path(request: web.Request, path: Path, content_type: str | None = None) -> web.StreamResponse:
    """分段读的实现在 :mod:`h3svc.transfer`；这里只保留调用点。"""
    return await transfer.serve_path(request, path, content_type)


async def generation_file(request: web.Request) -> web.StreamResponse:
    job_id = request.match_info["job_id"]
    name = request.match_info["name"]
    if not valid_job_id(job_id):
        return _error("job not found", status=404)
    job_dir = _config(request).output_dir / job_id
    candidate = job_dir / name
    if Path(name).is_absolute() or ".." in Path(name).parts or not within(job_dir, candidate):
        return _error("invalid file name", status=400)
    return await _serve_path(request, candidate)


def _export_queries(request: web.Request, body: dict[str, Any]) -> tuple[Any, Any]:
    """``(indices, source)`` from the JSON body, falling back to the query."""
    indices = body.get("indices")
    if indices is None and request.query.get("indices"):
        indices = [part for part in re.split(r"[,\s]+", request.query["indices"]) if part]
    source = body.get("source") or request.query.get("source")
    return indices, source


async def _optional_body(request: web.Request) -> dict[str, Any] | web.Response:
    if not request.can_read_body:
        return {}
    try:
        payload = await request.json()
    except json.JSONDecodeError:
        return _error("request body must be valid JSON")
    if not isinstance(payload, dict):
        return _error("request body must be a JSON object")
    return payload


def _finished_job(request: web.Request) -> dict[str, Any] | None:
    job_id = request.match_info["job_id"]
    if not valid_job_id(job_id):
        return None
    return _store(request).get(job_id)


async def generation_export_status(request: web.Request) -> web.Response:
    job = _finished_job(request)
    if job is None:
        return _error("job not found", status=404)
    body = await _optional_body(request)
    if isinstance(body, web.Response):
        return body
    indices, source = _export_queries(request, body)
    loop = asyncio.get_running_loop()
    try:
        data = await loop.run_in_executor(None, functools.partial(
            export_mod.export_status, _config(request), job,
            source=source, only=indices))
    except ValueError as exc:
        return _error(str(exc))
    return _json({"ok": True, **data})


async def generation_second_sample_status(request: web.Request) -> web.Response:
    job = _finished_job(request)
    if job is None:
        return _error("job not found", status=404)
    body = await _optional_body(request)
    if isinstance(body, web.Response):
        return body
    indices, _source = _export_queries(request, body)
    loop = asyncio.get_running_loop()
    try:
        data = await loop.run_in_executor(None, functools.partial(
            export_mod.second_sample_status, _config(request), job, only=indices))
    except ValueError as exc:
        return _error(str(exc))
    return _json({"ok": True, **data})


async def generation_export(request: web.Request) -> web.Response:
    job = _finished_job(request)
    if job is None:
        return _error("job not found", status=404)
    body = await _optional_body(request)
    if isinstance(body, web.Response):
        return body
    indices, source = _export_queries(request, body)
    mode = body.get("mode") or request.query.get("mode") or "piecewise"
    loop = asyncio.get_running_loop()
    try:
        data = await loop.run_in_executor(None, functools.partial(
            export_mod.run_export, _config(request), job,
            indices=indices, mode=mode, source=source))
    except ValueError as exc:
        return _error(str(exc))
    job_id = job["id"]
    for entry in data.get("files") or []:
        entry["url"] = (
            f"/v1/generations/{job_id}/exports/{quote(str(entry['name']))}")
    return _json({"ok": True, **data})


async def generation_export_file(request: web.Request) -> web.StreamResponse:
    job_id = request.match_info["job_id"]
    name = request.match_info["name"]
    if not valid_job_id(job_id):
        return _error("job not found", status=404)
    root = _config(request).output_dir / job_id / export_mod.EXPORT_SUBDIR
    candidate = root / name
    if Path(name).is_absolute() or ".." in Path(name).parts or not within(root, candidate):
        return _error("invalid file name", status=400)
    return await _serve_path(request, candidate)


async def view(request: web.Request) -> web.StreamResponse:
    config = _config(request)
    filename = request.query.get("filename") or ""
    subfolder = request.query.get("subfolder") or ""
    kind = request.query.get("type") or "output"
    if not filename:
        return _error("`filename` is required")
    roots = {"output": config.output_dir, "input": config.upload_dir, "temp": config.cache_dir}
    root = roots.get(kind)
    if root is None:
        return _error("`type` must be output, input or temp")
    candidate = root / subfolder / filename
    if Path(subfolder).is_absolute() or Path(filename).is_absolute():
        return _error("invalid path", status=400)
    if ".." in Path(subfolder).parts or ".." in Path(filename).parts:
        return _error("invalid path", status=400)
    if not within(root, candidate):
        return _error("invalid path", status=400)
    return await _serve_path(request, candidate)


async def upload_image(request: web.Request) -> web.Response:
    config = _config(request)
    if not request.content_type.startswith("multipart/"):
        return _error("multipart/form-data required", status=415)
    try:
        subfolder = safe_subfolder(request.query.get("subfolder") or "")
    except ValueError:
        return _error("invalid subfolder", status=400)
    dest_dir = config.upload_dir / subfolder if subfolder else config.upload_dir
    dest_dir.mkdir(parents=True, exist_ok=True)
    saved: list[dict[str, Any]] = []
    reader = await request.multipart()
    async for part in reader:
        if part.name not in {"image", "file"}:
            await part.release()
            continue
        name = safe_filename(part.filename or "upload.bin")
        dest = dest_dir / name
        if not within(config.upload_dir, dest):
            await part.release()
            return _error("invalid file name", status=400)
        size = await transfer.save_part(part, dest)
        saved.append({"name": name, "subfolder": subfolder, "type": "input", "bytes": size})
    if not saved:
        return _error("no file field named `image`")
    first = saved[0]
    return _json({"name": first["name"], "subfolder": first["subfolder"], "type": "input", "files": saved})


async def clear_cache(request: web.Request) -> web.Response:
    """Drop cached work. Plain = transient (host latents, legacy bases, temp
    files); ``clear_all`` also drops results, segments and saved latents.
    Uploads are caller material, not cache, and are never touched."""
    body = await _optional_body(request)
    if isinstance(body, web.Response):
        return body
    everything = body.get("clear_all", False)
    if not isinstance(everything, bool):
        return _error("`clear_all` must be a boolean")
    loop = asyncio.get_running_loop()
    disk = await loop.run_in_executor(
        None,
        functools.partial(diskcache.clear, _config(request).cache_dir, everything=everything),
    )
    # host-side encoded latents are transient conditioning in both modes
    latents = clear_material_cache()
    return _json({"ok": True, "cleared": {"disk": disk, "material_latents": latents}})


def _model_files(scan: dict[str, Any]) -> list[str]:
    """Every DiT file found under ``<models>/unet``, by bare file name.

    Not a whitelist: the whole directory is reported (``scan_models`` -> ``unet``)
    so the剧本台 dropdown mirrors what is actually on this service's disk. The
    value it writes back is the file name and ``model`` accepts that name
    directly (``_model_kind``). Per-file runnability (``ok`` / ``issues``) rides
    along in ``scan["unet"]`` -- a different-architecture file is listed with its
    reason rather than dropped.
    """
    return [str(entry.get("name")).strip() for entry in (scan.get("unet") or [])
            if str(entry.get("name") or "").strip()]


def _te_backend_choices(config: ServiceConfig) -> list[str]:
    """Backends this service can honour: ``native`` always, ``pk`` when its files exist."""
    out = ["native"]
    if _pk_available(config):
        out.append("pk")
    default = (getattr(config, "te_backend", "native") or "native").lower()
    if default not in out:
        out.insert(0, default)
    return out


def _capabilities(scan: dict[str, Any], config: ServiceConfig) -> dict[str, Any]:
    """Everything the剧本台 needs to build its run knobs from *this* service.

    The panel no longer guesses: model files, LoRAs, Star7 backends, sampler /
    scheduler / vae / upscale enums and the default limits are all reported by
    whichever service the run is aimed at.
    """
    dialogs = {
        # ``existing`` = plain SDPA; empty string is not a real choice
        "attention_backends": sorted({value for value in ATTENTION_BACKENDS.values() if value}),
        "vae": sorted(set(VAE_CHOICES.values())),
        "te_backends": _te_backend_choices(config),
        "model_files": _model_files(scan),
        "samplers": list(SAMPLER_NAMES),
        "schedulers": list(SCHEDULER_NAMES),
        "upscale_modes": sorted(UPSCALE_MODES),
    }
    defaults = {
        "model": GENERATE_DEFAULTS["model"],
        "vae": "sol",
        "te_backend": (getattr(config, "te_backend", "native") or "native").lower(),
        "sampler": DEFAULT_SAMPLER,
        "scheduler": DEFAULT_SCHEDULER,
        "attention_backend": "sol_sm75_all_int8",
        "steps": GENERATE_DEFAULTS["steps"],
        "guidance": GENERATE_DEFAULTS["guidance"],
        "ref_image_size": GENERATE_DEFAULTS["ref_image_size"],
    }
    limits = {
        "canvas_multiple": materials.CANVAS_MULTIPLE,
        # series submission hard-rejects any fps != 24 (see _validate_series)
        "fps": 24,
        "max_reference_images": MAX_REFERENCE_IMAGES,
        "max_reference_videos": MAX_REFERENCE_VIDEOS,
        "max_reference_audios": MAX_REFERENCE_AUDIOS,
        "max_steps": 200,
        "lora_strength": [-10.0, 10.0],
    }
    return {**dialogs, "defaults": defaults, "limits": limits}


async def list_models(request: web.Request) -> web.Response:
    app = request.app
    cache = app["models_cache"]
    if cache.get("at", 0) + 30 > time.time():
        return _json({"ok": True, **cache["data"]})
    config = _config(request)
    loop = asyncio.get_running_loop()
    data = await loop.run_in_executor(
        None, scan_models, config.models_dir, config.tokenizer_dir, config.cache_dir)
    payload = {**data, "capabilities": _capabilities(data, config)}
    app["models_cache"] = {"at": time.time(), "data": payload}
    return _json({"ok": True, **payload})


async def dependencies_view(request: web.Request) -> web.Response:
    loop = asyncio.get_running_loop()
    data = await loop.run_in_executor(None, dependencies)
    return _json({"ok": True, **data})


@web.middleware
async def error_middleware(request: web.Request, handler):
    try:
        return await handler(request)
    except web.HTTPException:
        raise
    except Exception as exc:
        log.exception("unhandled error on %s %s", request.method, request.path)
        return _error(f"{type(exc).__name__}: {exc}", status=500)


def create_app(
    config: ServiceConfig,
    store: JobStore,
    bus: EventLog,
    manager: JobManager,
) -> web.Application:
    app = web.Application(middlewares=[error_middleware], client_max_size=64 * 1024 * 1024)
    app["config"] = config
    app["store"] = store
    app["bus"] = bus
    app["manager"] = manager
    app["models_cache"] = {}
    app["started"] = monotonic()

    async def _on_startup(app: web.Application) -> None:
        await manager.start()

    async def _on_cleanup(app: web.Application) -> None:
        await manager.stop()

    app.on_startup.append(_on_startup)
    app.on_cleanup.append(_on_cleanup)

    router = app.router
    router.add_get("/", index)
    router.add_get("/v1/health", health)
    router.add_get("/v1/system/dependencies", dependencies_view)
    router.add_get("/v1/models", list_models)
    router.add_post("/v1/cache/clear", clear_cache)
    router.add_post("/v1/generations", create_generation)
    router.add_get("/v1/generations", list_generations)
    router.add_get("/v1/generations/{job_id}", get_generation)
    router.add_post("/v1/generations/{job_id}/cancel", cancel_generation)
    router.add_get("/v1/generations/{job_id}/events", generation_events)
    router.add_get("/v1/generations/{job_id}/files/{name}", generation_file)
    router.add_post("/v1/generations/{job_id}/export", generation_export)
    router.add_get("/v1/generations/{job_id}/export/status", generation_export_status)
    router.add_post("/v1/generations/{job_id}/export/status", generation_export_status)
    router.add_get("/v1/generations/{job_id}/second_sample_status",
                   generation_second_sample_status)
    router.add_post("/v1/generations/{job_id}/second_sample_status",
                    generation_second_sample_status)
    router.add_get("/v1/generations/{job_id}/exports/{name}", generation_export_file)
    router.add_post("/v1/probe", create_probe)
    router.add_get("/view", view)
    router.add_get("/api/view", view)
    router.add_post("/upload/image", upload_image)
    router.add_post("/api/upload/image", upload_image)
    return app
