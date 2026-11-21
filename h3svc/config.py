from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, replace
from pathlib import Path

from . import SERVICE_NAME


def project_root() -> Path:
    # video_service/h3svc/config.py -> video_service/
    return Path(__file__).resolve().parents[1]


def default_comfyui_dir() -> Path:
    """ComfyUI 便携包的默认位置：与本项目同级（都在桌面）。

    项目以前住在 comfyui/ 里，``parents[2]`` 就能摸到模型和分词器；挪出来之后
    必须显式指过去，所以有了 ``--comfyui-dir``（环境变量 ``H3SVC_COMFYUI_DIR``）。
    """
    return project_root().parent / "comfyui"


@dataclass(frozen=True)
class ServiceConfig:
    host: str
    port: int
    data_dir: Path
    #: ComfyUI 便携包根目录（含 python_embeded/ 与 ComfyUI/）；只借用它的
    #: 模型与运行环境，不加载它的运行时
    comfyui_dir: Path
    models_dir: Path
    tokenizer_dir: Path
    device: str
    dtype: str
    log_level: str
    keep_jobs: int
    #: replica devices; empty means a single replica on ``device``. Each device
    #: holds a full model copy and runs one job at a time.
    devices: tuple[str, ...] = ()
    #: ``None`` = merge the production LoRA for the requested model
    #: (see ``h3svc.models.lora.PRODUCTION_LORAS``); ``()`` = none.
    lora: tuple[tuple[Path, float], ...] | None = None
    #: byte budget shared by cache/results and cache/segments; 0 disables the
    #: result and segment disk caches (ComfyUI's ``--cache-none``)
    cache_max_bytes: int = 20 << 30
    #: LRU limits of the process-wide encoded-material and ViT-feature caches
    material_cache_entries: int = 64
    material_cache_bytes: int = 512 << 20
    vision_cache_items: int = 8
    vision_cache_bytes: int = 1 << 30

    @property
    def replica_devices(self) -> tuple[str, ...]:
        return self.devices or (self.device,)

    def for_device(self, device: str) -> "ServiceConfig":
        return self if device == self.device else replace(self, device=device)

    @property
    def output_dir(self) -> Path:
        return self.data_dir / "output"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "input"

    @property
    def state_dir(self) -> Path:
        return self.data_dir / "state"

    @property
    def jobs_dir(self) -> Path:
        return self.state_dir / "jobs"

    @property
    def events_dir(self) -> Path:
        return self.state_dir / "events"

    def ensure_dirs(self) -> None:
        for path in (
            self.data_dir,
            self.output_dir,
            self.cache_dir,
            self.upload_dir,
            self.state_dir,
            self.jobs_dir,
            self.events_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


def _env_path(name: str, fallback: Path) -> Path:
    raw = os.environ.get(name)
    return Path(raw).expanduser() if raw else fallback


def _env_opt(name: str) -> Path | None:
    raw = os.environ.get(name)
    return Path(raw).expanduser() if raw else None


def build_parser() -> argparse.ArgumentParser:
    project = project_root()
    comfy = _env_opt("H3SVC_COMFYUI_DIR") or default_comfyui_dir()
    parser = argparse.ArgumentParser(
        prog=SERVICE_NAME,
        description="Standalone MiniMax-H3 video generation service (no ComfyUI runtime).",
    )
    parser.add_argument("--host", default=os.environ.get("H3SVC_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("H3SVC_PORT", "8190")))
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=_env_path("H3SVC_DATA_DIR", project / "video_service_data"),
        help="root for output/, cache/, input/ and state/ (default: video_service_data inside this project)",
    )
    parser.add_argument(
        "--comfyui-dir",
        type=Path,
        default=comfy,
        help="ComfyUI portable root (the one holding python_embeded/ and ComfyUI/). "
             "Models and the tokenizer default to paths under it; the launcher also "
             "finds python_embeded here (default: sibling 'comfyui' next to this project; "
             "env H3SVC_COMFYUI_DIR)",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=_env_opt("H3SVC_MODELS_DIR"),
        help="model root (default: <comfyui-dir>/ComfyUI/models)",
    )
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=_env_opt("H3SVC_TOKENIZER_DIR"),
        help="Qwen2/Qwen3-VL vocabulary (default: "
             "<comfyui-dir>/ComfyUI/comfy/text_encoders/qwen25_tokenizer)",
    )
    parser.add_argument("--device", default=os.environ.get("H3SVC_DEVICE", "cuda:0"))
    parser.add_argument(
        "--devices",
        default=os.environ.get("H3SVC_DEVICES", ""),
        help="comma-separated replica devices (e.g. cuda:0,cuda:1); one full model copy "
             "per card, one job per card. Overrides --device when set",
    )
    parser.add_argument(
        "--dtype",
        default=os.environ.get("H3SVC_DTYPE", "auto"),
        help="DiT compute dtype: auto (fp16 below sm80, bf16 on sm80+, fp32 on CPU) or a torch dtype name",
    )
    parser.add_argument("--log-level", default=os.environ.get("H3SVC_LOG_LEVEL", "INFO"))
    parser.add_argument(
        "--keep-jobs",
        type=int,
        default=int(os.environ.get("H3SVC_KEEP_JOBS", "500")),
        help="number of finished job records kept on disk",
    )
    parser.add_argument(
        "--lora",
        action="append",
        metavar="PATH[@STRENGTH]",
        default=None,
        help="LoRA merged into the DiT before sampling; repeatable. Relative names "
             "are looked up in models/loras. 'none' disables the production default "
             "(ref2va: turbo 4-step @0.75; fl2va: rank64 @1.0 + TaoMate @0.75)",
    )
    parser.add_argument(
        "--cache-max-gb",
        type=float,
        default=float(os.environ.get("H3SVC_CACHE_MAX_GB", "20")),
        help="disk budget shared by cache/results and cache/segments; entries are "
             "evicted least-recently-used. 0 disables result/segment caching, like "
             "ComfyUI's --cache-none (default: 20)",
    )
    parser.add_argument(
        "--cache-none",
        action="store_true",
        help="alias for --cache-max-gb 0",
    )
    parser.add_argument(
        "--material-cache-entries",
        type=int,
        default=int(os.environ.get("H3SVC_MATERIAL_CACHE_ENTRIES", "64")),
        help="encoded keyframe/reference latents kept in RAM (LRU, default: 64)",
    )
    parser.add_argument(
        "--material-cache-mb",
        type=int,
        default=int(os.environ.get("H3SVC_MATERIAL_CACHE_MB", "512")),
        help="byte budget of the encoded-material cache in MB (default: 512)",
    )
    parser.add_argument(
        "--vision-cache-items",
        type=int,
        default=int(os.environ.get("H3SVC_VISION_CACHE_ITEMS", "8")),
        help="Qwen3-VL feature sets kept in RAM (LRU, default: 8)",
    )
    parser.add_argument(
        "--vision-cache-mb",
        type=int,
        default=int(os.environ.get("H3SVC_VISION_CACHE_MB", "1024")),
        help="byte budget of the ViT feature cache in MB (default: 1024)",
    )
    return parser


def _parse_lora(values: list[str] | None, models_dir: Path) -> tuple[tuple[Path, float], ...] | None:
    if not values:
        return None
    out: list[tuple[Path, float]] = []
    for raw in values:
        item = raw.strip()
        if item.lower() in ("none", "off", "no"):
            if len(values) > 1:
                raise SystemExit("--lora: 'none' cannot be combined with other --lora values")
            return ()
        strength = 1.0
        if "@" in item:
            item, _, tail = item.rpartition("@")
            try:
                strength = float(tail)
            except ValueError:
                raise SystemExit(f"--lora: bad strength in {raw!r} (want PATH[@STRENGTH])") from None
        path = Path(item).expanduser()
        if not path.is_absolute():
            candidate = models_dir / "loras" / path
            path = candidate if candidate.is_file() else path
        path = path.resolve()
        if not path.is_file():
            raise SystemExit(f"--lora: file not found: {path}")
        out.append((path, strength))
    return tuple(out)


def config_from_args(argv: list[str] | None = None) -> ServiceConfig:
    args = build_parser().parse_args(argv)
    comfyui_dir = args.comfyui_dir.expanduser().resolve()
    models_dir = (args.models_dir or comfyui_dir / "ComfyUI" / "models").expanduser().resolve()
    tokenizer_dir = (args.tokenizer_dir
                     or comfyui_dir / "ComfyUI" / "comfy" / "text_encoders" / "qwen25_tokenizer"
                     ).expanduser().resolve()
    devices = tuple(item.strip() for item in args.devices.split(",") if item.strip())
    if devices:
        if len(set(devices)) != len(devices):
            raise SystemExit("--devices: duplicate device")
        if len(devices) > 1 and any(not item.startswith("cuda") for item in devices):
            raise SystemExit("--devices: replica mode needs CUDA devices")
        device = devices[0]
    else:
        device = args.device
    return ServiceConfig(
        host=args.host,
        port=args.port,
        data_dir=args.data_dir.expanduser().resolve(),
        comfyui_dir=comfyui_dir,
        models_dir=models_dir,
        tokenizer_dir=tokenizer_dir,
        device=device,
        dtype=args.dtype,
        log_level=args.log_level.upper(),
        keep_jobs=max(0, args.keep_jobs),
        devices=devices,
        lora=_parse_lora(args.lora, models_dir),
        cache_max_bytes=(0 if args.cache_none
                         else int(max(0.0, args.cache_max_gb) * (1 << 30))),
        material_cache_entries=max(1, args.material_cache_entries),
        material_cache_bytes=max(0, args.material_cache_mb) << 20,
        vision_cache_items=max(1, args.vision_cache_items),
        vision_cache_bytes=max(0, args.vision_cache_mb) << 20,
    )
