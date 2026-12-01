from __future__ import annotations

import json
import logging
import platform
import sys
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from ..models.specs import CHECKPOINT_SPECS, CheckpointSpec

log = logging.getLogger(__name__)


PACKAGES = (
    "torch",
    "safetensors",
    "transformers",
    "diffusers",
    "comfy-kitchen",
    "aiohttp",
    "av",
    "numpy",
    "accelerate",
    "psutil",
)


def _version(name: str) -> str | None:
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None


def dependencies() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": {name: _version(name) for name in PACKAGES},
    }


def _quant_formats(fh, keys: list[str], limit: int = 400) -> list[dict[str, Any]]:
    formats: dict[str, int] = {}
    parsed = 0
    for key in keys:
        if not key.endswith(".comfy_quant"):
            continue
        try:
            raw = bytes(fh.get_tensor(key).tolist()).rstrip(b"\x00")
            spec = json.loads(raw.decode("utf-8"))
        except Exception:
            continue
        label = f"{spec.get('format')}|convrot={spec.get('convrot')}|g={spec.get('convrot_groupsize')}"
        formats[label] = formats.get(label, 0) + 1
        parsed += 1
        if parsed >= limit:
            break
    return [{"spec": label, "tensors": count} for label, count in sorted(formats.items())]


def _classify(keys: list[str]) -> str:
    key_set = set(keys)
    has = lambda prefix: any(k.startswith(prefix) for k in keys)
    if "adaln_t_table" in key_set and has("blocks.") and has("final_layer."):
        return "dit_curve"
    if (has("time_embedder.proj_in.") or has("r_time_embedder.proj_in.")) \
            and has("blocks.") and has("final_layer."):
        return "dit_interval"
    if has("model.embed_tokens.") and has("model.layers.0.") and has("visual.blocks.0."):
        return "qwen3vl_text_encoder"
    if has("decoder.transformer_blocks.") and has("encoder.down."):
        return "video_vae_vit"
    if has("decoder.blocks.") and has("encoder.down."):
        return "video_vae_cnn"
    if has("decoder.resblocks.") and has("encoder.block."):
        return "audio_vae_bigvgan"
    if has("in_blocks.") and has("conv_in."):
        return "latent_upscaler_3d"
    return "unknown"


def scan_checkpoint(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"exists": False, "path": str(path), "error": "missing"}
    info: dict[str, Any] = {
        "exists": True,
        "path": str(path),
        "bytes": path.stat().st_size,
    }
    try:
        from safetensors import safe_open
    except Exception as exc:  # pragma: no cover - environment problem
        info["error"] = f"safetensors import failed: {exc}"
        return info

    try:
        with safe_open(str(path), framework="pt", device="cpu") as fh:
            keys = list(fh.keys())
            dtypes: dict[str, int] = {}
            for key in keys:
                try:
                    dtype = str(fh.get_slice(key).get_dtype())
                except Exception:
                    dtype = "?"
                dtypes[dtype] = dtypes.get(dtype, 0) + 1
            metadata = fh.metadata() or {}
            info.update(
                tensors=len(keys),
                dtypes=dtypes,
                format=_classify(keys),
                quant=_quant_formats(fh, keys),
                metadata_keys=sorted(metadata.keys()),
                metadata={
                    key: (value if len(value) <= 4000 else value[:4000] + "…")
                    for key, value in metadata.items()
                },
                key_sample=keys[:8],
                key_tail=keys[-4:],
            )
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def scan_tokenizer(tokenizer_dir: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"path": str(tokenizer_dir), "exists": tokenizer_dir.exists()}
    if not tokenizer_dir.exists():
        return info
    names = {path.name: path.stat().st_size for path in tokenizer_dir.iterdir() if path.is_file()}
    info["files"] = names
    vocab = tokenizer_dir / "vocab.json"
    if vocab.exists():
        try:
            info["vocab_size"] = len(json.loads(vocab.read_text(encoding="utf-8")))
        except Exception as exc:
            info["error"] = f"vocab.json: {exc}"
    config = tokenizer_dir / "tokenizer_config.json"
    if config.exists():
        try:
            raw = json.loads(config.read_text(encoding="utf-8"))
            added = raw.get("added_tokens_decoder") or {}
            info["added_tokens"] = len(added)
            info["has_vision_tokens"] = any(
                entry.get("content") in {"<|vision_start|>", "<|vision_end|>"} for entry in added.values()
            )
        except Exception as exc:
            info["error"] = f"tokenizer_config.json: {exc}"
    return info


def probe_kernel() -> dict[str, Any]:
    """Round-trip a tiny tensor through the same INT8 ConvRot codec the checkpoints use."""
    result: dict[str, Any] = {}
    try:
        import torch
        import comfy_kitchen  # noqa: F401  (allowed: standalone pip package, not comfy.*)
        from comfy_kitchen.backends.eager.quantization import (
            dequantize_int8_convrot_weight,
            quantize_int8_convrot_weight,
        )

        weight = torch.randn(4, 256, dtype=torch.float32)
        quantized, scale = quantize_int8_convrot_weight(weight, 256)
        restored = dequantize_int8_convrot_weight(quantized, scale, 256)
        result.update(
            ok=True,
            backend="comfy_kitchen.eager",
            max_abs_error=float((restored - weight).abs().max().item()),
            quantized_dtype=str(quantized.dtype),
            scale_shape=list(scale.shape),
        )
    except Exception as exc:
        result.update(ok=False, error=f"{type(exc).__name__}: {exc}")
    return result


#: File types a LoRA can live in. ``<models>/loras`` is what ``_loras_param``
#: resolves against, so this must match what the service will actually accept.
LORA_EXTENSIONS = (".safetensors", ".ckpt", ".pt", ".pth", ".bin")


def scan_loras(models_dir: Path) -> list[dict[str, Any]]:
    """List the LoRA files this service can actually load, by bare file name.

    The剧本台 shows this as the LoRA picker; the value it writes back is the
    ``name`` here, which ``_loras_param`` resolves under ``<models>/loras``.
    """
    folder = models_dir / "loras"
    if not folder.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
        if not path.is_file() or path.suffix.lower() not in LORA_EXTENSIONS:
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        out.append({"name": path.name, "bytes": size})
    return out


def scan_unet(models_dir: Path, cache_dir: Path | None = None) -> list[dict[str, Any]]:
    """Every DiT file in ``<models>/unet`` with its structural verdict.

    The service used to know only the two hard-coded filenames; ``/v1/models``
    now reports the directory itself. Each entry says whether the pure-
    implementation DiT can map this file (``ok``) and, when it cannot, the
    concrete issues -- so a different-architecture file is surfaced with a
    reason instead of being silently dropped from the list.
    """
    from ..models.plans import build_file_plan
    from ..models.tensor_index import read_index

    folder = models_dir / "unet"
    if not folder.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
        if not path.is_file() or path.suffix.lower() != ".safetensors":
            continue
        entry: dict[str, Any] = {"name": path.name}
        try:
            entry["bytes"] = path.stat().st_size
        except OSError:
            continue
        try:
            index = read_index(path, cache_dir)
            spec = CheckpointSpec(key=f"dit_{path.stem}", kind="dit",
                                  folder="unet", filename=path.name, required=False)
            plan = build_file_plan("dit", spec, index)
            derived = plan.get("derived") or {}
            entry.update(
                tensors=plan.get("tensors"),
                ok=bool(plan.get("ok")),
                unknown=len((plan.get("coverage") or {}).get("unknown") or []),
                issues=list(plan.get("issues") or [])[:10],
                layers=derived.get("layers"),
                fewstep=bool(derived.get("interval_time_embedding")),
            )
        except Exception as exc:  # noqa: BLE001 - one bad file must not sink the list
            entry.update(ok=False, issues=[f"{type(exc).__name__}: {exc}"])
        out.append(entry)
    return out


def scan_models(models_dir: Path, tokenizer_dir: Path, cache_dir: Path | None = None) -> dict[str, Any]:
    checkpoints: dict[str, Any] = {}
    for spec in CHECKPOINT_SPECS:
        path = models_dir / spec.folder / spec.filename
        entry = scan_checkpoint(path)
        entry.update(key=spec.key, kind=spec.kind, required=spec.required, filename=spec.filename)
        checkpoints[spec.key] = entry

    def usable(keys: tuple[str, ...]) -> bool:
        return any(checkpoints[key].get("format", "unknown") != "unknown" and not checkpoints[key].get("error") for key in keys)

    dit_ready = usable(tuple(spec.key for spec in CHECKPOINT_SPECS if spec.kind == "dit"))
    tokenizer = scan_tokenizer(tokenizer_dir)
    required_ready = (
        dit_ready
        and checkpoints["text_encoder"].get("format") == "qwen3vl_text_encoder"
        and checkpoints["video_vae"].get("format", "").startswith("video_vae")
        and checkpoints["audio_vae"].get("format") == "audio_vae_bigvgan"
        and bool(tokenizer.get("exists"))
        and bool(tokenizer.get("has_vision_tokens"))
    )
    missing = [
        spec.key
        for spec in CHECKPOINT_SPECS
        if spec.required and (not checkpoints[spec.key].get("exists") or checkpoints[spec.key].get("error"))
    ]
    return {
        "models_dir": str(models_dir),
        "checkpoints": checkpoints,
        "unet": scan_unet(models_dir, cache_dir),
        "loras": scan_loras(models_dir),
        "tokenizer": tokenizer,
        "dit_ready": dit_ready,
        "generation_ready": bool(required_ready),
        "missing_required": missing,
    }
