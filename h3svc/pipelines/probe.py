from __future__ import annotations

from typing import Any

from .. import __version__
from ..util import atomic_write_json, utcnow
from .base import JobContext
from .inventory import dependencies, probe_kernel, scan_models


def run_probe(ctx: JobContext, params: dict[str, Any]) -> dict[str, Any]:
    """Read-only readiness check: model headers, tokenizer files, INT8 kernel.

    This is a real job (persisted, streamed, cancellable) so the queue,
    storage and SSE paths can be exercised before the diffusion pipeline lands.
    """
    ctx.progress(2, "scan", "reading environment")
    deps = dependencies()
    ctx.check_cancelled()

    ctx.progress(15, "models", f"scanning {ctx.config.models_dir}")
    models = scan_models(ctx.config.models_dir, ctx.config.tokenizer_dir)
    ctx.check_cancelled()

    ctx.progress(75, "kernel", "round-tripping INT8 ConvRot")
    kernel = probe_kernel()
    ctx.check_cancelled()

    report = {
        "service": {"name": "minimax-h3-service", "version": __version__},
        "generated_at": utcnow(),
        "job_id": ctx.job["id"],
        "config": {
            "device": ctx.config.device,
            "dtype": ctx.config.dtype,
            "models_dir": str(ctx.config.models_dir),
            "tokenizer_dir": str(ctx.config.tokenizer_dir),
            "data_dir": str(ctx.config.data_dir),
        },
        "dependencies": deps,
        "kernel": kernel,
        "models": models,
    }

    ctx.progress(92, "write", "writing report")
    path = ctx.output_dir / "probe.json"
    atomic_write_json(path, report)

    if not models.get("generation_ready"):
        ctx.log_line(
            "model set is not generation-ready: missing " + ", ".join(models.get("missing_required") or [])
            if models.get("missing_required")
            else "model set is not generation-ready (see probe.json)",
            level="warning",
        )
    if not kernel.get("ok"):
        ctx.log_line(f"INT8 kernel probe failed: {kernel.get('error')}", level="warning")

    return {
        "kind": "probe",
        "files": [
            {
                "name": path.name,
                "subfolder": ctx.job["id"],
                "bytes": path.stat().st_size,
                "content_type": "application/json",
            }
        ],
        "meta": {
            "generation_ready": models.get("generation_ready"),
            "missing_required": models.get("missing_required") or [],
            "kernel_ok": kernel.get("ok"),
            "python": deps.get("python"),
        },
    }
