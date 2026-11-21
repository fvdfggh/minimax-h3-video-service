from __future__ import annotations

from typing import Any

from ..models.plans import build_all_plans
from ..util import atomic_write_json, utcnow
from .base import JobContext


def run_mapping(ctx: JobContext, params: dict[str, Any]) -> dict[str, Any]:
    """Read-only: map every checkpoint tensor onto its planned module."""
    ctx.progress(2, "scan", "indexing checkpoint headers")

    def on_progress(position: int, total: int, key: str) -> None:
        ctx.check_cancelled()
        percent = 2 + 88 * (position / max(total, 1))
        ctx.progress(percent, "mapping", f"{key} ({position}/{total})")

    report = build_all_plans(ctx.config.models_dir, ctx.config.cache_dir, on_progress)
    ctx.check_cancelled()

    plans = report["plans"]
    summary = {
        key: {
            "ok": plan.get("ok"),
            "exists": plan.get("exists"),
            "tensors": plan.get("tensors"),
            "int8_tensors": plan.get("int8_tensors"),
            "unknown_keys": len(plan.get("coverage", {}).get("unknown") or []),
            "issues": len(plan.get("issues") or []),
        }
        for key, plan in plans.items()
    }
    report.update(generated_at=utcnow(), job_id=ctx.job["id"], summary=summary)

    ctx.progress(94, "write", "writing mapping report")
    path = ctx.output_dir / "mapping.json"
    atomic_write_json(path, report)

    failed = [key for key, plan in plans.items() if plan.get("exists") and not plan.get("ok")]
    if failed:
        ctx.log_line("mapping checks failed for: " + ", ".join(failed), level="warning")

    return {
        "kind": "mapping",
        "files": [
            {
                "name": path.name,
                "subfolder": ctx.job["id"],
                "bytes": path.stat().st_size,
                "content_type": "application/json",
            }
        ],
        "meta": {
            "ok": report.get("ok"),
            "plans": summary,
        },
    }
