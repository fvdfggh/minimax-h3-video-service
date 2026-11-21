from __future__ import annotations

from typing import Any, Callable

from .base import JobCancelled, JobContext, PipelineUnavailable
from .generate import run_generate
from .mapping import run_mapping
from .probe import run_probe
from .series import run_series

Pipeline = Callable[[JobContext, dict[str, Any]], dict[str, Any]]

PIPELINES: dict[str, Pipeline] = {
    "generate": run_generate,
    "series": run_series,
    "probe": run_probe,
    "mapping": run_mapping,
}

__all__ = [
    "PIPELINES",
    "JobCancelled",
    "JobContext",
    "PipelineUnavailable",
]
