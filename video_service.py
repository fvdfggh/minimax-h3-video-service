"""Standalone video service entry point.

Runs on ComfyUI's embedded interpreter but does **not** start, import or talk to
the ComfyUI runtime. The implementation lives in the ``h3svc`` package next to
this file.

The project sits next to the ComfyUI portable directory (both on the Desktop),
so the interpreter, models and tokenizer are located through ``--comfyui-dir``
(env ``H3SVC_COMFYUI_DIR``):

    set COMFYUI_DIR=%USERPROFILE%\\Desktop\\comfyui
    %COMFYUI_DIR%\\python_embeded\\python.exe -s video_service.py --comfyui-dir %COMFYUI_DIR% --port 8190

The service keeps its own output/, cache/, input/ and state/ under
``video_service_data`` inside this project by default; see ``h3svc.config`` for
every switch.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from h3svc.__main__ import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
