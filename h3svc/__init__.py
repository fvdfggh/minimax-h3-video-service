"""Standalone MiniMax-H3 video service.

Runs on ComfyUI's embedded Python interpreter but never imports ``comfy.*``
or any custom-node package: the only ComfyUI artefacts it touches are the
model files and the Qwen tokenizer vocabulary on disk.
"""

__version__ = "0.1.0"
SERVICE_NAME = "minimax-h3-service"
