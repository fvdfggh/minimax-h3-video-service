"""Vendored SM75 CUDA kernels used by the standalone service.

``sol_sm75`` wraps the Star7 Sol all-int8 attention core. See NOTICE.md for
provenance, checksum and licensing.
"""

from . import sol_sm75

__all__ = ["sol_sm75"]
