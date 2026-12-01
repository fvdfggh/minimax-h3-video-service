"""Star7 Sol Q64/K64 all-int8 attention, called through its ctypes ABI.

The kernel source lives in the Star7 node pack (MIT, see NOTICE.md); this module
is the service's own binding so no ComfyUI or node-pack module is imported. The
math per call: INT8 Q (per 16 rows) and INT8 K (per 64 rows) feed INT8 tensor
core QK with INT32 accumulation; the exact blocks plus per-block centroids share
one FP32 online softmax; both PV products run as U8 x INT8 tensor cores.
"""

from __future__ import annotations

import ctypes
import hashlib
import threading
from pathlib import Path

import torch

ABI_VERSION = 7
BLOCK_Q = 64
BLOCK_K = 64
HEAD_DIM = 128
DEFAULT_TAU = 1.0

_BINARY_NAME = "star7_sla_sm75_v7_sol_nativepreprocess.dll"
_BINARY_SHA256 = "cb9876952b6e5f969bbee12a1f2a725e38960129e6b08abe036adccf38759574"

_lock = threading.Lock()
_library = None
_load_error: Exception | None = None
_available: tuple[bool, str] | None = None


def _bind() -> ctypes.CDLL:
    global _library, _load_error
    if _library is not None:
        return _library
    if _load_error is not None:
        raise RuntimeError(f"Sol SM75 binary failed to load: {_load_error}")
    try:
        path = Path(__file__).with_name(_BINARY_NAME)
        if not path.is_file():
            raise FileNotFoundError(f"Sol SM75 binary is missing: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != _BINARY_SHA256:
            raise RuntimeError(
                f"Sol SM75 binary checksum mismatch: expected {_BINARY_SHA256}, got {digest}"
            )
        lib = ctypes.CDLL(str(path))
        lib.star7_sla_sm75_abi_version.argtypes = []
        lib.star7_sla_sm75_abi_version.restype = ctypes.c_int
        lib.star7_sol_sm75_shared_bytes.argtypes = []
        lib.star7_sol_sm75_shared_bytes.restype = ctypes.c_int

        uint64 = ctypes.c_uint64
        int32 = ctypes.c_int
        lib.star7_sol_sm75_prepare_routes.argtypes = [
            *([uint64] * 11), *([int32] * 4), ctypes.c_float, ctypes.c_float,
            int32, int32, uint64,
        ]
        lib.star7_sol_sm75_prepare_routes.restype = int32
        lib.star7_sol_sm75_quantize.argtypes = [
            *([uint64] * 3), *([int32] * 4), uint64,
        ]
        lib.star7_sol_sm75_quantize.restype = int32
        lib.star7_sol_sm75_launch_all_int8_complete.argtypes = [
            *([uint64] * 14), *([int32] * 7), ctypes.c_float, uint64,
        ]
        lib.star7_sol_sm75_launch_all_int8_complete.restype = int32
        lib.star7_sla_sm75_quant_v_int8.argtypes = [
            *([uint64] * 3), *([int32] * 5), *([ctypes.c_int64] * 3),
            int32, uint64,
        ]
        lib.star7_sla_sm75_quant_v_int8.restype = int32

        found = int(lib.star7_sla_sm75_abi_version())
        if found != ABI_VERSION:
            raise RuntimeError(f"Sol SM75 ABI mismatch: expected {ABI_VERSION}, got {found}")
        _library = lib
        return lib
    except Exception as exc:
        _load_error = exc
        raise


def available() -> tuple[bool, str]:
    global _available
    if _available is not None:
        return _available
    if not torch.cuda.is_available():
        _available = (False, "CUDA is unavailable")
        return _available
    capability = torch.cuda.get_device_capability()
    if capability != (7, 5):
        _available = (False, f"Sol SM75 requires compute capability 7.5, got {capability}")
        return _available
    try:
        lib = _bind()
        shared = int(lib.star7_sol_sm75_shared_bytes())
    except Exception as exc:
        _available = (False, str(exc))
        return _available
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    maximum = int(getattr(props, "shared_memory_per_block_optin", 0) or 0)
    if maximum and shared > maximum:
        _available = (False, f"kernel needs {shared} shared bytes, GPU allows {maximum}")
        return _available
    _available = (True, f"Sol Q64/K64 all-int8, shared={shared} bytes")
    return _available


def _quantize(value: torch.Tensor, block: int) -> tuple[torch.Tensor, torch.Tensor]:
    batch, heads, length, _ = value.shape
    groups = (length + block - 1) // block
    out = torch.empty_like(value, dtype=torch.int8)
    scale = torch.empty((batch, heads, groups), dtype=torch.float32, device=value.device)
    lib = _bind()
    stream = torch.cuda.current_stream(value.device).cuda_stream
    code = int(lib.star7_sol_sm75_quantize(
        value.data_ptr(), out.data_ptr(), scale.data_ptr(),
        batch, heads, length, int(block), stream,
    ))
    if code:
        raise RuntimeError(f"Sol SM75 quantization failed with code={code}")
    return out, scale


def _quantize_v(value: torch.Tensor, padded_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    batch, heads, _, head_dim = value.shape
    out = torch.empty((batch, heads, head_dim, padded_length), dtype=torch.int8, device=value.device)
    scale = torch.empty((batch, heads, head_dim), dtype=torch.float32, device=value.device)
    lib = _bind()
    stream = torch.cuda.current_stream(value.device).cuda_stream
    code = int(lib.star7_sla_sm75_quant_v_int8(
        value.data_ptr(), out.data_ptr(), scale.data_ptr(),
        batch, heads, value.shape[2], head_dim, padded_length,
        value.stride(0), value.stride(1), value.stride(2), 1, stream,
    ))
    if code:
        raise RuntimeError(f"Sol SM75 V quantization failed with code={code}")
    return out, scale


def _pack_lut(
    exact_mask: torch.Tensor, row_count: torch.Tensor, blocks: int, stride: int,
) -> torch.Tensor:
    """Place each row's exact key blocks in ascending order.

    The bundled pack_mask_lut kernel passes per-warp counts through shared
    memory and starts returning permuted rows once key_blocks exceeds one warp
    (32), so the online-softmax order -- and the output -- depends on thread
    timing.  Building the table here pins the order for every length.
    """
    rows = exact_mask.shape[0] * exact_mask.shape[1] * blocks
    selected = exact_mask.reshape(rows, blocks).to(torch.int32)
    counts = row_count.reshape(rows)
    if not torch.equal(selected.sum(1, dtype=torch.int32), counts):
        raise RuntimeError("Sol routing mask disagrees with its row counts")
    rank = selected.cumsum(1, dtype=torch.int32) - 1
    lut = torch.full((rows, stride), -1, dtype=torch.int32, device=exact_mask.device)
    row_idx, key_idx = selected.nonzero(as_tuple=True)
    lut[row_idx, rank[row_idx, key_idx]] = key_idx.to(torch.int32)
    return lut.reshape(*exact_mask.shape[:-1], stride)


def _route(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, tau: float,
           sink_start: int | None, sink_tokens: int) -> dict:
    batch, heads, length, head_dim = q.shape
    blocks = (length + BLOCK_K - 1) // BLOCK_K
    padded_blocks = ((blocks + BLOCK_K - 1) // BLOCK_K) * BLOCK_K
    summaries = (batch, heads, padded_blocks, head_dim)
    q_centroid = torch.empty(summaries, dtype=q.dtype, device=q.device)
    k_centroid = torch.empty_like(q_centroid)
    v_centroid = torch.empty_like(q_centroid)
    k_mean = torch.empty((batch, heads, head_dim), dtype=torch.float32, device=q.device)
    k_variance = torch.empty_like(k_mean)
    threshold = torch.empty((batch, heads, blocks), dtype=torch.float32, device=q.device)
    exact_mask = torch.empty((batch, heads, blocks, blocks), dtype=torch.uint8, device=q.device)
    row_count = torch.empty((batch, heads, blocks), dtype=torch.int32, device=q.device)
    if sink_tokens > 0:
        start = length - int(sink_tokens) if sink_start is None else int(sink_start)
        sink_first = max(0, start // BLOCK_K)
        sink_last = min(blocks, (start + int(sink_tokens) + BLOCK_K - 1) // BLOCK_K)
    else:
        sink_first = sink_last = blocks
    lib = _bind()
    stream = torch.cuda.current_stream(q.device).cuda_stream
    code = int(lib.star7_sol_sm75_prepare_routes(
        q.data_ptr(), k.data_ptr(), v.data_ptr(),
        q_centroid.data_ptr(), k_centroid.data_ptr(), v_centroid.data_ptr(),
        k_mean.data_ptr(), k_variance.data_ptr(), threshold.data_ptr(),
        exact_mask.data_ptr(), row_count.data_ptr(),
        batch, heads, length, padded_blocks, float(tau), head_dim ** -0.5,
        sink_first, sink_last, stream,
    ))
    if code:
        raise RuntimeError(f"Sol SM75 routing failed with code={code}")
    extremes = row_count.aminmax()
    minimum, maximum, total = (
        int(value) for value in torch.stack(
            (extremes.min, extremes.max, row_count.sum())
        ).tolist()
    )
    if minimum <= 0 or maximum > blocks:
        raise RuntimeError(f"Sol SM75 routing produced invalid counts {minimum}..{maximum}")
    lut = _pack_lut(exact_mask, row_count, blocks, maximum)
    return {
        "row_count": row_count,
        "lut": lut,
        "density": float(total) / (batch * heads * blocks),
        "minimum": minimum,
        "maximum": maximum,
        "exact_mask": exact_mask,
        "k_centroid": k_centroid,
        "v_centroid": v_centroid,
        "centroid_count": blocks,
        "centroid_padded": padded_blocks,
    }


def run(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    tau: float = DEFAULT_TAU,
    sink_start: int | None = None,
    sink_tokens: int = 0,
) -> torch.Tensor:
    """Return attention output for contiguous FP16 [B,H,L,128] Q/K/V."""
    if q.dtype != torch.float16 or k.dtype != torch.float16 or v.dtype != torch.float16:
        raise TypeError("Sol SM75 requires FP16 Q/K/V")
    if q.shape != k.shape or q.shape != v.shape or q.ndim != 4 or q.shape[-1] != HEAD_DIM:
        raise ValueError("Sol SM75 requires equal [B,H,L,128] Q/K/V")
    if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()):
        raise ValueError("Sol SM75 requires contiguous tensors")
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise ValueError("Sol SM75 requires CUDA tensors")
    ok, reason = available()
    if not ok:
        raise RuntimeError(f"Sol SM75 is unavailable: {reason}")

    batch, heads, length, _ = q.shape
    with torch.cuda.device(q.device):
        routing = _route(q, k, v, tau=tau, sink_start=sink_start, sink_tokens=sink_tokens)
        query_blocks = int(routing["row_count"].shape[-1])
        key_blocks = (length + BLOCK_K - 1) // BLOCK_K
        q_int8, q_scale = _quantize(q, 16)
        del q
        required = query_blocks * 4
        if q_scale.shape[-1] < required:
            q_scale = torch.nn.functional.pad(q_scale, (0, required - q_scale.shape[-1]), value=1.0)
        k_int8, k_scale = _quantize(k, BLOCK_K)
        del k
        k_centroid_int8, k_centroid_scale = _quantize(routing["k_centroid"], BLOCK_K)
        padded_length = key_blocks * BLOCK_K
        v_int8, v_scale = _quantize_v(v, padded_length)
        v_centroid_int8, v_centroid_scale = _quantize_v(
            routing["v_centroid"], int(routing["centroid_padded"])
        )
        output = torch.empty_like(v)
        lib = _bind()
        stream = torch.cuda.current_stream(q_int8.device).cuda_stream
        code = int(lib.star7_sol_sm75_launch_all_int8_complete(
            q_int8.data_ptr(), k_int8.data_ptr(), v_int8.data_ptr(),
            q_scale.data_ptr(), k_scale.data_ptr(), v_scale.data_ptr(),
            routing["row_count"].data_ptr(), routing["lut"].data_ptr(),
            k_centroid_int8.data_ptr(), v_centroid_int8.data_ptr(),
            k_centroid_scale.data_ptr(), v_centroid_scale.data_ptr(),
            routing["exact_mask"].data_ptr(), output.data_ptr(),
            batch, heads, length, padded_length, int(routing["lut"].shape[-1]),
            int(routing["centroid_count"]), int(routing["centroid_padded"]),
            HEAD_DIM ** -0.5, stream,
        ))
    if code:
        raise RuntimeError(f"Sol SM75 attention failed with cudaError={code}")
    return output
