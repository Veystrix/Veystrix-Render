"""Clean-room M4-native Sylvester FWHT-256 + W8A8 Metal GEMM runtime for Veystrix-Render."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import mlx.core as mx
import numpy as np

_KERNELS_DIR = Path(__file__).resolve().parent / "kernels"
_KERNEL_PATH = _KERNELS_DIR / "vr_w8a8_m4.metal"
_FWHT_KERNEL_PATH = _KERNELS_DIR / "vr_fwht256_quant.metal"


def _build_sylvester_hadamard_256() -> np.ndarray:
    """Construct exact orthonormal 256x256 Sylvester Walsh-Hadamard matrix (matches 8-stage FWHT)."""
    h = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float32)
    for _ in range(7):
        h = np.kron(h, np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float32))
    return (h / 16.0).astype(np.float32)


_H256_NP = _build_sylvester_hadamard_256()
_H256_MX: mx.array | None = None


def hadamard_256() -> mx.array:
    """Lazy-initialized orthonormal Sylvester H256 matrix on MLX device."""
    global _H256_MX
    if _H256_MX is None:
        _H256_MX = mx.array(_H256_NP, dtype=mx.float32)
    return _H256_MX


@cache
def _vr_fwht256_kernel():
    return mx.fast.metal_kernel(
        name="vr_fwht256_quant",
        input_names=["x"],
        output_names=["xq", "row_scale"],
        source=_FWHT_KERNEL_PATH.read_text(encoding="utf-8"),
    )


@cache
def _vr_w8a8_kernel():
    return mx.fast.metal_kernel(
        name="vr_w8a8_m4_gemm_v2",
        input_names=["x", "w", "row_scale", "col_scale"],
        output_names=["y"],
        header="#include <metal_simdgroup_matrix>\n",
        source=_KERNEL_PATH.read_text(encoding="utf-8"),
    )


def rotate_quantize_activations(x: mx.array) -> tuple[mx.array, mx.array]:
    """Fused Sylvester FWHT-256 rotation + dynamic per-row symmetric int8 quantization."""
    m, k = int(x.shape[0]), int(x.shape[1])
    if mx.default_device() == mx.Device(mx.gpu) and (k % 256 == 0):
        xq, row_scale = _vr_fwht256_kernel()(
            inputs=[x],
            grid=(m * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(m, k), (m,)],
            output_dtypes=[mx.int8, mx.float32],
        )
        return xq, row_scale
    rotated = (x.astype(mx.float32).reshape(-1, 256) @ hadamard_256()).reshape(x.shape)
    scale = mx.maximum(mx.max(mx.abs(rotated), axis=-1) / 127.0, 1e-20)
    xq = mx.clip(mx.round(rotated / scale[:, None]), -127.0, 127.0).astype(mx.int8)
    return xq, scale


def w8a8_matmul_prequant(
    xq: mx.array,
    row_scale: mx.array,
    w_int8: mx.array,
    w_scale: mx.array,
    out_dtype,
    bias: mx.array | None = None,
    bm_override: int | None = None,
    bk_override: int | None = None,
) -> mx.array:
    """Execute ConvRot W8A8 GEMM from pre-rotated (xq, row_scale) on M4-native Metal kernel."""
    m, k = int(xq.shape[0]), int(xq.shape[1])
    n = int(w_int8.shape[0])
    col_scale = mx.broadcast_to(w_scale.reshape(-1), (n,)).astype(mx.float32)

    on_gpu = mx.default_device() == mx.Device(mx.gpu)
    if on_gpu and (k % 32 == 0):
        bm = bm_override if bm_override is not None else (32 if m <= 256 else 64)
        bk = bk_override if bk_override is not None else (64 if (bm == 32 and k % 64 == 0) else 32)
        bn = 64
        grid_x = ((n + bn - 1) // bn) * 128
        grid_y = (m + bm - 1) // bm
        (y,) = _vr_w8a8_kernel()(
            inputs=[xq, w_int8, row_scale.astype(mx.float32), col_scale],
            template=[("T", out_dtype), ("BM", bm), ("BN", bn), ("BK", bk)],
            grid=(grid_x, grid_y, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(m, n)],
            output_dtypes=[out_dtype],
        )
    else:
        y = ((xq.astype(mx.float32) @ w_int8.astype(mx.float32).T) * row_scale[:, None] * col_scale[None, :]).astype(
            out_dtype
        )

    if bias is not None:
        y = y + bias.astype(out_dtype)
    return y


def w8a8_linear_m4(
    x: mx.array,
    w_int8: mx.array,
    w_scale: mx.array,
    bias: mx.array | None = None,
    bm_override: int | None = None,
    bk_override: int | None = None,
) -> mx.array:
    """Execute FWHT-256 + W8A8 GEMM on M4-native Metal kernels (100% lazy, zero sync)."""
    xq, row_scale = rotate_quantize_activations(x)
    return w8a8_matmul_prequant(
        xq,
        row_scale,
        w_int8,
        w_scale,
        x.dtype,
        bias=bias,
        bm_override=bm_override,
        bk_override=bk_override,
    )
