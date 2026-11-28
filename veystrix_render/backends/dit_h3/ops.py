"""Fast native Metal MLX ops (zero JIT overhead, zero swap pressure) for MiniMax-H3-Image."""

from __future__ import annotations

from typing import Any

import mlx.core as mx

BF16 = mx.bfloat16
F32 = mx.float32


def arrays(tree: Any) -> list[mx.array]:
    """Collect all mx.array leaves from nested dicts/lists/tuples for mx.eval or mx.async_eval."""
    if isinstance(tree, mx.array):
        return [tree]
    if isinstance(tree, dict):
        return [a for v in tree.values() for a in arrays(v)]
    if isinstance(tree, (list, tuple)):
        return [a for v in tree for a in arrays(v)]
    return []


def rms_norm_torch(
    x: mx.array,
    weight: mx.array | None,
    eps: float,
    fast_math: bool = False,
) -> mx.array:
    """Single-kernel mx.fast.rms_norm in fast_math mode, or exact PyTorch rounding."""
    if fast_math:
        return mx.fast.rms_norm(x, weight, eps)
    xf = x.astype(F32)
    y = xf * mx.rsqrt(mx.mean(mx.square(xf), axis=-1, keepdims=True) + eps)
    if weight is not None:
        y = y * weight.astype(F32)
    return y.astype(x.dtype)


def rms_norm_hf(
    x: mx.array,
    weight: mx.array,
    eps: float,
    fast_math: bool = False,
) -> mx.array:
    """Single-kernel mx.fast.rms_norm in fast_math mode, or exact HF Qwen3-VL rounding."""
    if fast_math:
        return mx.fast.rms_norm(x, weight, eps)
    xf = x.astype(F32)
    y = (xf * mx.rsqrt(mx.mean(mx.square(xf), axis=-1, keepdims=True) + eps)).astype(x.dtype)
    return weight * y


def silu(x: mx.array) -> mx.array:
    xf = x.astype(F32)
    return (xf * mx.sigmoid(xf)).astype(x.dtype)


def swiglu(value: mx.array, gate: mx.array) -> mx.array:
    gf = gate.astype(F32)
    return value * (gf * mx.sigmoid(gf)).astype(gate.dtype)


def modulate_affine(x: mx.array, scale: mx.array, shift: mx.array) -> mx.array:
    return x * (1.0 + scale) + shift


def gated_residual(h: mx.array, gate: mx.array, y: mx.array) -> mx.array:
    return h + gate * y


def apply_rope_dit(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    r = int(cos.shape[-1])
    rot = x[..., :r]
    keep = x[..., r:]
    half = r // 2
    rotated = mx.concatenate([-rot[..., half:], rot[..., :half]], axis=-1)
    out = rot * cos[:, None, :] + rotated * sin[:, None, :]
    if keep.shape[-1] == 0:
        return out
    return mx.concatenate([out, keep], axis=-1)


def apply_rope_1d(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    rotated = mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return x * cos + rotated * sin


def linear(x: mx.array, weight: mx.array, bias: mx.array | None = None) -> mx.array:
    if bias is None:
        return x @ weight.T
    return mx.addmm(bias.astype(x.dtype), x, weight.T)


def qlinear(x: mx.array, layer: dict[str, Any]) -> mx.array:
    if "weight_scale" in layer:
        from veystrix_render.backends.dit_h3.metal_w8a8 import w8a8_linear_m4

        return w8a8_linear_m4(x, layer["weight"], layer["weight_scale"], layer.get("bias"))
    if "scales" in layer:
        y = mx.quantized_matmul(
            x,
            layer["weight"],
            layer["scales"],
            layer["biases"],
            transpose=True,
            group_size=int(layer["group_size"]),
            bits=int(layer["bits"]),
        )
        return y + layer["bias"] if "bias" in layer else y
    return linear(x, layer["weight"], layer.get("bias"))
