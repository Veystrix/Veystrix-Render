"""5-second M4 GPU correctness & speed micro-benchmark for vr_w8a8_m4 v2 + FWHT-256."""

from __future__ import annotations

import time

import mlx.core as mx

from veystrix_render.backends.dit_h3.metal_w8a8 import (
    hadamard_256,
    rotate_quantize_activations,
    w8a8_linear_m4,
    w8a8_matmul_prequant,
)
from veystrix_render.backends.dit_h3.quantize import _convrot_quantize_weight

SHAPES = [
    ("DiT 1024px QKV", 1040, 5376, 21504),
    ("DiT 1024px FFN Up", 1040, 5376, 28672),
    ("DiT 1024px FFN Dn", 1040, 14336, 5376),
    ("DiT 2048px Q/K/V", 4112, 5376, 7168),
    ("TE  32tok GateUp", 32, 5120, 51200),
]


def _bench(fn, warmup: int = 2, iters: int = 8) -> float:
    for _ in range(warmup):
        y = fn()
        mx.eval(y)
    t0 = time.perf_counter()
    for _ in range(iters):
        y = fn()
        mx.eval(y)
    return (time.perf_counter() - t0) * 1000.0 / iters


def main() -> None:
    h256 = hadamard_256()
    mx.eval(h256)
    print(f"Device: {mx.default_device()} | MLX {mx.__version__} | Sylvester FWHT-256 + GEMM v2\n")
    print(
        f"{'Layer':<18} {'RelErr':>7} {'BF16':>8} {'FWHT':>7} "
        f"{'W8(64,32)':>10} {'W8(32,64)':>10} {'W8(64,64)':>10} {'MLX-Q8':>8}"
    )
    print("-" * 86)

    for label, m, k, n in SHAPES:
        mx.random.seed(42)
        x = (mx.random.normal((m, k)) * 0.5).astype(mx.bfloat16)
        w = (mx.random.normal((n, k)) * 0.02).astype(mx.bfloat16)
        wq, ws = _convrot_quantize_weight(w, h256)
        qw, qsc, qbi = mx.quantize(w, group_size=64, bits=8)
        mx.eval(x, w, wq, ws, qw, qsc, qbi)

        ref = x.astype(mx.float32) @ w.astype(mx.float32).T
        out = w8a8_linear_m4(x, wq, ws)
        mx.eval(ref, out)
        rel_err = float(mx.linalg.norm(ref - out.astype(mx.float32)) / mx.linalg.norm(ref))

        t_bf16 = _bench(lambda: x @ w.T)
        t_fwht = _bench(lambda: rotate_quantize_activations(x)[0])
        t_64_32 = _bench(lambda: w8a8_linear_m4(x, wq, ws, bm_override=64, bk_override=32))
        t_32_64 = _bench(lambda: w8a8_linear_m4(x, wq, ws, bm_override=32, bk_override=64))
        t_64_64 = _bench(lambda: w8a8_linear_m4(x, wq, ws, bm_override=64, bk_override=64))
        t_q8 = _bench(lambda: mx.quantized_matmul(x, qw, qsc, qbi, transpose=True, group_size=64, bits=8))

        print(
            f"{label:<18} {rel_err:>7.4f} {t_bf16:>7.2f}ms {t_fwht:>6.2f}ms "
            f"{t_64_32:>9.2f}ms {t_32_64:>9.2f}ms {t_64_64:>9.2f}ms {t_q8:>7.2f}ms"
        )


if __name__ == "__main__":
    main()
