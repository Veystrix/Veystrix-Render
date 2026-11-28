"""CPU MT19937 Box-Muller-16 normal sampler matching PyTorch CPU generator seed parity."""

from __future__ import annotations

import ctypes
import sys

import numpy as np

_TWO_PI = 2.0 * np.pi


class _SinCos(ctypes.Structure):
    _fields_ = [("s", ctypes.c_float), ("c", ctypes.c_float)]


if sys.platform == "darwin":
    _libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    _libm.logf.restype = ctypes.c_float
    _libm.logf.argtypes = [ctypes.c_float]
    _sincosf = _libm.__sincosf_stret
    _sincosf.restype = _SinCos
    _sincosf.argtypes = [ctypes.c_float]

    def _logf(x: np.ndarray) -> np.ndarray:
        return np.array([_libm.logf(v) for v in x.reshape(-1).tolist()], np.float32).reshape(x.shape)

    def _sincos(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pairs = [_sincosf(v) for v in x.reshape(-1).tolist()]
        s = np.array([p.s for p in pairs], np.float32).reshape(x.shape)
        c = np.array([p.c for p in pairs], np.float32).reshape(x.shape)
        return s, c
else:
    def _logf(x: np.ndarray) -> np.ndarray:
        return np.log(x.astype(np.float64)).astype(np.float32)

    def _sincos(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x64 = x.astype(np.float64)
        return np.sin(x64).astype(np.float32), np.cos(x64).astype(np.float32)


def _uniform24(rng: np.random.RandomState, n: int) -> np.ndarray:
    raw = rng.randint(0, 2**32, size=n, dtype=np.uint64).astype(np.uint32)
    return (raw & np.uint32((1 << 24) - 1)).astype(np.float32) * np.float32(1.0 / (1 << 24))


def _box_muller16(u: np.ndarray) -> np.ndarray:
    u1 = (np.float32(1.0) - u[..., :8]).astype(np.float32)
    u2 = u[..., 8:]
    radius = np.sqrt((np.float32(-2.0) * _logf(u1)).astype(np.float32)).astype(np.float32)
    theta = (_TWO_PI * u2.astype(np.float64)).astype(np.float32)
    sin, cos = _sincos(theta)
    return np.concatenate([radius * cos, radius * sin], axis=-1).astype(np.float32)


def randn(shape: tuple[int, ...], seed: int) -> np.ndarray:
    """Draw normal float32 noise matching torch.randn(shape, generator=CPU(seed))."""
    return Generator(seed).randn(shape)


class Generator:
    """Stateful CPU MT19937 generator matching torch.Generator('cpu').manual_seed(seed)."""

    def __init__(self, seed: int) -> None:
        self.rng = np.random.RandomState(int(seed) & 0xFFFFFFFF)

    def randn(self, shape: tuple[int, ...]) -> np.ndarray:
        n = int(np.prod(shape))
        if n < 16:
            return self.rng.standard_normal(shape).astype(np.float32)
        u = _uniform24(self.rng, n)
        out = np.empty(n, np.float32)
        full = (n // 16) * 16
        out[:full] = _box_muller16(u[:full].reshape(-1, 16)).reshape(-1)
        if n % 16:
            tail = _uniform24(self.rng, 16)
            out[n - 16 :] = _box_muller16(tail.reshape(1, 16)).reshape(-1)
        return out.reshape(shape)
