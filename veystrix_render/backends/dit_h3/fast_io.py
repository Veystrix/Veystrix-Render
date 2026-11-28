"""Zero-copy page-aligned safetensors background prefetcher for Apple Silicon SSD streaming."""

from __future__ import annotations

import fcntl
import json
import os
import struct
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

_F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48)
_F_RDAHEAD = getattr(fcntl, "F_RDAHEAD", 45)

_NP_DTYPES: dict[str, str] = {
    "I8": "i1",
    "U8": "u1",
    "F16": "<f2",
    "BF16": "<u2",
    "F32": "<f4",
    "I32": "<i4",
    "I64": "<i8",
    "U32": "<u4",
}
_PAGE = os.sysconf("SC_PAGESIZE") if hasattr(os, "sysconf") else 16384
_CHUNK = 8 * 1024 * 1024  # 8 MiB aligned preadv chunks


def _read_page_aligned(fd: int, length: int, offset: int) -> np.ndarray:
    """Read `length` bytes at `offset` into a page-aligned numpy buffer for zero-copy mx.from_dlpack."""
    if length <= 0:
        return np.empty(0, dtype=np.uint8)
    skip = offset % _PAGE
    aligned_len = ((skip + length + _PAGE - 1) // _PAGE) * _PAGE
    alloc = np.empty(aligned_len + _PAGE - 1, dtype=np.uint8)
    start = (-alloc.ctypes.data) % _PAGE
    buf = alloc[start : start + aligned_len]
    done = 0
    if hasattr(os, "preadv"):
        while done < skip + length:
            end = min(done + _CHUNK, aligned_len)
            got = os.preadv(fd, [buf[done:end]], offset - skip + done)
            if not got:
                raise EOFError("Unexpected EOF reading safetensors shard")
            done += got
    else:
        raw = os.pread(fd, length, offset)
        buf[skip : skip + len(raw)] = np.frombuffer(raw, dtype=np.uint8)
    return buf[skip : skip + length]


def _read_safetensors_raw(path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Read all tensors from a safetensors file on a worker thread (zero MLX calls, F_NOCACHE)."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        hdr_len_bytes = os.pread(fd, 8, 0)
        (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
        header = json.loads(os.pread(fd, hdr_len, 8))
        data_start = 8 + hdr_len

        # Bypass macOS page cache for large streamed shards so 16 GB unified RAM never swaps
        try:
            fcntl.fcntl(fd, _F_NOCACHE, 1)
            fcntl.fcntl(fd, _F_RDAHEAD, 0)
        except OSError:
            pass

        # Read the entire tensor payload in one sequential page-aligned pass (maximizes NVMe throughput)
        max_end = 0
        for k, spec in header.items():
            if k == "__metadata__":
                continue
            end = int(spec["data_offsets"][1])
            if end > max_end:
                max_end = end

        payload = _read_page_aligned(fd, max_end, data_start)
        views: dict[str, np.ndarray] = {}
        for k, spec in header.items():
            if k == "__metadata__":
                continue
            a, b = int(spec["data_offsets"][0]), int(spec["data_offsets"][1])
            dt = _NP_DTYPES.get(spec["dtype"])
            if dt is None:
                continue
            views[k] = payload[a:b].view(dt).reshape(spec["shape"])
        return header, views
    finally:
        os.close(fd)


def _views_to_mlx(header: dict[str, Any], views: dict[str, np.ndarray]) -> dict[str, mx.array]:
    """Convert pre-read page-aligned numpy views to MLX arrays on the main thread (zero-copy dlpack)."""
    out: dict[str, mx.array] = {}
    for k, arr in views.items():
        dtype_name = header[k]["dtype"]
        t = mx.from_dlpack(arr) if hasattr(mx, "from_dlpack") else mx.array(arr)
        if dtype_name == "BF16":
            t = mx.view(t, mx.bfloat16)
        out[k] = t
    return out


def read_safetensors_rows(path: Path, key: str, row_indices: list[int]) -> mx.array:
    """Read ONLY specific rows of a 2D embedding table via os.pread (20 KB instead of 1.55 GB!)."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        (hdr_len,) = struct.unpack("<Q", os.pread(fd, 8, 0))
        header = json.loads(os.pread(fd, hdr_len, 8))
        if key not in header:
            key = next(k for k in header if k != "__metadata__")
        spec = header[key]
        a, b = int(spec["data_offsets"][0]), int(spec["data_offsets"][1])
        shape = spec["shape"]
        dt = _NP_DTYPES[spec["dtype"]]
        row_bytes = (b - a) // int(shape[0])
        data_start = 8 + hdr_len + a
        rows_np = np.empty((len(row_indices), *shape[1:]), dtype=dt)
        for idx, r in enumerate(row_indices):
            raw = os.pread(fd, row_bytes, data_start + int(r) * row_bytes)
            rows_np[idx] = np.frombuffer(raw, dtype=dt).reshape(shape[1:])
        t = mx.array(rows_np)
        if spec["dtype"] == "BF16":
            t = mx.view(t, mx.bfloat16)
        return t
    finally:
        os.close(fd)


class SafetensorsPrefetcher:
    """Single-worker background SSD prefetcher (raw OS I/O on worker, zero-copy dlpack on main thread)."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = bool(enabled)
        self._pool = ThreadPoolExecutor(max_workers=1) if self.enabled else None
        self._pending: dict[Path, Future[tuple[dict[str, Any], dict[str, np.ndarray]]]] = {}

    def prefetch(self, path: Path) -> None:
        if not self.enabled or self._pool is None or not path.exists():
            return
        if path not in self._pending:
            self._pending[path] = self._pool.submit(_read_safetensors_raw, path)

    def acquire(self, path: Path) -> dict[str, mx.array]:
        fut = self._pending.pop(path, None)
        if fut is not None:
            header, views = fut.result()
            return _views_to_mlx(header, views)
        header, views = _read_safetensors_raw(path)
        return _views_to_mlx(header, views)

    def close(self) -> None:
        for fut in self._pending.values():
            fut.cancel()
        self._pending.clear()
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
