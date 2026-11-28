"""Qwen3-VL 27-block vision tower and DeepStack/M-RoPE edit presentation for MiniMax-H3-Image."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

from veystrix_render.backends.dit_h3.ops import BF16, F32, linear

PATCH = 16
TEMPORAL = 2
MERGE = 2
HIDDEN = 1152
HEADS = 16
DEPTH = 27
SIDE = 48
DEEPSTACK = (8, 16, 24)
EPS = 1e-6
IMAGE_PAD = 151655
VISION_START = 151652
VISION_END = 151653


def smart_resize(
    height: int,
    width: int,
    factor: int = PATCH * MERGE,
    min_pixels: int = 65536,
    max_pixels: int = 16777216,
) -> tuple[int, int]:
    """Resize bounds matching Qwen2-VL / Qwen3-VL processor."""
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def preprocess_vision_image(image_uint8: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Convert (H, W, 3) uint8 RGB to spatial-merge-block patches (N, 1536) and grid (1, gh, gw)."""
    h, w, _ = image_uint8.shape
    if smart_resize(h, w) != (h, w):
        raise ValueError(f"Vision image {w}x{h} must be a multiple of 32 within bounds")
    x = (image_uint8.astype(np.float32) * np.float32(1.0 / 255.0) - np.float32(0.5)) / np.float32(0.5)
    x = x.transpose(2, 0, 1)
    x = np.stack([x, x], axis=0)
    gh, gw = h // PATCH, w // PATCH
    x = x.reshape(1, TEMPORAL, 3, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    x = x.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return x.reshape(gh * gw, 3 * TEMPORAL * PATCH * PATCH), (1, gh, gw)


def _layer_norm(x: mx.array, w: mx.array, b: mx.array, eps: float = EPS) -> mx.array:
    xf = x.astype(F32)
    mean = mx.mean(xf, axis=-1, keepdims=True)
    var = mx.mean(mx.square(xf - mean), axis=-1, keepdims=True)
    return ((xf - mean) * mx.rsqrt(var + eps) * w.astype(F32) + b.astype(F32)).astype(x.dtype)


def _gelu_tanh(x: mx.array) -> mx.array:
    xf = x.astype(F32)
    return (0.5 * xf * (1.0 + mx.tanh(math.sqrt(2.0 / math.pi) * (xf + 0.044715 * xf**3)))).astype(x.dtype)


def _gelu_erf(x: mx.array) -> mx.array:
    xf = x.astype(F32)
    return (0.5 * xf * (1.0 + mx.erf(xf / math.sqrt(2.0)))).astype(x.dtype)


def _block_order(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    shape = (h // MERGE, MERGE, w // MERGE, MERGE)
    return (
        rows.reshape(shape).transpose(0, 2, 1, 3).reshape(-1),
        cols.reshape(shape).transpose(0, 2, 1, 3).reshape(-1),
    )


def _interp_taps(index: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    idx = index.astype(np.float32)
    src = (idx * np.float32(SIDE - 1) / np.float32(max(size - 1, 1))).astype(np.float32)
    floor = np.floor(src)
    offsets = np.arange(2)
    taps = np.clip(floor.astype(np.int64)[:, None] + offsets, 0, SIDE - 1)
    dist = np.abs(src[:, None] - floor[:, None] - offsets).astype(np.float32)
    return taps, np.clip(1.0 - dist, 0.0, None).astype(np.float32)


class Qwen3VLVisionTower:
    """27-block Qwen3-VL vision encoder producing visual tokens + 3 DeepStack feature maps."""

    def __init__(self, params: dict[str, mx.array], dtype=BF16) -> None:
        self.p = {
            k[len("model.visual.") :]: (v.astype(dtype) if v.dtype in (BF16, F32) else v)
            for k, v in params.items()
            if k.startswith("model.visual.")
        }
        self.dtype = dtype
        w = self.p["patch_embed.proj.weight"]
        self.patch_w = w.reshape(w.shape[0], -1)
        spatial = (HIDDEN // HEADS) // 2
        self.inv_freq = (
            np.float32(1.0)
            / np.power(
                np.float32(10000.0),
                np.arange(0, spatial, 2, dtype=np.float32) / np.float32(spatial),
            )
        ).astype(np.float32)

    def _pos_embed(self, h: int, w: int) -> mx.array:
        rows, cols = _block_order(h, w)
        ht, hw_ = _interp_taps(rows, h)
        wt, ww = _interp_taps(cols, w)
        idx = (ht[:, :, None] * SIDE + wt[:, None, :]).reshape(-1, 4)
        wts = (hw_[:, :, None] * ww[:, None, :]).reshape(-1, 4).astype(np.float32)
        table = self.p["pos_embed.weight"]
        gathered = mx.take(table, mx.array(idx.reshape(-1).astype(np.int32)), axis=0).reshape(-1, 4, HIDDEN)
        return (gathered.astype(F32) * mx.array(wts)[:, :, None]).sum(axis=1)

    def _rope(self, h: int, w: int) -> tuple[mx.array, mx.array]:
        rows, cols = _block_order(h, w)
        pos = np.stack([rows, cols], axis=-1).astype(np.float32)
        freqs = (pos[:, :, None] * self.inv_freq[None, None, :]).astype(np.float32)
        f = np.concatenate([freqs[:, 0], freqs[:, 1]], axis=-1)
        f = np.concatenate([f, f], axis=-1).astype(np.float64)
        return mx.array(np.cos(f).astype(np.float32)), mx.array(np.sin(f).astype(np.float32))

    def _block(self, x: mx.array, i: int, cos: mx.array, sin: mx.array) -> mx.array:
        p, pre = self.p, f"blocks.{i}"
        n = x.shape[0]
        h = _layer_norm(x, p[f"{pre}.norm1.weight"], p[f"{pre}.norm1.bias"])
        qkv = linear(h, p[f"{pre}.attn.qkv.weight"], p[f"{pre}.attn.qkv.bias"]).reshape(n, 3, HEADS, -1)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        def _rot(t: mx.array) -> mx.array:
            tf = t.astype(F32)
            half = tf.shape[-1] // 2
            rotated = mx.concatenate([-tf[..., half:], tf[..., :half]], axis=-1)
            return (tf * cos[:, None] + rotated * sin[:, None]).astype(t.dtype)

        q, k = _rot(q), _rot(k)
        o = mx.fast.scaled_dot_product_attention(
            q.transpose(1, 0, 2)[None],
            k.transpose(1, 0, 2)[None],
            v.transpose(1, 0, 2)[None],
            scale=(HIDDEN // HEADS) ** -0.5,
        )
        o = o[0].transpose(1, 0, 2).reshape(n, HIDDEN)
        x = x + linear(o, p[f"{pre}.attn.proj.weight"], p[f"{pre}.attn.proj.bias"])
        h = _layer_norm(x, p[f"{pre}.norm2.weight"], p[f"{pre}.norm2.bias"])
        h = linear(
            _gelu_tanh(linear(h, p[f"{pre}.mlp.linear_fc1.weight"], p[f"{pre}.mlp.linear_fc1.bias"])),
            p[f"{pre}.mlp.linear_fc2.weight"],
            p[f"{pre}.mlp.linear_fc2.bias"],
        )
        return x + h

    def _merger(self, x: mx.array, pre: str, postshuffle: bool) -> mx.array:
        p = self.p
        if postshuffle:
            x = _layer_norm(x.reshape(-1, HIDDEN * MERGE * MERGE), p[f"{pre}.norm.weight"], p[f"{pre}.norm.bias"])
        else:
            x = _layer_norm(x, p[f"{pre}.norm.weight"], p[f"{pre}.norm.bias"]).reshape(-1, HIDDEN * MERGE * MERGE)
        x = _gelu_erf(linear(x, p[f"{pre}.linear_fc1.weight"], p[f"{pre}.linear_fc1.bias"]))
        return linear(x, p[f"{pre}.linear_fc2.weight"], p[f"{pre}.linear_fc2.bias"])

    def __call__(self, patches: np.ndarray, grid: tuple[int, int, int]) -> tuple[mx.array, list[mx.array]]:
        _, h, w = grid
        x = linear(mx.array(patches).astype(self.dtype), self.patch_w, self.p["patch_embed.proj.bias"])
        x = x + self._pos_embed(h, w).astype(x.dtype)
        cos, sin = self._rope(h, w)
        deep: list[mx.array] = []
        for i in range(DEPTH):
            x = self._block(x, i, cos, sin)
            if i in DEEPSTACK:
                deep.append(self._merger(x, f"deepstack_merger_list.{DEEPSTACK.index(i)}", True))
            mx.eval(x)
        return self._merger(x, "merger", False), deep


def edit_positions(token_ids: list[int], grids: list[tuple[int, int, int]]) -> np.ndarray:
    """Compute (3, seq) M-RoPE positions for interleaved text and vision pad tokens."""
    is_image = np.asarray(token_ids) == IMAGE_PAD
    pos, cur, i, n = [], 0, 0, len(token_ids)
    g = iter(grids)
    while i < n:
        j = i
        while j < n and is_image[j] == is_image[i]:
            j += 1
        if not is_image[i]:
            pos.append(np.tile(np.arange(j - i) + cur, (3, 1)))
            cur += j - i
        else:
            _, gh, gw = next(g)
            lh, lw = gh // MERGE, gw // MERGE
            tt, hh, ww = np.meshgrid(np.arange(1), np.arange(lh) + cur, np.arange(lw) + cur, indexing="ij")
            block = np.stack([tt.reshape(-1) + cur, hh.reshape(-1), ww.reshape(-1)])
            if block.shape[1] != j - i:
                raise ValueError("Image token count does not match vision grid")
            pos.append(block)
            cur += max(gh, gw) // MERGE
        i = j
    return np.concatenate(pos, axis=1)
