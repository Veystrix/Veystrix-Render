"""Clean-room Apache 2.0 MLX implementation of the l24sq_vit pixel decoder.

This module implements a Vision Transformer (ViT) patch decoder from scratch in
MLX/Python to reconstruct 16x16 RGB image patches from 24-dimensional
Leech-lattice codebook indices (196,560 entries). User-downloaded weights are
loaded at runtime via safetensors.
"""

from __future__ import annotations

import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image
from safetensors import safe_open


@dataclass
class L24SqViTConfig:
    """Configuration for the clean-room l24sq_vit pixel decoder."""

    codebook_size: int = 196560
    codebook_dim: int = 24
    patch_size: int = 16
    hidden_size: int = 1024
    num_hidden_layers: int = 12
    num_attention_heads: int = 16
    intermediate_size: int = 4096
    max_grid_size: int = 128
    layer_norm_eps: float = 1e-6

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> L24SqViTConfig:
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    @classmethod
    def from_json(cls, path: Path) -> L24SqViTConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if "decoder_config" in raw and isinstance(raw["decoder_config"], dict):
            raw = raw["decoder_config"]
        return cls.from_dict(raw)


class ViTAttention(nn.Module):
    """Multi-head self-attention block for patch decoding."""

    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)

    def __call__(self, x: mx.array) -> mx.array:
        b, n, c = x.shape
        q = self.q_proj(x).reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        out = attn.transpose(0, 2, 1, 3).reshape(b, n, c)
        return self.out_proj(out)


class ViTMLP(nn.Module):
    """Two-layer GELU feed-forward block."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, intermediate_size)
        self.fc2 = nn.Linear(intermediate_size, hidden_size)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(nn.gelu(self.fc1(x)))


class ViTBlock(nn.Module):
    """Pre-norm ViT transformer block."""

    def __init__(self, cfg: L24SqViTConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.attn = ViTAttention(cfg.hidden_size, cfg.num_attention_heads)
        self.norm2 = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.mlp = ViTMLP(cfg.hidden_size, cfg.intermediate_size)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


def _build_2d_sincos_pos_embed(rows: int, cols: int, dim: int) -> mx.array:
    """Generate 2D sinusoidal positional embeddings [1, rows * cols, dim]."""
    if dim % 4 != 0:
        raise ValueError("hidden_size must be divisible by 4 for 2D sincos embeddings")
    half = dim // 2
    quarter = half // 2
    omega = mx.arange(quarter, dtype=mx.float32) / float(quarter)
    omega = 1.0 / (10000.0 ** omega)

    grid_y = mx.arange(rows, dtype=mx.float32)
    grid_x = mx.arange(cols, dtype=mx.float32)
    yy = mx.broadcast_to(grid_y[:, None], (rows, cols)).reshape(-1, 1)
    xx = mx.broadcast_to(grid_x[None, :], (rows, cols)).reshape(-1, 1)

    emb_y = yy * omega[None, :]
    emb_x = xx * omega[None, :]
    pos = mx.concatenate(
        [mx.sin(emb_y), mx.cos(emb_y), mx.sin(emb_x), mx.cos(emb_x)],
        axis=-1,
    )
    return pos[None, :, :]


class L24SqViTDecoder(nn.Module):
    """Clean-room MLX pixel decoder mapping Leech-lattice indices to RGB images."""

    def __init__(self, cfg: L24SqViTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.codebook = nn.Embedding(cfg.codebook_size, cfg.codebook_dim)
        self.in_proj = nn.Linear(cfg.codebook_dim, cfg.hidden_size)
        self.blocks = [ViTBlock(cfg) for _ in range(cfg.num_hidden_layers)]
        self.norm_out = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.pixel_head = nn.Linear(cfg.hidden_size, cfg.patch_size * cfg.patch_size * 3)

    def forward_patches(self, indices: mx.array) -> mx.array:
        """Decode a 2D index grid [B, R, C] into an RGB float tensor [B, H, W, 3] in [0, 1]."""
        if indices.ndim == 2:
            indices = indices[None, :, :]
        b, r, c = indices.shape
        p = self.cfg.patch_size

        latents = self.codebook(indices.reshape(b, r * c))
        x = self.in_proj(latents)
        pos = _build_2d_sincos_pos_embed(r, c, self.cfg.hidden_size).astype(x.dtype)
        x = x + pos

        for block in self.blocks:
            x = block(x)

        x = self.norm_out(x)
        patches = self.pixel_head(x)  # [B, R*C, P*P*3]
        patches = patches.reshape(b, r, c, p, p, 3)
        img = patches.transpose(0, 1, 3, 2, 4, 5).reshape(b, r * p, c * p, 3)
        return mx.clip((img + 1.0) * 0.5, 0.0, 1.0)

    def decode_to_uint8(self, grid_indices: np.ndarray) -> np.ndarray:
        """Decode a [R, C] int32 grid into a [H, W, 3] uint8 RGB array."""
        arr = mx.array(grid_indices.astype(np.int32))
        rgb = self.forward_patches(arr)[0]
        mx.eval(rgb)
        return np.clip(np.asarray(rgb, dtype=np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)

    def decode_to_png(self, grid_indices: np.ndarray) -> bytes:
        """Decode a [R, C] int32 grid directly into PNG-encoded bytes."""
        rgb_u8 = self.decode_to_uint8(grid_indices)
        buf = io.BytesIO()
        Image.fromarray(rgb_u8, mode="RGB").save(buf, format="PNG")
        return buf.getvalue()

    def decode_partial_rows_png(
        self,
        completed_rows: list[list[int]],
        total_rows: int,
        cols: int,
    ) -> bytes:
        """Progressive top-to-bottom preview PNG for --live-preview mode."""
        p = self.cfg.patch_size
        full_h = total_rows * p
        full_w = cols * p
        canvas = np.full((full_h, full_w, 3), 18, dtype=np.uint8)
        if completed_rows:
            partial_grid = np.asarray(completed_rows, dtype=np.int32)
            decoded_top = self.decode_to_uint8(partial_grid)
            canvas[: decoded_top.shape[0], : decoded_top.shape[1], :] = decoded_top
        buf = io.BytesIO()
        Image.fromarray(canvas, mode="RGB").save(buf, format="PNG")
        return buf.getvalue()

    @classmethod
    def from_pretrained(cls, model_dir: Path) -> L24SqViTDecoder:
        """Load clean-room decoder weights from a user-downloaded checkpoint directory."""
        cfg_path = model_dir / "decoder_config.json"
        if not cfg_path.exists():
            cfg_path = model_dir / "config.json"
        cfg = L24SqViTConfig.from_json(cfg_path) if cfg_path.exists() else L24SqViTConfig()
        decoder = cls(cfg)

        safetensor_files = sorted(model_dir.glob("*decoder*.safetensors"))
        if not safetensor_files:
            safetensor_files = sorted(model_dir.glob("*.safetensors"))
        if not safetensor_files:
            raise FileNotFoundError(f"No decoder safetensors weights found in {model_dir}")

        weights: list[tuple[str, mx.array]] = []
        for sf_path in safetensor_files:
            with safe_open(str(sf_path), framework="numpy") as f:
                for key in f.keys():
                    if key.startswith(("decoder.", "vq.", "codebook", "in_proj", "blocks.", "norm_out", "pixel_head")):
                        clean_key = key.removeprefix("decoder.")
                        weights.append((clean_key, mx.array(f.get_tensor(key))))

        if weights:
            decoder.load_weights(weights, strict=False)
            mx.eval(decoder.parameters())
        return decoder
