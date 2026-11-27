"""Clean-room Apache 2.0 MLX implementation of the l24sq_vit pixel decoder.

This module implements a 24-layer Vision Transformer (ViT) patch decoder from
scratch in MLX/Python to reconstruct 16x16 RGB image patches from 24-dimensional
Leech-lattice codebook indices (196,560 entries). User-downloaded weights are
loaded at runtime via safetensors (skipping encoder and distillation weights).
"""

from __future__ import annotations

import io
import json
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

    n_embed: int = 196560
    embed_dim: int = 24
    patch_size: int = 16
    width: int = 1024
    layers: int = 24
    heads: int = 16
    intermediate_size: int = 2752
    dim_ffn_output: int = 3072
    vit_rope_theta: float = 10000.0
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


def _apply_2d_rope(x: mx.array, rows: int, cols: int, theta: float) -> mx.array:
    """Apply 2D axial rotary embeddings to [B, H, R*C, D] (D split half y, half x)."""
    b, h, n, d = x.shape
    half_d = d // 2
    quarter_d = half_d // 2

    inv_freq = 1.0 / (theta ** (mx.arange(0, quarter_d, dtype=mx.float32) / float(quarter_d)))
    y_pos = mx.arange(rows, dtype=mx.float32)
    x_pos = mx.arange(cols, dtype=mx.float32)

    gy = mx.broadcast_to(y_pos[:, None], (rows, cols)).reshape(-1, 1)
    gx = mx.broadcast_to(x_pos[None, :], (rows, cols)).reshape(-1, 1)

    ang_y = gy * inv_freq[None, :]
    ang_x = gx * inv_freq[None, :]

    def _rot(part: mx.array, ang: mx.array) -> mx.array:
        cos = mx.cos(ang)[None, None, :, :].astype(part.dtype)
        sin = mx.sin(ang)[None, None, :, :].astype(part.dtype)
        p0 = part[..., :quarter_d]
        p1 = part[..., quarter_d:]
        return mx.concatenate([p0 * cos - p1 * sin, p1 * cos + p0 * sin], axis=-1)

    xy = _rot(x[..., :half_d], ang_y)
    xx = _rot(x[..., half_d:], ang_x)
    return mx.concatenate([xy, xx], axis=-1)


class ViTAttention(nn.Module):
    """Multi-head self-attention with 2D axial RoPE."""

    def __init__(self, width: int, num_heads: int, rope_theta: float) -> None:
        super().__init__()
        if width % num_heads != 0:
            raise ValueError("width must be divisible by heads")
        self.num_heads = num_heads
        self.head_dim = width // num_heads
        self.scale = self.head_dim ** -0.5
        self.rope_theta = rope_theta

        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)

    def __call__(self, x: mx.array, rows: int, cols: int) -> mx.array:
        b, n, c = x.shape
        q = self.q_proj(x).reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        q = _apply_2d_rope(q, rows, cols, self.rope_theta)
        k = _apply_2d_rope(k, rows, cols, self.rope_theta)

        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        out = attn.transpose(0, 2, 1, 3).reshape(b, n, c)
        return self.out_proj(out)


class ViTSwiGLUMLP(nn.Module):
    """SwiGLU feed-forward block matching gate_proj / up_proj / down_proj."""

    def __init__(self, width: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(width, intermediate_size, bias=False)
        self.up_proj = nn.Linear(width, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, width, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class ViTBlock(nn.Module):
    """Pre-RMSNorm ViT transformer block."""

    def __init__(self, cfg: L24SqViTConfig) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.width, eps=cfg.layer_norm_eps)
        self.attn = ViTAttention(cfg.width, cfg.heads, cfg.vit_rope_theta)
        self.norm2 = nn.RMSNorm(cfg.width, eps=cfg.layer_norm_eps)
        self.mlp = ViTSwiGLUMLP(cfg.width, cfg.intermediate_size)

    def __call__(self, x: mx.array, rows: int, cols: int) -> mx.array:
        x = x + self.attn(self.norm1(x), rows, cols)
        x = x + self.mlp(self.norm2(x))
        return x


class L24SqViTDecoder(nn.Module):
    """Clean-room MLX pixel decoder mapping Leech-lattice indices to RGB images."""

    def __init__(self, cfg: L24SqViTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.codebook = nn.Embedding(cfg.n_embed, cfg.embed_dim)
        self.post_quant_embed = nn.Linear(cfg.embed_dim, cfg.width, bias=True)
        self.blocks = [ViTBlock(cfg) for _ in range(cfg.layers)]
        self.norm = nn.RMSNorm(cfg.width, eps=cfg.layer_norm_eps)
        self.ffn_proj = nn.Linear(cfg.width, cfg.dim_ffn_output, bias=True)
        self.conv_out = nn.Linear(cfg.dim_ffn_output, cfg.patch_size * cfg.patch_size * 3, bias=True)

    def forward_patches(self, indices: mx.array) -> mx.array:
        """Decode a 2D index grid [B, R, C] into an RGB float tensor [B, H, W, 3] in [0, 1]."""
        if indices.ndim == 2:
            indices = indices[None, :, :]
        b, r, c = indices.shape
        p = self.cfg.patch_size

        latents = self.codebook(indices.reshape(b, r * c))
        x = self.post_quant_embed(latents)

        for block in self.blocks:
            x = block(x, r, c)

        x = self.norm(x)
        x = nn.gelu(self.ffn_proj(x))
        patches = self.conv_out(x)  # [B, R*C, 3*P*P]
        patches = patches.reshape(b, r, c, 3, p, p).transpose(0, 1, 4, 2, 5, 3)
        img = patches.reshape(b, r * p, c * p, 3)
        return mx.clip((img + 1.0) * 0.5, 0.0, 1.0)

    def decode_to_uint8(self, grid_indices: np.ndarray) -> np.ndarray:
        """Decode a [R, C] int32 grid into a [H, W, 3] uint8 RGB array."""
        arr = mx.array(grid_indices.astype(np.int32))
        rgb = self.forward_patches(arr)[0].astype(mx.float32)
        mx.eval(rgb)
        return np.clip(np.asarray(rgb) * 255.0 + 0.5, 0, 255).astype(np.uint8)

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
            cfg_path = model_dir / "Nemotron-Labs-Image-Tokenizer" / "config.json"
        cfg = L24SqViTConfig.from_json(cfg_path) if cfg_path.exists() else L24SqViTConfig()
        decoder = cls(cfg)

        candidates = [
            model_dir / "decoder.safetensors",
            model_dir / "Nemotron-Labs-Image-Tokenizer" / "model.safetensors",
        ]
        sf_path = next((p for p in candidates if p.exists()), None)
        if sf_path is None:
            raise FileNotFoundError(f"No decoder safetensors weights found in {model_dir}")

        weights: list[tuple[str, mx.array]] = []
        with safe_open(str(sf_path), framework="numpy") as f:
            for key in f.keys():
                if key == "quantize.embedding.weight":
                    weights.append(("codebook.weight", mx.array(f.get_tensor(key)).astype(mx.bfloat16)))
                elif key.startswith("post_quant_embed."):
                    weights.append((key, mx.array(f.get_tensor(key)).astype(mx.bfloat16)))
                elif key.startswith("decoder.ffn.0."):
                    mapped = key.replace("decoder.ffn.0.", "ffn_proj.")
                    weights.append((mapped, mx.array(f.get_tensor(key)).astype(mx.bfloat16)))
                elif key.startswith("decoder.") and not key.startswith("decoder.distill_mlp."):
                    clean_key = key.removeprefix("decoder.")
                    weights.append((clean_key, mx.array(f.get_tensor(key)).astype(mx.bfloat16)))

        if weights:
            decoder.load_weights(weights, strict=True)
            mx.eval(decoder.parameters())
        return decoder
