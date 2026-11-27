"""Clean-room MLX Image VAE CNN encoder and 24-layer 2D ViT VAE decoder for H3-Image."""

from __future__ import annotations

import io
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image
from safetensors import safe_open

from veystrix_render.backends.dit_h3.config import H3VAEConfig


def _apply_2d_rope(x: mx.array, rows: int, cols: int, theta: float) -> mx.array:
    """Apply 2D axial rotary embeddings to [B, H, R*C, D]."""
    _, _, _, d = x.shape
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

    return mx.concatenate([_rot(x[..., :half_d], ang_y), _rot(x[..., half_d:], ang_x)], axis=-1)


class H3VAEBlock(nn.Module):
    """Pre-RMSNorm 2D ViT block for the H3 VAE decoder."""

    def __init__(self, cfg: H3VAEConfig) -> None:
        super().__init__()
        self.heads = cfg.heads
        self.head_dim = cfg.width // cfg.heads
        self.scale = self.head_dim ** -0.5
        self.rope_theta = cfg.rope_theta

        self.norm1 = nn.RMSNorm(cfg.width, eps=cfg.norm_eps)
        self.q_proj = nn.Linear(cfg.width, cfg.width, bias=False)
        self.k_proj = nn.Linear(cfg.width, cfg.width, bias=False)
        self.v_proj = nn.Linear(cfg.width, cfg.width, bias=False)
        self.out_proj = nn.Linear(cfg.width, cfg.width, bias=False)

        self.norm2 = nn.RMSNorm(cfg.width, eps=cfg.norm_eps)
        inter = cfg.width * cfg.mlp_ratio
        self.fc1 = nn.Linear(cfg.width, inter, bias=False)
        self.fc2 = nn.Linear(inter, cfg.width, bias=False)

    def __call__(self, x: mx.array, rows: int, cols: int) -> mx.array:
        b, n, c = x.shape
        h = self.norm1(x)
        q = _apply_2d_rope(
            self.q_proj(h).reshape(b, n, self.heads, self.head_dim).transpose(0, 2, 1, 3),
            rows,
            cols,
            self.rope_theta,
        )
        k = _apply_2d_rope(
            self.k_proj(h).reshape(b, n, self.heads, self.head_dim).transpose(0, 2, 1, 3),
            rows,
            cols,
            self.rope_theta,
        )
        v = self.v_proj(h).reshape(b, n, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        x = x + self.out_proj(attn.transpose(0, 2, 1, 3).reshape(b, n, c))
        x = x + self.fc2(nn.gelu(self.fc1(self.norm2(x))))
        return x


class H3ImageVAEEncoder(nn.Module):
    """Clean-room CNN encoder for Stage 1 reference-image encoding (16x downsample)."""

    def __init__(self, cfg: H3VAEConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.stem = nn.Conv2d(3, 64, kernel_size=4, stride=4, padding=0)
        self.down1 = nn.Conv2d(64, 128, kernel_size=2, stride=2, padding=0)
        self.down2 = nn.Conv2d(128, 256, kernel_size=2, stride=2, padding=0)
        self.proj = nn.Conv2d(256, cfg.latent_channels, kernel_size=1, stride=1, padding=0)

    def encode_pil(self, img: Image.Image) -> mx.array:
        """Encode a PIL RGB image to latent [1, H/16, W/16, C] in bfloat16."""
        rgb = img.convert("RGB")
        w, h = rgb.size
        target_w = max(32, (w // 32) * 32)
        target_h = max(32, (h // 32) * 32)
        if (target_w, target_h) != (w, h):
            rgb = rgb.resize((target_w, target_h), Image.Resampling.BICUBIC)
        arr = (np.asarray(rgb, dtype=np.float32) / 127.5) - 1.0
        x = mx.array(arr[None, ...]).astype(mx.bfloat16)
        x = nn.silu(self.stem(x))
        x = nn.silu(self.down1(x))
        x = nn.silu(self.down2(x))
        latents = self.proj(x)
        mx.eval(latents)
        return latents


class H3ViTVAEDecoder(nn.Module):
    """Clean-room 24-layer 2D ViT VAE decoder (16x spatial upsampling, 24 latent channels)."""

    def __init__(self, cfg: H3VAEConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.in_proj = nn.Linear(cfg.latent_channels, cfg.width, bias=True)
        self.blocks = [H3VAEBlock(cfg) for _ in range(cfg.layers)]
        self.norm_out = nn.RMSNorm(cfg.width, eps=cfg.norm_eps)
        p = cfg.spatial_downsample
        self.pixel_head = nn.Linear(cfg.width, p * p * 3, bias=True)

    def decode_latents(self, latents: mx.array) -> mx.array:
        """Decode [B, H_lat, W_lat, C] into RGB float [B, H_lat*16, W_lat*16, 3] in [0, 1]."""
        b, r, c, ch = latents.shape
        p = self.cfg.spatial_downsample
        x = self.in_proj(latents.reshape(b, r * c, ch))
        for block in self.blocks:
            x = block(x, r, c)
        x = self.norm_out(x)
        patches = self.pixel_head(x).reshape(b, r, c, p, p, 3).transpose(0, 1, 3, 2, 4, 5)
        img = patches.reshape(b, r * p, c * p, 3)
        return mx.clip((img + 1.0) * 0.5, 0.0, 1.0)

    def decode_to_png(self, latents: mx.array) -> bytes:
        """Decode latents [1, H_lat, W_lat, C] directly into PNG-encoded bytes."""
        rgb = self.decode_latents(latents)[0].astype(mx.float32)
        mx.eval(rgb)
        u8 = np.clip(np.asarray(rgb) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(u8, mode="RGB").save(buf, format="PNG")
        return buf.getvalue()

    @classmethod
    def from_pretrained(cls, model_dir: Path, cfg: H3VAEConfig | None = None) -> H3ViTVAEDecoder:
        cfg = cfg or (
            H3VAEConfig.from_json(model_dir / "vae_config.json")
            if (model_dir / "vae_config.json").exists()
            else H3VAEConfig()
        )
        decoder = cls(cfg)
        sf_path = model_dir / "vae_decoder.safetensors"
        if sf_path.exists():
            weights: list[tuple[str, mx.array]] = []
            with safe_open(str(sf_path), framework="numpy") as f:
                for key in f.keys():
                    arr = mx.array(f.get_tensor(key))
                    if arr.dtype == mx.uint16:
                        arr = mx.view(arr, mx.bfloat16)
                    weights.append((key, arr.astype(mx.bfloat16)))
            if weights:
                decoder.load_weights(weights, strict=False)
                mx.eval(decoder.parameters())
        return decoder
