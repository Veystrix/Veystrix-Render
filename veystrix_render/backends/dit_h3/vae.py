"""Clean-room MLX Image VAE encoder and 24-layer 2D ViT VAE decoder for H3-Image."""

from __future__ import annotations

import io
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image
from safetensors import safe_open

from veystrix_render.backends.dit_h3.config import H3VAEConfig


def _apply_2d_rope(x: mx.array, rows: int, cols: int, theta: float, dim_ratio: float) -> mx.array:
    """Apply 2D axial rotary embeddings to [B, H, R*C, D] (optional partial ratio)."""
    _, _, _, d = x.shape
    rot_d = int(d * dim_ratio)
    rot_d = (rot_d // 4) * 4
    if rot_d == 0:
        return x
    half_d = rot_d // 2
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

    r_y = _rot(x[..., :half_d], ang_y)
    r_x = _rot(x[..., half_d:rot_d], ang_x)
    if rot_d < d:
        return mx.concatenate([r_y, r_x, x[..., rot_d:]], axis=-1)
    return mx.concatenate([r_y, r_x], axis=-1)


class H3VAEBlock(nn.Module):
    """Pre-RMSNorm 2D ViT block matching vae/diffusion_pytorch_model.safetensors."""

    def __init__(self, cfg: H3VAEConfig) -> None:
        super().__init__()
        self.heads = cfg.decoder_num_attention_heads
        self.head_dim = cfg.decoder_attention_head_dim
        self.scale = self.head_dim ** -0.5
        self.rope_theta = cfg.decoder_rope_theta
        self.rope_ratio = cfg.decoder_rope_dim_ratio

        self.norm1 = nn.RMSNorm(cfg.width, eps=cfg.decoder_norm_eps)
        self.to_q = nn.Linear(cfg.width, cfg.width, bias=True)
        self.to_k = nn.Linear(cfg.width, cfg.width, bias=True)
        self.to_v = nn.Linear(cfg.width, cfg.width, bias=True)
        self.to_out = nn.Linear(cfg.width, cfg.width, bias=True)
        self.scale1 = mx.ones((cfg.width,), dtype=mx.float32)

        self.norm2 = nn.RMSNorm(cfg.width, eps=cfg.decoder_norm_eps)
        inter = cfg.width * cfg.decoder_ffn_mult
        self.ff_proj = nn.Linear(cfg.width, inter * 2, bias=True)
        self.ff_out = nn.Linear(inter, cfg.width, bias=True)
        self.scale2 = mx.ones((cfg.width,), dtype=mx.float32)

    def __call__(self, x: mx.array, rows: int, cols: int, num_reg: int) -> mx.array:
        b, n, c = x.shape
        h = self.norm1(x)
        q = self.to_q(h).reshape(b, n, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.to_k(h).reshape(b, n, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.to_v(h).reshape(b, n, self.heads, self.head_dim).transpose(0, 2, 1, 3)

        if num_reg > 0:
            q_reg, q_sp = q[:, :, :num_reg, :], q[:, :, num_reg:, :]
            k_reg, k_sp = k[:, :, :num_reg, :], k[:, :, num_reg:, :]
            q = mx.concatenate([q_reg, _apply_2d_rope(q_sp, rows, cols, self.rope_theta, self.rope_ratio)], axis=2)
            k = mx.concatenate([k_reg, _apply_2d_rope(k_sp, rows, cols, self.rope_theta, self.rope_ratio)], axis=2)
        else:
            q = _apply_2d_rope(q, rows, cols, self.rope_theta, self.rope_ratio)
            k = _apply_2d_rope(k, rows, cols, self.rope_theta, self.rope_ratio)

        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        attn_out = self.to_out(attn.transpose(0, 2, 1, 3).reshape(b, n, c))
        x = x + attn_out * self.scale1

        h2 = self.norm2(x)
        gate_up = self.ff_proj(h2)
        up, gate = mx.split(gate_up, 2, axis=-1)
        mlp_out = self.ff_out(up * nn.gelu(gate))
        return x + mlp_out * self.scale2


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
        """Encode a PIL RGB image (min 64px per side) to latent [1, H/16, W/16, C]."""
        rgb = img.convert("RGB")
        w, h = rgb.size
        target_w = max(64, (w // 32) * 32)
        target_h = max(64, (h // 32) * 32)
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
        self.proj_in = nn.Linear(cfg.latent_channels, cfg.width, bias=True)
        self.register_tokens = mx.zeros((1, cfg.decoder_num_register_tokens, cfg.width), dtype=mx.float32)
        self.blocks = [H3VAEBlock(cfg) for _ in range(cfg.decoder_num_layers)]
        self.norm_out = nn.LayerNorm(cfg.width, eps=cfg.decoder_norm_eps)
        p = cfg.spatial_downsample
        self.proj_out = nn.Linear(cfg.width, p * p * 3, bias=True)

    def decode_latents(self, latents: mx.array) -> mx.array:
        """Decode [B, H_lat, W_lat, C] into RGB float [B, H_lat*16, W_lat*16, 3] in [0, 1]."""
        b, r, c, ch = latents.shape
        p = self.cfg.spatial_downsample
        mean = mx.array(self.cfg.latents_mean, dtype=mx.float32).reshape(1, 1, 1, ch)
        std = mx.array(self.cfg.latents_std, dtype=mx.float32).reshape(1, 1, 1, ch)
        lat_normed = latents.astype(mx.float32) * std + mean

        x = self.proj_in(lat_normed.reshape(b, r * c, ch))
        reg = mx.broadcast_to(self.register_tokens, (b, self.cfg.decoder_num_register_tokens, self.cfg.width))
        x = mx.concatenate([reg, x], axis=1)

        num_reg = self.cfg.decoder_num_register_tokens
        for block in self.blocks:
            x = block(x, r, c, num_reg)

        x = self.norm_out(x[:, num_reg:, :])
        patches = self.proj_out(x).reshape(b, r, c, 3, p, p).transpose(0, 1, 4, 2, 5, 3)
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
        cfg_candidates = [model_dir / "vae" / "config.json", model_dir / "vae_config.json"]
        cfg_path = next((p for p in cfg_candidates if p.exists()), None)
        cfg = cfg or (H3VAEConfig.from_json(cfg_path) if cfg_path is not None else H3VAEConfig())
        decoder = cls(cfg)

        sf_candidates = [
            model_dir / "vae" / "diffusion_pytorch_model.safetensors",
            model_dir / "vae_decoder.safetensors",
        ]
        sf_path = next((p for p in sf_candidates if p.exists()), None)
        if sf_path is not None:
            raw = mx.load(str(sf_path))
            weights: list[tuple[str, mx.array]] = []
            for key, arr in raw.items():
                if not key.startswith("decoder.") and not key.startswith(("proj_in.", "proj_out.", "norm_out.", "register_tokens", "transformer_blocks.")):
                    continue
                k = key.removeprefix("decoder.")
                k = k.replace("transformer_blocks.", "blocks.")
                k = k.replace(".attn.to_q.", ".to_q.")
                k = k.replace(".attn.to_k.", ".to_k.")
                k = k.replace(".attn.to_v.", ".to_v.")
                k = k.replace(".attn.to_out.0.", ".to_out.")
                k = k.replace(".ff.net.0.proj.", ".ff_proj.")
                k = k.replace(".ff.net.2.", ".ff_out.")
                if arr.dtype == mx.uint16:
                    arr = mx.view(arr, mx.bfloat16)
                weights.append((k, arr.astype(mx.float32)))
            if weights:
                decoder.load_weights(weights, strict=False)
                mx.eval(decoder.parameters())
        return decoder
