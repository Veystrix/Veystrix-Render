"""Clean-room MLX Image VAE encoder and 24-layer 2D ViT VAE decoder for H3-Image."""

from __future__ import annotations

import io
import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image, ImageOps

from veystrix_render.backends.dit_h3.config import H3VAEConfig

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _tile_positions(size: int, tile: int = 16, overlap: int = 4) -> tuple[list[int], int]:
    """Compute latent-space tile start positions with >= overlap."""
    if size <= tile:
        return [0], size
    stride = tile - overlap
    count = math.ceil((size - overlap) / stride)
    extra = tile * count - overlap * (count - 1) - size
    gaps = [
        stride - extra // (count - 1) - (i < extra % (count - 1))
        for i in range(count - 1)
    ]
    return [0, *np.cumsum(gaps).tolist()], tile


def _rope_half(x: mx.array, angles: mx.array) -> mx.array:
    """Apply rotary embedding where angles [N, K] rotate x[..., :K] against x[..., K:2K]."""
    k = int(angles.shape[-1])
    cos = mx.cos(angles)[None, None, :, :].astype(x.dtype)
    sin = mx.sin(angles)[None, None, :, :].astype(x.dtype)
    a = x[..., :k]
    b = x[..., k : 2 * k]
    if 2 * k < int(x.shape[-1]):
        return mx.concatenate([a * cos - b * sin, a * sin + b * cos, x[..., 2 * k :]], axis=-1)
    return mx.concatenate([a * cos - b * sin, a * sin + b * cos], axis=-1)


def _build_vae_2d_angles(
    rows: int,
    cols: int,
    theta: float,
    extra_tokens: int,
    head_dim: int = 64,
    dim_ratio: float = 0.5,
) -> mx.array:
    """Build normalized [-1, 1] 2D rotary angles [rows*cols + extra_tokens, n_freqs*2]."""
    n_freqs = max(1, int(head_dim * dim_ratio) // 4)
    y = (np.arange(rows, dtype=np.float32) + 0.5) * 2.0 / float(rows) - 1.0
    x = (np.arange(cols, dtype=np.float32) + 0.5) * 2.0 / float(cols) - 1.0
    gy, gx = np.meshgrid(y, x, indexing="ij")
    pos = np.stack([gy, gx], axis=-1).reshape(-1, 2)
    if extra_tokens > 0:
        pos = np.concatenate([pos, np.zeros((extra_tokens, 2), dtype=np.float32)], axis=0)
    freqs = theta ** (-np.arange(n_freqs, dtype=np.float32) / float(n_freqs))
    ang = (2.0 * np.pi * pos[:, :, None] * freqs[None, None, :]).reshape(len(pos), -1)
    return mx.array(ang.astype(np.float32))


class H3VAEBlock(nn.Module):
    """Pre-RMSNorm 2D ViT block with QK-RMSNorm, 2D RoPE, and SwiGLU."""

    def __init__(self, cfg: H3VAEConfig) -> None:
        super().__init__()
        self.heads = cfg.decoder_num_attention_heads
        self.head_dim = cfg.decoder_attention_head_dim
        self.scale = self.head_dim ** -0.5
        self.norm_eps = cfg.decoder_norm_eps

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

    def __call__(self, x: mx.array, angles: mx.array) -> mx.array:
        b, n, c = x.shape
        h = self.norm1(x)
        q = self.to_q(h).reshape(b, n, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.to_k(h).reshape(b, n, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.to_v(h).reshape(b, n, self.heads, self.head_dim).transpose(0, 2, 1, 3)

        q = _rope_half(mx.fast.rms_norm(q, None, self.norm_eps), angles)
        k = _rope_half(mx.fast.rms_norm(k, None, self.norm_eps), angles)

        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        attn_out = self.to_out(attn.transpose(0, 2, 1, 3).reshape(b, n, c))
        x = x + attn_out * self.scale1

        h2 = self.norm2(x)
        up, gate = mx.split(self.ff_proj(h2), 2, axis=-1)
        mlp_out = self.ff_out(up * nn.silu(gate))
        return x + mlp_out * self.scale2


class H3ImageVAEEncoder:
    """Clean-room single-frame causal CNN encoder matching vae/diffusion_pytorch_model.safetensors."""

    def __init__(self, cfg: H3VAEConfig, weights: dict[str, mx.array] | None = None) -> None:
        self.cfg = cfg
        self.weights = weights or {}

    @classmethod
    def from_pretrained(cls, model_dir: Path, cfg: H3VAEConfig | None = None) -> H3ImageVAEEncoder:
        cfg_candidates = [model_dir / "vae" / "config.json", model_dir / "vae_config.json"]
        cfg_path = next((p for p in cfg_candidates if p.exists()), None)
        cfg = cfg or (H3VAEConfig.from_json(cfg_path) if cfg_path is not None else H3VAEConfig())

        sf_candidates = [
            model_dir / "vae" / "diffusion_pytorch_model.safetensors",
            model_dir / "vae_encoder.safetensors",
        ]
        sf_path = next((p for p in sf_candidates if p.exists()), None)
        weights: dict[str, mx.array] = {}
        if sf_path is not None:
            raw = mx.load(str(sf_path))
            for k, arr in raw.items():
                if k.startswith("encoder.") or k.startswith("quant_conv."):
                    if arr.dtype == mx.uint16:
                        arr = mx.view(arr, mx.bfloat16)
                    weights[k] = arr.astype(mx.float32)
        return cls(cfg, weights=weights)

    def _conv(self, x: mx.array, prefix: str, stride: int = 1, down: bool = False) -> mx.array:
        w = self.weights[f"{prefix}.weight"]
        b = self.weights[f"{prefix}.bias"]
        if w.ndim == 5:
            # 5D causal 3D conv [out, in, T, kH, kW] -> single-frame 2D conv [out, kH, kW, in]
            w = w[:, :, -1, :, :].transpose(0, 2, 3, 1)
        elif w.ndim == 4:
            w = w.transpose(0, 2, 3, 1)
        if w.shape[1] > 1:
            lo = 0 if down else 1
            for axis in (1, 2):
                ids = np.pad(np.arange(x.shape[axis]), (lo, 1), mode="reflect")
                x = mx.take(x, mx.array(ids, dtype=mx.int32), axis=axis)
        return mx.conv2d(x, w, stride=stride) + b

    def _norm_act(self, x: mx.array, prefix: str) -> mx.array:
        b, h, w_dim, c = x.shape
        xx = x.astype(mx.float32).reshape(b, h, w_dim, 32, c // 32)
        mean = xx.mean(axis=(1, 2, 4), keepdims=True)
        var = mx.mean(mx.square(xx - mean), axis=(1, 2, 4), keepdims=True)
        xx = (xx - mean) * mx.rsqrt(var + 1e-6)
        w = self.weights[f"{prefix}.weight"]
        bias = self.weights[f"{prefix}.bias"]
        y = xx.reshape(b, h, w_dim, c) * w + bias
        return y * mx.sigmoid(y)

    def _encode_tile(self, tile: mx.array) -> mx.array:
        x = self._conv(tile, "encoder.conv_in")
        for i in range(6):
            prefix = f"encoder.down_blocks.{i}"
            for j in range(2):
                p = f"{prefix}.resnets.{j}"
                h = self._conv(self._norm_act(x, f"{p}.norm1"), f"{p}.conv1")
                h = self._conv(self._norm_act(h, f"{p}.norm2"), f"{p}.conv2")
                if f"{p}.conv_shortcut.weight" in self.weights:
                    x = self._conv(x, f"{p}.conv_shortcut")
                x = x + h
            if f"{prefix}.downsamplers.0.conv.weight" in self.weights:
                x = self._conv(x, f"{prefix}.downsamplers.0.conv", stride=2, down=True)
            mx.eval(x)
        x = self._conv(self._norm_act(x, "encoder.norm_out"), "encoder.conv_out")
        return self._conv(x, "quant_conv")

    def encode_pil(self, img: Image.Image, seed: int = 42) -> mx.array:
        """Encode a PIL RGB image (min 64px per side) to normalized latent [1, H/16, W/16, C]."""
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        w, h = rgb.size
        target_w = max(64, int(round(w / 32.0)) * 32)
        target_h = max(64, int(round(h / 32.0)) * 32)
        if (target_w, target_h) != (w, h):
            rgb = rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)

        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        normed = (arr - _IMAGENET_MEAN) / _IMAGENET_STD

        if not self.weights:
            # Synthetic fallback for unit tests without real VAE encoder weights.
            lat_h = target_h // self.cfg.spatial_downsample
            lat_w = target_w // self.cfg.spatial_downsample
            return mx.zeros((1, lat_h, lat_w, self.cfg.latent_channels), dtype=mx.bfloat16)

        image = mx.array(normed, dtype=mx.float32)
        lat_h = target_h // self.cfg.spatial_downsample
        lat_w = target_w // self.cfg.spatial_downsample
        ys, th = _tile_positions(lat_h, tile=16, overlap=4)
        xs, tw = _tile_positions(lat_w, tile=16, overlap=4)

        raw: list[list[np.ndarray]] = []
        for y in ys:
            row: list[np.ndarray] = []
            for i in range(0, len(xs), 4):
                batch = mx.stack([
                    image[y * 16 : (y + th) * 16, x * 16 : (x + tw) * 16]
                    for x in xs[i : i + 4]
                ])
                out = self._encode_tile(batch)
                mx.eval(out)
                row.extend(np.asarray(out))
            raw.append(row)

        strips: list[np.ndarray] = []
        for i, y in enumerate(ys):
            tiles: list[np.ndarray] = []
            for j, x in enumerate(xs):
                tile = raw[i][j].copy()
                if i:
                    size = ys[i - 1] + th - y
                    alpha = np.arange(size, dtype=np.float32)[:, None, None] / float(size)
                    tile[:size] = (1.0 - alpha) * raw[i - 1][j][-size:] + alpha * tile[:size]
                if j:
                    size = xs[j - 1] + tw - x
                    alpha = np.arange(size, dtype=np.float32)[None, :, None] / float(size)
                    tile[:, :size] = (1.0 - alpha) * raw[i][j - 1][:, -size:] + alpha * tile[:, :size]
                h_keep = ys[i + 1] - y if i + 1 < len(ys) else th
                w_keep = xs[j + 1] - x if j + 1 < len(xs) else tw
                tiles.append(tile[:h_keep, :w_keep])
            strips.append(np.concatenate(tiles, axis=1))

        moments = np.concatenate(strips, axis=0)
        mean, logvar = np.split(moments, 2, axis=-1)
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal(mean.shape, dtype=np.float32)
        z = mean + np.exp(0.5 * np.clip(logvar, -30.0, 20.0)) * noise
        mean_stat = np.array(self.cfg.latents_mean, dtype=np.float32)
        std_stat = np.array(self.cfg.latents_std, dtype=np.float32)
        z = (z - mean_stat) / std_stat
        return mx.array(z[None, ...]).astype(mx.bfloat16)


class H3ViTVAEDecoder(nn.Module):
    """Clean-room 24-layer 2D ViT VAE decoder (16x spatial upsampling, 24 latent channels)."""

    def __init__(self, cfg: H3VAEConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.post_quant_conv_weight = mx.eye(cfg.latent_channels, dtype=mx.float32)
        self.post_quant_conv_bias = mx.zeros((cfg.latent_channels,), dtype=mx.float32)
        self.proj_in = nn.Linear(cfg.latent_channels, cfg.width, bias=True)
        self.register_tokens = mx.zeros((1, cfg.decoder_num_register_tokens, cfg.width), dtype=mx.float32)
        self.blocks = [H3VAEBlock(cfg) for _ in range(cfg.decoder_num_layers)]
        self.norm_out = nn.LayerNorm(cfg.width, eps=cfg.decoder_norm_eps)
        p = cfg.spatial_downsample
        self.proj_out = nn.Linear(cfg.width, p * p * 3, bias=True)

    def _decode_tile(self, latents: mx.array) -> mx.array:
        """Decode [B, H_lat, W_lat, C] into [B, H_lat*16, W_lat*16, 3] in ImageNet-normalized space."""
        b, r, c, ch = latents.shape
        p = self.cfg.spatial_downsample
        mean = mx.array(self.cfg.latents_mean, dtype=mx.float32).reshape(1, 1, 1, ch)
        std = mx.array(self.cfg.latents_std, dtype=mx.float32).reshape(1, 1, 1, ch)
        z = latents.astype(mx.float32) * std + mean

        z_flat = z.reshape(b, r * c, ch)
        z_flat = z_flat @ self.post_quant_conv_weight.T + self.post_quant_conv_bias
        x = self.proj_in(z_flat)

        num_reg = self.cfg.decoder_num_register_tokens
        reg = mx.broadcast_to(self.register_tokens, (b, num_reg, self.cfg.width))
        zero_tok = mx.zeros_like(x[:, :1, :])
        x = mx.concatenate([x, reg, zero_tok], axis=1)

        angles = _build_vae_2d_angles(
            r,
            c,
            self.cfg.decoder_rope_theta,
            extra_tokens=num_reg + 1,
            head_dim=self.cfg.decoder_attention_head_dim,
            dim_ratio=self.cfg.decoder_rope_dim_ratio,
        )
        for block in self.blocks:
            x = block(x, angles)
            mx.eval(x)

        x = self.norm_out(x[:, : r * c, :])
        patches = self.proj_out(x).reshape(b, r, c, 3, p, p).transpose(0, 1, 4, 2, 5, 3)
        return patches.reshape(b, r * p, c * p, 3)

    def decode_latents(self, latents: mx.array) -> mx.array:
        """Decode [B, H_lat, W_lat, C] into RGB float [B, H_lat*16, W_lat*16, 3] in [0, 1]."""
        b, r, c, _ = latents.shape
        p = self.cfg.spatial_downsample
        tile_lat = max(1, self.cfg.tile // p)
        overlap_lat = max(0, self.cfg.min_overlap // p)
        ys, th = _tile_positions(r, tile=tile_lat, overlap=overlap_lat)
        xs, tw = _tile_positions(c, tile=tile_lat, overlap=overlap_lat)

        if len(ys) == 1 and len(xs) == 1:
            img = np.asarray(self._decode_tile(latents).astype(mx.float32))
        else:
            canvas = np.zeros((b, r * p, c * p, 3), dtype=np.float32)
            for i, y in enumerate(ys):
                strip = np.zeros((b, th * p, c * p, 3), dtype=np.float32)
                for j, x in enumerate(xs):
                    tile_out = self._decode_tile(latents[:, y : y + th, x : x + tw, :])
                    mx.eval(tile_out)
                    tile = np.asarray(tile_out.astype(mx.float32)).copy()
                    if i:
                        ov = (ys[i - 1] + th - y) * p
                        alpha = (np.arange(ov, dtype=np.float32) / float(ov))[None, :, None, None]
                        old = canvas[:, y * p : y * p + ov, x * p : (x + tw) * p, :]
                        tile[:, :ov, :, :] = old + (tile[:, :ov, :, :] - old) * alpha
                    if j:
                        ov = (xs[j - 1] + tw - x) * p
                        alpha = (np.arange(ov, dtype=np.float32) / float(ov))[None, None, :, None]
                        old = strip[:, :, x * p : x * p + ov, :]
                        tile[:, :, :ov, :] = old + (tile[:, :, :ov, :] - old) * alpha
                    strip[:, :, x * p : (x + tw) * p, :] = tile
                canvas[:, y * p : (y + th) * p, :, :] = strip
            img = canvas

        rgb = img * _IMAGENET_STD[None, None, None, :] + _IMAGENET_MEAN[None, None, None, :]
        return mx.clip(mx.array(rgb, dtype=mx.float32), 0.0, 1.0)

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
                if arr.dtype == mx.uint16:
                    arr = mx.view(arr, mx.bfloat16)
                arr_f32 = arr.astype(mx.float32)
                if key == "post_quant_conv.weight":
                    decoder.post_quant_conv_weight = arr_f32.reshape(
                        cfg.latent_channels, cfg.latent_channels
                    )
                    continue
                if key == "post_quant_conv.bias":
                    decoder.post_quant_conv_bias = arr_f32
                    continue
                if not key.startswith("decoder.") and not key.startswith(
                    ("proj_in.", "proj_out.", "norm_out.", "register_tokens", "transformer_blocks.")
                ):
                    continue
                k = key.removeprefix("decoder.")
                k = k.replace("transformer_blocks.", "blocks.")
                k = k.replace(".attn.to_q.", ".to_q.")
                k = k.replace(".attn.to_k.", ".to_k.")
                k = k.replace(".attn.to_v.", ".to_v.")
                k = k.replace(".attn.to_out.0.", ".to_out.")
                k = k.replace(".ff.net.0.proj.", ".ff_proj.")
                k = k.replace(".ff.net.2.", ".ff_out.")
                weights.append((k, arr_f32))
            if weights:
                decoder.load_weights(weights, strict=False)
                mx.eval(decoder.parameters(), decoder.post_quant_conv_weight, decoder.post_quant_conv_bias)
        return decoder
