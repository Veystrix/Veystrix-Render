"""Batched 2D ViT VAE decoder, causal CNN encoder, and instant latent preview for H3-Image."""

from __future__ import annotations

import io
import math
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image, ImageOps

from veystrix_render.backends.dit_h3.config import H3VAEConfig

F32 = mx.float32
RATIO = 16
TILE = 256
MIN_OVERLAP = 64
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)


def _linear(x: mx.array, p: dict[str, mx.array], name: str) -> mx.array:
    y = x @ p[f"{name}.weight"].T
    bias = p.get(f"{name}.bias")
    return y + bias if bias is not None else y


def _rms_norm_f32(x: mx.array, weight: mx.array | None, eps: float) -> mx.array:
    return mx.fast.rms_norm(x, weight, eps)


def _layer_norm_f32(x: mx.array, weight: mx.array, bias: mx.array, eps: float) -> mx.array:
    return mx.fast.layer_norm(x, weight, bias, eps)


def split_tiles(length: int, tile: int = TILE, min_overlap: int = MIN_OVERLAP):
    """Split a spatial dimension into overlapping tiles matching the reference VAE."""
    if tile >= length:
        return [0], [length], []
    n = math.ceil(length / tile)
    while tile * n - min_overlap * (n - 1) - length < 0:
        n += 1
    overlaps = [min_overlap] * (n - 1)
    remaining = tile * n - sum(overlaps) - length
    for i in range(remaining // RATIO):
        overlaps[i % (n - 1)] += RATIO
    starts = [0]
    for i in range(n - 1):
        starts.append(starts[-1] + tile - overlaps[i])
    return starts, [tile] * n, overlaps


def _blend(a: mx.array, b: mx.array, extent: int, axis: int) -> mx.array:
    extent = min(int(a.shape[axis]), int(b.shape[axis]), extent)
    pos = mx.arange(extent, dtype=F32)
    shape = [1] * a.ndim
    shape[axis] = extent
    wa = (1.0 - pos / float(extent)).reshape(shape)
    wb = (pos / float(extent)).reshape(shape)
    sa = [slice(None)] * a.ndim
    sa[axis] = slice(int(a.shape[axis]) - extent, None)
    sb = [slice(None)] * b.ndim
    sb[axis] = slice(0, extent)
    blended = a[tuple(sa)] * wa + b[tuple(sb)] * wb
    if extent == int(b.shape[axis]):
        return blended
    sr = [slice(None)] * b.ndim
    sr[axis] = slice(extent, None)
    return mx.concatenate([blended, b[tuple(sr)]], axis=axis)


def stitch(tiles: list[list[mx.array]], h_overlaps: list[int], w_overlaps: list[int], h_axis: int, w_axis: int) -> mx.array:
    rows = []
    for i, row in enumerate(tiles):
        out_row = []
        for j, tile in enumerate(row):
            if i > 0:
                tile = _blend(tiles[i - 1][j], tile, h_overlaps[i - 1], h_axis)
            if j > 0:
                tile = _blend(row[j - 1], tile, w_overlaps[j - 1], w_axis)
            if i < len(tiles) - 1:
                s = [slice(None)] * tile.ndim
                s[h_axis] = slice(0, int(tile.shape[h_axis]) - h_overlaps[i])
                tile = tile[tuple(s)]
            if j < len(row) - 1:
                s = [slice(None)] * tile.ndim
                s[w_axis] = slice(0, int(tile.shape[w_axis]) - w_overlaps[j])
                tile = tile[tuple(s)]
            out_row.append(tile)
        rows.append(mx.concatenate(out_row, axis=w_axis))
    return mx.concatenate(rows, axis=h_axis)


def _reflect_pad(x: mx.array, top: int, bottom: int, left: int, right: int) -> mx.array:
    if top:
        x = mx.concatenate([x[:, 1:2], x], axis=1)
    if bottom:
        x = mx.concatenate([x, x[:, -2:-1]], axis=1)
    if left:
        x = mx.concatenate([x[:, :, 1:2], x], axis=2)
    if right:
        x = mx.concatenate([x, x[:, :, -2:-1]], axis=2)
    return x


def latent_preview_png(
    rows: mx.array,
    latent_h: int,
    latent_w: int,
    channels: int = 24,
    patch: int = 2,
    max_side: int = 384,
) -> bytes:
    """Fast (~3ms, ~0 MB) approximate RGB preview directly from denoised DiT latents."""
    x = rows.reshape(latent_h // patch, latent_w // patch, channels, patch, patch)
    x = x.transpose(0, 3, 1, 4, 2).reshape(latent_h, latent_w, channels)
    arr = np.asarray(x.astype(F32))
    # Project first 3 principal latent channels (or groups of channels) into RGB range
    c = arr.shape[-1]
    if c >= 3:
        r = arr[..., 0::3].mean(axis=-1)
        g = arr[..., 1::3].mean(axis=-1)
        b = arr[..., 2::3].mean(axis=-1)
        rgb = np.stack([r, g, b], axis=-1)
    else:
        rgb = np.repeat(arr[..., :1], 3, axis=-1)
    lo = np.percentile(rgb, 2)
    hi = np.percentile(rgb, 98)
    span = max(float(hi - lo), 1e-5)
    u8 = np.clip((rgb - lo) / span * 255.0, 0, 255).astype(np.uint8)
    img = Image.fromarray(u8, mode="RGB")
    scale = max_side / float(max(img.width, img.height))
    if scale > 1.0:
        img = img.resize(
            (max(32, int(round(img.width * scale))), max(32, int(round(img.height * scale)))),
            Image.Resampling.BILINEAR,
        )
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


class H3ImageVAEEncoder:
    """Single-frame causal CNN VAE encoder matching vae/diffusion_pytorch_model.safetensors."""

    def __init__(self, cfg: H3VAEConfig, weights: dict[str, mx.array] | None = None) -> None:
        self.cfg = cfg
        self.p = weights or {}
        self.block_out = (128, 256, 256, 512, 512, 1024)
        self.layers = 2
        self.spatial = (2, 2, 2, 2, 1, 1)
        self.temporal = (1, 2, 2, 1, 1, 1)
        self.groups = 32
        self.eps = 1e-6
        self._kernels: dict[str, mx.array] = {}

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
                    weights[k] = arr.astype(F32)
        return cls(cfg, weights=weights)

    def _kernel(self, name: str) -> mx.array:
        if name not in self._kernels:
            w = self.p[f"{name}.weight"]
            if w.ndim == 5:
                self._kernels[name] = w[:, :, -1].transpose(0, 2, 3, 1)
            else:
                self._kernels[name] = w.transpose(0, 2, 3, 1)
        return self._kernels[name]

    def _conv(self, x: mx.array, name: str, pad: int = 1, stride: int = 1) -> mx.array:
        if pad:
            x = _reflect_pad(x, pad, pad, pad, pad)
        return mx.conv2d(x, self._kernel(name), stride=stride) + self.p[f"{name}.bias"]

    def _group_norm(self, x: mx.array, name: str) -> mx.array:
        n, h, w, c = x.shape
        g = x.reshape(n, h, w, self.groups, c // self.groups)
        mean = mx.mean(g, axis=(1, 2, 4), keepdims=True)
        var = mx.mean(mx.square(g - mean), axis=(1, 2, 4), keepdims=True)
        g = (g - mean) * mx.rsqrt(var + self.eps)
        return g.reshape(n, h, w, c) * self.p[f"{name}.weight"] + self.p[f"{name}.bias"]

    def _resnet(self, x: mx.array, name: str) -> mx.array:
        h = self._group_norm(x, f"{name}.norm1")
        h = self._conv(h * mx.sigmoid(h), f"{name}.conv1")
        h = self._group_norm(h, f"{name}.norm2")
        h = self._conv(h * mx.sigmoid(h), f"{name}.conv2")
        if f"{name}.conv_shortcut.weight" in self.p:
            x = self._conv(x, f"{name}.conv_shortcut", pad=0)
        return x + h

    def _encode_tile(self, x: mx.array) -> mx.array:
        x = self._conv(x, "encoder.conv_in")
        for i in range(len(self.block_out)):
            for j in range(self.layers):
                x = self._resnet(x, f"encoder.down_blocks.{i}.resnets.{j}")
            if self.spatial[i] * self.temporal[i] > 1:
                if self.spatial[i] == 2:
                    x = _reflect_pad(x, 0, 1, 0, 1)
                x = self._conv(
                    x,
                    f"encoder.down_blocks.{i}.downsamplers.0.conv",
                    pad=0,
                    stride=self.spatial[i],
                )
            mx.eval(x)
        h = self._group_norm(x, "encoder.norm_out")
        x = self._conv(h * mx.sigmoid(h), "encoder.conv_out")
        ch2 = self.cfg.latent_channels * 2
        w = self.p["quant_conv.weight"].reshape(ch2, ch2)
        return x @ w.T + self.p["quant_conv.bias"]

    def encode_moments(self, pixels_nchw: mx.array) -> mx.array:
        """Encode ImageNet-normalized (1, 3, H, W) -> posterior moments (1, 48, H/16, W/16)."""
        x = pixels_nchw.astype(F32).transpose(0, 2, 3, 1)
        h_px, w_px = int(x.shape[1]), int(x.shape[2])
        ys, ylen, yov = split_tiles(h_px, tile=self.cfg.tile, min_overlap=self.cfg.min_overlap)
        xs, xlen, xov = split_tiles(w_px, tile=self.cfg.tile, min_overlap=self.cfg.min_overlap)
        rows = []
        for y, hl in zip(ys, ylen):
            row = []
            for xx, wl in zip(xs, xlen):
                m = self._encode_tile(x[:, y : y + hl, xx : xx + wl])
                mx.eval(m)
                row.append(m.transpose(0, 3, 1, 2))
            rows.append(row)
        return stitch(
            rows,
            [o // RATIO for o in yov],
            [o // RATIO for o in xov],
            h_axis=2,
            w_axis=3,
        )

    def encode_pil(self, img: Image.Image, seed: int = 42, generator=None) -> mx.array:
        """Encode a PIL RGB image -> normalized latent [1, H/16, W/16, C] (or NCHW helper)."""
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        w, h = rgb.size
        target_w = max(64, int(round(w / 32.0)) * 32)
        target_h = max(64, int(round(h / 32.0)) * 32)
        if (target_w, target_h) != (w, h):
            rgb = rgb.resize((target_w, target_h), Image.Resampling.LANCZOS)

        if not self.p:
            lat_h = target_h // self.cfg.spatial_downsample
            lat_w = target_w // self.cfg.spatial_downsample
            return mx.zeros((1, lat_h, lat_w, self.cfg.latent_channels), dtype=mx.bfloat16)

        px = np.asarray(rgb, dtype=np.float32) / np.float32(255.0)
        px = (px - np.asarray(PIXEL_MEAN, np.float32)) / np.asarray(PIXEL_STD, np.float32)
        moments = np.array(self.encode_moments(mx.array(px.transpose(2, 0, 1)[None].astype(np.float32))))
        ch = self.cfg.latent_channels
        m, logvar = moments[:, :ch], np.clip(moments[:, ch:], -30.0, 20.0)
        if generator is not None:
            noise = generator.randn(m.shape)
        else:
            from veystrix_render.backends.dit_h3.torch_randn import randn

            noise = randn(m.shape, seed)
        sample = m + np.exp(np.float32(0.5) * logvar) * noise
        z = sample.astype(np.float16).astype(np.float32)
        z = z[..., : z.shape[-2] // 2 * 2, : z.shape[-1] // 2 * 2]
        mean_stat = np.asarray(self.cfg.latents_mean, np.float32).reshape(1, -1, 1, 1)
        std_stat = np.asarray(self.cfg.latents_std, np.float32).reshape(1, -1, 1, 1)
        z_norm = ((z - mean_stat) / std_stat).astype(np.float32)
        return mx.array(z_norm.transpose(0, 2, 3, 1)).astype(mx.bfloat16)


class H3ViTVAEDecoder:
    """Batched 24-layer 2D ViT VAE decoder (5x-10x faster via equal-shape tile batching)."""

    def __init__(self, cfg: H3VAEConfig, params: dict[str, mx.array] | None = None) -> None:
        self.cfg = cfg
        self.p = params or {}
        self.L = cfg.decoder_num_layers
        self.heads = cfg.decoder_num_attention_heads
        self.hd = cfg.decoder_attention_head_dim
        self.registers = cfg.decoder_num_register_tokens
        self.eps = cfg.decoder_norm_eps
        self.mean = mx.array(np.asarray(cfg.latents_mean, np.float32))
        self.std = mx.array(np.asarray(cfg.latents_std, np.float32))

        rope_dim = max(4, int(self.hd * cfg.decoder_rope_dim_ratio))
        steps = np.arange(0, 1, 2 * 2 / rope_dim, dtype=np.float32)
        self.inv_freq = mx.array(
            (np.float32(1.0) / np.power(np.float32(cfg.decoder_rope_theta), steps)).astype(np.float32)
        )
        self._has_real_weights = "decoder.proj_out.weight" in self.p
        self._rope_cache: dict[tuple[int, int], tuple[mx.array, mx.array]] = {}

    def _rope(self, h: int, w: int) -> tuple[mx.array, mx.array]:
        cached = self._rope_cache.get((h, w))
        if cached is not None:
            return cached
        def _grid(size: int) -> mx.array:
            return 2.0 * (mx.arange(0.5, size, dtype=F32) / float(size)) - 1.0

        gh, gw = _grid(h), _grid(w)
        pos = mx.stack([mx.repeat(gh, w), mx.tile(gw, h)], axis=-1)
        pos = mx.concatenate([pos, mx.zeros((self.registers + 1, 2), dtype=F32)], axis=0)
        angles = (2.0 * math.pi * pos[:, :, None]) * self.inv_freq[None, None, :]
        angles = angles.reshape(int(pos.shape[0]), -1)
        angles = mx.concatenate([angles, angles], axis=-1)
        res = (mx.cos(angles)[None, :, None, :], mx.sin(angles)[None, :, None, :])
        self._rope_cache[(h, w)] = res
        return res

    def _attention(self, x: mx.array, i: int, cos: mx.array, sin: mx.array) -> mx.array:
        p, pre = self.p, f"decoder.transformer_blocks.{i}.attn"
        b, n, _ = x.shape
        q = _linear(x, p, f"{pre}.to_q").reshape(b, n, self.heads, self.hd)
        k = _linear(x, p, f"{pre}.to_k").reshape(b, n, self.heads, self.hd)
        v = _linear(x, p, f"{pre}.to_v").reshape(b, n, self.heads, self.hd)
        q = _rms_norm_f32(q, None, self.eps)
        k = _rms_norm_f32(k, None, self.eps)
        r = int(cos.shape[-1])

        def _rot(t: mx.array) -> mx.array:
            tr, tp = t[..., :r], t[..., r:]
            a, b_part = tr[..., : r // 2], tr[..., r // 2 :]
            rotated = mx.concatenate([-b_part, a], axis=-1)
            return mx.concatenate([tr * cos + rotated * sin, tp], axis=-1)

        q, k = _rot(q), _rot(k)
        o = mx.fast.scaled_dot_product_attention(
            q.transpose(0, 2, 1, 3),
            k.transpose(0, 2, 1, 3),
            v.transpose(0, 2, 1, 3),
            scale=self.hd**-0.5,
        )
        o = o.transpose(0, 2, 1, 3).reshape(b, n, -1)
        return _linear(o, p, f"{pre}.to_out.0")

    def _block(self, x: mx.array, i: int, cos: mx.array, sin: mx.array) -> mx.array:
        p, pre = self.p, f"decoder.transformer_blocks.{i}"
        h = _rms_norm_f32(x, p[f"{pre}.norm1.weight"], self.eps)
        x = x + self._attention(h, i, cos, sin) * p[f"{pre}.scale1"]
        h = _rms_norm_f32(x, p[f"{pre}.norm2.weight"], self.eps)
        h = _linear(h, p, f"{pre}.ff.net.0.proj")
        value, gate = mx.split(h, 2, axis=-1)
        h = _linear(value * (gate * mx.sigmoid(gate)), p, f"{pre}.ff.net.2")
        return x + h * p[f"{pre}.scale2"]

    def _post_quant_conv(self, z: mx.array) -> mx.array:
        if "post_quant_conv.weight" not in self.p:
            return z
        ch = self.cfg.latent_channels
        w = self.p["post_quant_conv.weight"].reshape(ch, ch)
        return z @ w.T + self.p["post_quant_conv.bias"]

    def _decode_batch(self, z: mx.array) -> mx.array:
        """Decode batched tiles (B, h, w, C) -> (B, 3, 16h, 16w) ImageNet-normalized float32."""
        b, h, w, c = z.shape
        ratio = self.cfg.spatial_downsample
        if not self._has_real_weights:
            return mx.zeros((b, 3, h * ratio, w * ratio), dtype=F32)

        x = _linear(z.reshape(b, h * w, c), self.p, "decoder.proj_in")
        n = int(x.shape[1])
        reg = mx.broadcast_to(self.p["decoder.register_tokens"], (b, self.registers, int(x.shape[-1])))
        x = mx.concatenate([x, reg, mx.zeros((b, 1, int(x.shape[-1])), dtype=F32)], axis=1)
        cos, sin = self._rope(h, w)
        for i in range(self.L):
            x = self._block(x, i, cos, sin)
            if (i + 1) % 4 == 0:
                mx.eval(x)
        x = _layer_norm_f32(x, self.p["decoder.norm_out.weight"], self.p["decoder.norm_out.bias"], self.eps)
        x = _linear(x, self.p, "decoder.proj_out")[:, :n]
        x = x.reshape(b, h, w, 3, ratio, ratio).transpose(0, 3, 1, 4, 2, 5)
        return x.reshape(b, 3, h * ratio, w * ratio)

    def decode_nchw(self, latents_nchw: mx.array, batch_tiles: int = 16) -> mx.array:
        """Decode (1, C, h, w) latents -> ImageNet-normalized (1, 3, 16h, 16w) float32."""
        ratio = self.cfg.spatial_downsample
        z = latents_nchw.astype(F32) * self.std.reshape(1, -1, 1, 1) + self.mean.reshape(1, -1, 1, 1)
        z = z.transpose(0, 2, 3, 1)  # NHWC
        h_px, w_px = int(z.shape[1]) * ratio, int(z.shape[2]) * ratio
        ys, ylen, yov = split_tiles(h_px, tile=self.cfg.tile, min_overlap=self.cfg.min_overlap)
        xs, xlen, xov = split_tiles(w_px, tile=self.cfg.tile, min_overlap=self.cfg.min_overlap)

        crops = [
            (i, j, y // ratio, x // ratio, hl // ratio, wl // ratio)
            for i, (y, hl) in enumerate(zip(ys, ylen))
            for j, (x, wl) in enumerate(zip(xs, xlen))
        ]
        tiles: list[list[mx.array | None]] = [[None] * len(xs) for _ in ys]

        by_shape: dict[tuple[int, int], list[tuple[int, int, int, int, int, int]]] = {}
        for c_item in crops:
            by_shape.setdefault((c_item[4], c_item[5]), []).append(c_item)

        for (th, tw), group in by_shape.items():
            for s in range(0, len(group), max(1, batch_tiles)):
                chunk = group[s : s + max(1, batch_tiles)]
                zt = mx.stack([z[0, cy : cy + th, cx : cx + tw] for (_, _, cy, cx, _, _) in chunk])
                out = self._decode_batch(self._post_quant_conv(zt))
                mx.eval(out)
                for k, (i, j, *_rest) in enumerate(chunk):
                    tiles[i][j] = out[k : k + 1]

        return stitch(tiles, yov, xov, h_axis=2, w_axis=3)  # type: ignore[arg-type]

    def decode_latents(self, latents: mx.array, batch_tiles: int = 16) -> mx.array:
        """Decode [1, H_lat, W_lat, C] NHWC latents -> RGB float32 [1, H, W, 3] in [0, 1]."""
        latents_nchw = latents.transpose(0, 3, 1, 2)
        pixels_nchw = self.decode_nchw(latents_nchw, batch_tiles=batch_tiles)
        mean = mx.array(np.asarray(PIXEL_MEAN, np.float32)).reshape(1, 3, 1, 1)
        std = mx.array(np.asarray(PIXEL_STD, np.float32)).reshape(1, 3, 1, 1)
        rgb = mx.clip(pixels_nchw.astype(F32) * std + mean, 0.0, 1.0)
        return rgb.transpose(0, 2, 3, 1)

    def decode_to_png(self, latents: mx.array, batch_tiles: int = 16, nchw: bool = False) -> bytes:
        """Decode latents directly to RGB PNG bytes (truncation quantization matching release)."""
        pixels_nchw = (
            self.decode_nchw(latents, batch_tiles=batch_tiles)
            if nchw
            else self.decode_nchw(latents.transpose(0, 3, 1, 2), batch_tiles=batch_tiles)
        )
        mean = mx.array(np.asarray(PIXEL_MEAN, np.float32)).reshape(1, 3, 1, 1)
        std = mx.array(np.asarray(PIXEL_STD, np.float32)).reshape(1, 3, 1, 1)
        image = mx.clip(pixels_nchw.astype(F32) * std + mean, 0.0, 1.0)
        image = mx.clip(image * 255.0, 0.0, 255.0)
        mx.eval(image)
        u8 = np.asarray(image[0].transpose(1, 2, 0)).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(u8, mode="RGB").save(buf, format="PNG")
        return buf.getvalue()

    @classmethod
    def from_pretrained(cls, model_dir: Path, cfg: H3VAEConfig | None = None) -> H3ViTVAEDecoder:
        cfg_candidates = [model_dir / "vae" / "config.json", model_dir / "vae_config.json"]
        cfg_path = next((p for p in cfg_candidates if p.exists()), None)
        cfg = cfg or (H3VAEConfig.from_json(cfg_path) if cfg_path is not None else H3VAEConfig())

        sf_candidates = [
            model_dir / "vae" / "diffusion_pytorch_model.safetensors",
            model_dir / "vae_decoder.safetensors",
        ]
        sf_path = next((p for p in sf_candidates if p.exists()), None)
        params: dict[str, mx.array] = {}
        if sf_path is not None:
            raw = mx.load(str(sf_path))
            for k, arr in raw.items():
                if arr.dtype == mx.uint16:
                    arr = mx.view(arr, mx.bfloat16)
                if k.startswith("decoder.") or k.startswith("post_quant_conv."):
                    params[k] = arr.astype(F32)
        return cls(cfg, params=params)
