"""Configuration and resolution validation for MiniMax-H3-Image."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

H3_REPO_ID = "MiniMaxAI/MiniMax-H3-Image"

H3_COMMUNITY_LICENSE_NOTICE = (
    "MiniMax-H3-Image Community License: excludes the US, EU, UK, and South Korea, "
    "and requires written permission above $1M annual revenue or for third-party hosted services."
)


@dataclass
class H3DiTConfig:
    """Configuration for the 50-layer dense single-stream 33.1B DiT."""

    num_layers: int = 50
    hidden_size: int = 5376
    num_attention_heads: int = 56
    head_dim: int = 128
    ffn_hidden_size: int = 14336
    latent_channels: int = 24
    patch_size: int = 2  # 2x2 latent patch -> 32x32 pixels per token (with 16x VAE)
    vae_spatial_downsample: int = 16
    text_hidden_size: int = 5120
    text_layer_idx: int = 50
    text_num_heads: int = 64
    text_num_kv_heads: int = 8
    text_head_dim: int = 128
    text_intermediate_size: int = 25600
    max_ref_images: int = 16
    num_inference_steps: int = 6
    guidance_scale: float = 1.0
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6

    @property
    def attn_inner_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def patch_dim(self) -> int:
        return self.latent_channels * self.patch_size * self.patch_size

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> H3DiTConfig:
        valid = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in valid})

    @classmethod
    def from_json(cls, path: Path) -> H3DiTConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if "dit" in raw and isinstance(raw["dit"], dict):
            dit_sec = raw["dit"]
            filtered = {k: v for k, v in dit_sec.items() if k in cls.__dataclass_fields__}
            return cls(**filtered)
        if "dit_config" in raw and isinstance(raw["dit_config"], dict):
            raw = raw["dit_config"]
        return cls.from_dict(raw)


@dataclass
class H3VAEConfig:
    """Configuration for the 24-layer 2D ViT VAE decoder and CNN encoder."""

    latent_channels: int = 24
    spatial_downsample: int = 16
    width: int = 1024
    decoder_num_layers: int = 24
    decoder_num_attention_heads: int = 16
    decoder_attention_head_dim: int = 64
    decoder_num_register_tokens: int = 4
    decoder_ffn_mult: int = 4
    decoder_rope_theta: float = 100.0
    decoder_rope_dim_ratio: float = 0.5
    decoder_norm_eps: float = 1e-5
    latents_mean: list[float] = field(default_factory=lambda: [0.0] * 24)
    latents_std: list[float] = field(default_factory=lambda: [1.0] * 24)
    tile: int = 256
    min_overlap: int = 64

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> H3VAEConfig:
        valid = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in valid})

    @classmethod
    def from_json(cls, path: Path) -> H3VAEConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if "vae_config" in raw and isinstance(raw["vae_config"], dict):
            raw = raw["vae_config"]
        return cls.from_dict(raw)


def validate_h3_resolution(width: int, height: int) -> None:
    """Validate H3-Image dimensions (multiples of 32, up to 4096x4096 / 16MP)."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Width and height must be positive, got {width}x{height}")
    if width % 32 != 0 or height % 32 != 0:
        raise ValueError(f"H3-Image dimensions must be multiples of 32, got {width}x{height}")
    if width > 4096 or height > 4096 or (width * height) > (4096 * 4096):
        raise ValueError(f"H3-Image supports up to 4096x4096 (16MP), got {width}x{height}")


def resolve_h3_auto_size(ref_image: Path | Any, target_area: int = 1024 * 1024) -> tuple[int, int]:
    """Compute (width, height) multiples of 32 matching reference image aspect ratio."""
    import math
    from PIL import Image

    img = ref_image if isinstance(ref_image, Image.Image) else Image.open(ref_image)
    w0, h0 = img.size
    if w0 <= 0 or h0 <= 0:
        return 1024, 1024
    aspect = float(w0) / float(h0)
    w = int(round(math.sqrt(target_area * aspect) / 32.0)) * 32
    h = int(round(math.sqrt(target_area / aspect) / 32.0)) * 32
    w = max(64, min(4096, w))
    h = max(64, min(4096, h))
    return w, h
