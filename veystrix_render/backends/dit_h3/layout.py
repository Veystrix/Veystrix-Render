"""Canvas sizing, packed [text | references | target] sequence layout, and sampling grid."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

RATIO = 16
PATCH = 2
MULTIPLE = RATIO * PATCH  # 32px
CHANNELS = 24
ROPE_SPATIAL_SCALE = 32.0
IMAGE_TAG = 0
TEXT_TAG = 1
REFERENCE_T = 0.999
FAST_MIN_AREA = 1024 * 1024       # 1 MP native fast default
QUALITY_MIN_AREA = 2048 * 2048    # 4 MP MiniMax super-sampled mode
SAMPLE_SIGMAS = (
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
)


def canvas_size(
    height: int,
    width: int,
    min_generation_area: int = FAST_MIN_AREA,
) -> tuple[int, int]:
    """Scale (height, width) up to >= min_generation_area at the same aspect, rounded to 32."""
    if height <= 0 or width <= 0:
        raise ValueError(f"height and width must be positive, got {height}x{width}")
    if not 1024 <= min_generation_area <= 4096 * 4096:
        raise ValueError(
            f"min_generation_area must be within [1024, {4096 * 4096}], got {min_generation_area}"
        )
    scale = max(1.0, math.sqrt(min_generation_area / float(width * height)))
    h = min(4096, max(MULTIPLE, int(round(height * scale / MULTIPLE)) * MULTIPLE))
    w = min(4096, max(MULTIPLE, int(round(width * scale / MULTIPLE)) * MULTIPLE))
    return h, w


def sampling_grid() -> tuple[np.ndarray, np.ndarray]:
    """Return float32 (timesteps, sigmas) matching the released 6-step PDD sampler."""
    t = np.array([1.0 - s for s in SAMPLE_SIGMAS[:-1]], dtype=np.float32)
    sigmas = np.concatenate([(np.float32(1.0) - t).astype(np.float32), np.zeros(1, np.float32)])
    return t, sigmas


def _spatial_grid(dim: int, sqrt_area: float, patch: int = PATCH) -> np.ndarray:
    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    return np.linspace(left, left + ratio, dim // patch, endpoint=False) * ROPE_SPATIAL_SCALE


def frame_grid(latent_h: int, latent_w: int, patch: int = PATCH) -> np.ndarray:
    """Aspect-normalized 2D spatial RoPE grid (rows, 2) in float64."""
    sqrt_area = np.sqrt(float(latent_h * latent_w))
    gh = _spatial_grid(latent_h, sqrt_area, patch=patch)
    gw = _spatial_grid(latent_w, sqrt_area, patch=patch)
    hh, ww = np.meshgrid(gh, gw, indexing="ij")
    return np.stack([hh.reshape(-1), ww.reshape(-1)], axis=-1)


@dataclass
class PackedLayout:
    """Packed sequence layout: [text | references | target image]."""

    n_text: int
    text_tags: np.ndarray
    reference_grids: list[tuple[int, int]] = field(default_factory=list)
    latent_h: int = 0
    latent_w: int = 0
    patch: int = PATCH

    @property
    def n_reference_rows(self) -> int:
        return sum((h // self.patch) * (w // self.patch) for h, w in self.reference_grids)

    @property
    def n_target_rows(self) -> int:
        return (self.latent_h // self.patch) * (self.latent_w // self.patch)

    @property
    def target_start(self) -> int:
        return self.n_text + self.n_reference_rows

    @property
    def length(self) -> int:
        return self.target_start + self.n_target_rows

    def position_ids(self) -> np.ndarray:
        """Return float64 (seq, 3) 3-axis rotary coordinates (t, y, x)."""
        pos = np.zeros((self.length, 3), dtype=np.float64)
        pos[: self.n_text, 0] = np.arange(self.n_text, dtype=np.float64)
        cursor = self.n_text
        rotary_time = float(self.n_text)
        for h, w in self.reference_grids:
            rows = (h // self.patch) * (w // self.patch)
            pos[cursor : cursor + rows, 0] = rotary_time
            pos[cursor : cursor + rows, 1:] = frame_grid(h, w, patch=self.patch)
            cursor += rows
            rotary_time += 1.0
        pos[cursor:, 0] = rotary_time
        pos[cursor:, 1:] = frame_grid(self.latent_h, self.latent_w, patch=self.patch)
        return pos

    def tags(self) -> np.ndarray:
        tags = np.full(self.length, IMAGE_TAG, dtype=np.int64)
        tags[: self.n_text] = self.text_tags
        return tags

    def runs(self, step_t_index: int, reference_t_index: int) -> list[tuple[int, int, int, int]]:
        """Contiguous (start, end, t_index, tag) runs for per-segment AdaLN modulation."""
        tags = self.tags()
        t_index = np.full(self.length, step_t_index, dtype=np.int64)
        t_index[self.n_text : self.target_start] = reference_t_index
        key = t_index * 3 + tags
        runs: list[tuple[int, int, int, int]] = []
        start = 0
        for i in range(1, self.length + 1):
            if i == self.length or key[i] != key[start]:
                runs.append((start, i, int(t_index[start]), int(tags[start])))
                start = i
        return runs


def patchify_chw(latents: np.ndarray, patch: int = PATCH) -> np.ndarray:
    """(C, H, W) -> rows ((H/P)*(W/P), C*P*P) in (c, ph, pw) feature order."""
    c, h, w = latents.shape
    x = latents.reshape(c, h // patch, patch, w // patch, patch).transpose(1, 3, 0, 2, 4)
    return x.reshape(-1, c * patch * patch)


def unpatchify_chw(rows, latent_h: int, latent_w: int, channels: int = CHANNELS, patch: int = PATCH):
    """Inverse of patchify_chw -> (1, C, H, W)."""
    x = rows.reshape(1, latent_h // patch, latent_w // patch, channels, patch, patch)
    x = x.transpose(0, 3, 1, 4, 2, 5)
    return x.reshape(1, channels, latent_h, latent_w)
