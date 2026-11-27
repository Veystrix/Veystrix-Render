"""Backend protocols for Phase 1 image and Phase 2 video generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


@dataclass
class GenerationProgress:
    """Progress snapshot emitted during token generation and decoding."""

    step: int
    max_tokens: int
    tokens_per_sec: float
    rows_done: int
    rows_total: int
    phase: str = "generating"
    pool_resident_mb: float = 0.0
    pool_hits: int = 0
    pool_misses: int = 0
    preview_png: bytes | None = None
    extra: dict[str, Any] = field(default_factory=dict)


ProgressCallback = Callable[[GenerationProgress], bool | None]


class ImageGenerationBackend(Protocol):
    """Protocol for image generation backends (Phase 1: autoregressive)."""

    def generate_image(
        self,
        prompt: str,
        width: int = 1024,
        height: int = 1024,
        seed: int = 42,
        temperature: float = 0.9,
        top_p: float = 1.0,
        live_preview: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> bytes:
        """Generate an image and return PNG-encoded bytes."""
        ...


class VideoGenerationBackend(Protocol):
    """Extension protocol for Phase 2 block-streamed video DiT backends."""

    def generate_video(
        self,
        prompt: str,
        width: int,
        height: int,
        num_frames: int,
        seed: int = 42,
    ) -> bytes:
        """Generate a video and return encoded media bytes."""
        ...
