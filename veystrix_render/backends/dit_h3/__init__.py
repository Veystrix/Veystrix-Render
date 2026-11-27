"""Clean-room MiniMax-H3-Image (33.1B dense single-stream DiT) backend."""

from veystrix_render.backends.dit_h3.config import (
    H3_COMMUNITY_LICENSE_NOTICE,
    H3DiTConfig,
    H3VAEConfig,
    validate_h3_resolution,
)
from veystrix_render.backends.dit_h3.convert import H3ConvertSummary, convert_h3_checkpoint
from veystrix_render.backends.dit_h3.runner import MiniMaxH3Runner
from veystrix_render.backends.dit_h3.scheduler import PDD6StepScheduler

__all__ = [
    "H3_COMMUNITY_LICENSE_NOTICE",
    "H3ConvertSummary",
    "H3DiTConfig",
    "H3VAEConfig",
    "MiniMaxH3Runner",
    "PDD6StepScheduler",
    "convert_h3_checkpoint",
    "validate_h3_resolution",
]
