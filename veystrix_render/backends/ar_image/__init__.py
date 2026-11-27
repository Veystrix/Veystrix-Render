"""Autoregressive image generation backend for Nemotron-Labs-Image-30B-A3B."""

from veystrix_render.backends.ar_image.lm_head_slice import VisualLMHeadSlicer
from veystrix_render.backends.ar_image.prompt_grid import (
    DEFAULT_MAX_TOKENS,
    IMG_END_ID,
    IMG_END_TOKEN,
    IMG_START_ID,
    IMG_START_TOKEN,
    RESOLUTION_PRESETS,
    SYSTEM_PROMPT,
    VIS_ROW_ID,
    VIS_ROW_TOKEN,
    VISUAL_VOCAB_SIZE,
    VISUAL_VOCAB_START,
    ParsedVisualGrid,
    build_generation_prompt,
    parse_resolution,
    parse_visual_grid,
    validate_resolution,
)
from veystrix_render.backends.ar_image.runner import NemotronImageRunner

__all__ = [
    "DEFAULT_MAX_TOKENS",
    "IMG_END_TOKEN",
    "IMG_START_TOKEN",
    "NemotronImageRunner",
    "ParsedVisualGrid",
    "RESOLUTION_PRESETS",
    "SYSTEM_PROMPT",
    "VIS_ROW_TOKEN",
    "VISUAL_VOCAB_SIZE",
    "VISUAL_VOCAB_START",
    "VisualLMHeadSlicer",
    "build_generation_prompt",
    "parse_resolution",
    "parse_visual_grid",
    "validate_resolution",
]
