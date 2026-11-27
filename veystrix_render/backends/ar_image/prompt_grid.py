"""Prompt formatting, resolution validation, and Leech-lattice grid parsing."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

PATCH_SIZE = 16
DEFAULT_MAX_TOKENS = 4352
BASE_TEXT_VOCAB_SIZE = 131072
IMG_START_ID = 131072
IMG_END_ID = 131073
VIS_ROW_ID = 131074
VISUAL_VOCAB_START = 131075
VISUAL_VOCAB_SIZE = 196560
TOTAL_VOCAB_SIZE = 327680

IMG_START_TOKEN = "<|img_start|>"
VIS_ROW_TOKEN = "<|vis_row|>"
IMG_END_TOKEN = "<|img_end|>"

RESOLUTION_PRESETS: dict[str, tuple[int, int]] = {
    "1024x1024": (1024, 1024),
    "1184x880": (1184, 880),
    "1248x832": (1248, 832),
    "880x1184": (880, 1184),
}

SYSTEM_PROMPT = (
    "You are an autoregressive image generation assistant. "
    "Generate a visual token grid matching the requested resolution."
)

_HEADER_RE = re.compile(r"height\s*=\s*(\d+)\s+width\s*=\s*(\d+)")


@dataclass(frozen=True)
class ParsedVisualGrid:
    """Validated 2D codebook index grid extracted from generated visual tokens."""

    height: int
    width: int
    rows: int
    cols: int
    indices: np.ndarray  # int32 [rows, cols], values in [0, VISUAL_VOCAB_SIZE)


def parse_resolution(size_str: str) -> tuple[int, int]:
    """Parse a 'WxH' resolution string and validate it."""
    parts = size_str.lower().strip().split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid resolution '{size_str}'; expected WxH (e.g. 1024x1024)")
    try:
        width = int(parts[0])
        height = int(parts[1])
    except ValueError as exc:
        raise ValueError(f"Invalid integer dimensions in '{size_str}'") from exc
    validate_resolution(width, height)
    return width, height


def validate_resolution(width: int, height: int, max_tokens: int = DEFAULT_MAX_TOKENS) -> None:
    """Validate that dimensions are positive multiples of 16 fitting in max_tokens."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Width and height must be positive, got {width}x{height}")
    if width % PATCH_SIZE != 0 or height % PATCH_SIZE != 0:
        raise ValueError(
            f"Width and height must be multiples of {PATCH_SIZE}, got {width}x{height}"
        )
    rows = height // PATCH_SIZE
    cols = width // PATCH_SIZE
    # Each row emits `cols` visual tokens + 1 <|vis_row|> delimiter; plus <|img_start|> and <|img_end|>.
    needed_tokens = rows * (cols + 1) + 2
    if needed_tokens > max_tokens:
        raise ValueError(
            f"Resolution {width}x{height} requires {needed_tokens} visual tokens, "
            f"exceeding max_tokens={max_tokens}"
        )


def build_generation_prompt(
    prompt: str,
    width: int = 1024,
    height: int = 1024,
    enable_thinking: bool = False,
) -> str:
    """Format a user prompt with system framing and height/width header."""
    validate_resolution(width, height)
    clean_prompt = prompt.strip()
    if not clean_prompt:
        raise ValueError("Prompt must not be empty")
    thinking_flag = "true" if enable_thinking else "false"
    return (
        f"<|system|>\n{SYSTEM_PROMPT}\n"
        f"<|enable_thinking|>{thinking_flag}\n"
        f"<|user|>\n{clean_prompt}\n"
        f"<|assistant|>\n"
        f"height={height} width={width}\n"
        f"{IMG_START_TOKEN}"
    )


def parse_header_dimensions(text: str) -> tuple[int, int]:
    """Extract (height, width) from a 'height=... width=...' header."""
    match = _HEADER_RE.search(text)
    if not match:
        raise ValueError("Missing 'height=<H> width=<W>' header in generation output")
    height = int(match.group(1))
    width = int(match.group(2))
    validate_resolution(width, height)
    return height, width


def parse_visual_grid(
    token_ids: list[int],
    expected_height: int,
    expected_width: int,
    vis_row_id: int,
    img_end_id: int,
    img_start_id: int | None = None,
    visual_vocab_start: int = VISUAL_VOCAB_START,
    visual_vocab_size: int = VISUAL_VOCAB_SIZE,
) -> ParsedVisualGrid:
    """Parse and validate an exact (H/16) x (W/16) Leech-lattice codebook grid."""
    validate_resolution(expected_width, expected_height)
    expected_rows = expected_height // PATCH_SIZE
    expected_cols = expected_width // PATCH_SIZE

    seq = list(token_ids)
    if img_start_id is not None and img_start_id in seq:
        seq = seq[seq.index(img_start_id) + 1 :]
    if img_end_id in seq:
        seq = seq[: seq.index(img_end_id)]

    rows: list[list[int]] = []
    current_row: list[int] = []
    for tok in seq:
        if tok == vis_row_id:
            rows.append(current_row)
            current_row = []
        else:
            code_idx = tok - visual_vocab_start
            if code_idx < 0 or code_idx >= visual_vocab_size:
                raise ValueError(
                    f"Token ID {tok} is outside visual codebook range "
                    f"[{visual_vocab_start}, {visual_vocab_start + visual_vocab_size})"
                )
            current_row.append(code_idx)

    if current_row:
        rows.append(current_row)

    if len(rows) != expected_rows:
        raise ValueError(
            f"Visual grid row count mismatch: expected {expected_rows}, got {len(rows)}"
        )
    for r_idx, row in enumerate(rows):
        if len(row) != expected_cols:
            raise ValueError(
                f"Visual grid column count mismatch at row {r_idx}: "
                f"expected {expected_cols}, got {len(row)}"
            )

    grid = np.asarray(rows, dtype=np.int32)
    return ParsedVisualGrid(
        height=expected_height,
        width=expected_width,
        rows=expected_rows,
        cols=expected_cols,
        indices=grid,
    )
