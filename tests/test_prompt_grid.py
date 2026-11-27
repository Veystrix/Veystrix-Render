"""Unit tests for prompt framing, resolution validation, and visual grid parsing."""

import pytest

from veystrix_render.backends.ar_image.prompt_grid import (
    DEFAULT_MAX_TOKENS,
    IMG_START_TOKEN,
    RESOLUTION_PRESETS,
    VISUAL_VOCAB_START,
    build_generation_prompt,
    parse_header_dimensions,
    parse_resolution,
    parse_visual_grid,
    validate_resolution,
)


def test_resolution_presets_valid() -> None:
    for name, (w, h) in RESOLUTION_PRESETS.items():
        pw, ph = parse_resolution(name)
        assert (pw, ph) == (w, h)
        validate_resolution(pw, ph, max_tokens=DEFAULT_MAX_TOKENS)


def test_resolution_validation_rejects_bad_sizes() -> None:
    with pytest.raises(ValueError):
        validate_resolution(1000, 1000)  # Not multiple of 16
    with pytest.raises(ValueError):
        validate_resolution(0, 1024)
    with pytest.raises(ValueError):
        validate_resolution(2048, 2048)  # Exceeds max_tokens=4352


def test_build_generation_prompt_framing() -> None:
    text = build_generation_prompt("a misty cedar forest", width=1184, height=880)
    assert "<|enable_thinking|>false" in text
    assert "height=880 width=1184" in text
    assert text.endswith(IMG_START_TOKEN)
    assert parse_header_dimensions(text) == (880, 1184)


def test_parse_visual_grid_exact() -> None:
    # 64x48 -> 3 rows x 4 cols
    vis_row = 131070
    img_end = 131071
    img_start = 131069
    tokens = [img_start]
    for r in range(3):
        for c in range(4):
            tokens.append(VISUAL_VOCAB_START + r * 10 + c)
        tokens.append(vis_row)
    tokens.append(img_end)

    grid = parse_visual_grid(
        tokens,
        expected_height=48,
        expected_width=64,
        vis_row_id=vis_row,
        img_end_id=img_end,
        img_start_id=img_start,
    )
    assert grid.rows == 3
    assert grid.cols == 4
    assert grid.indices.shape == (3, 4)
    assert int(grid.indices[2, 3]) == 23


def test_parse_visual_grid_rejects_wrong_shape() -> None:
    vis_row = 131070
    img_end = 131071
    tokens = [VISUAL_VOCAB_START, VISUAL_VOCAB_START + 1, vis_row, img_end]
    with pytest.raises(ValueError, match="row count mismatch"):
        parse_visual_grid(tokens, expected_height=32, expected_width=32, vis_row_id=vis_row, img_end_id=img_end)
