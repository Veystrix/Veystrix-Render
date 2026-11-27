"""Unit tests for the clean-room MLX l24sq_vit pixel decoder."""

import io

import numpy as np
from PIL import Image

from veystrix_render.decoders.l24sq_vit import L24SqViTConfig, L24SqViTDecoder


def test_l24sq_vit_forward_and_png() -> None:
    cfg = L24SqViTConfig(
        codebook_size=1024,
        codebook_dim=24,
        patch_size=16,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
    )
    decoder = L24SqViTDecoder(cfg)
    grid = np.random.randint(0, 1024, size=(4, 4), dtype=np.int32)

    png_bytes = decoder.decode_to_png(grid)
    img = Image.open(io.BytesIO(png_bytes))
    assert img.size == (64, 64)
    assert img.mode == "RGB"


def test_l24sq_vit_progressive_live_preview() -> None:
    cfg = L24SqViTConfig(
        codebook_size=512,
        codebook_dim=24,
        patch_size=16,
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=128,
    )
    decoder = L24SqViTDecoder(cfg)
    partial_rows = [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
    ]
    png_bytes = decoder.decode_partial_rows_png(partial_rows, total_rows=4, cols=4)
    img = Image.open(io.BytesIO(png_bytes))
    assert img.size == (64, 64)
    assert img.mode == "RGB"
