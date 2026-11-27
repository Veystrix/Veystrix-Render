"""Unit tests for the clean-room MLX l24sq_vit pixel decoder."""

import io

import numpy as np
from PIL import Image

from veystrix_render.decoders.l24sq_vit import L24SqViTConfig, L24SqViTDecoder


def test_l24sq_vit_forward_and_png() -> None:
    cfg = L24SqViTConfig(
        n_embed=1024,
        embed_dim=24,
        patch_size=16,
        width=64,
        layers=2,
        heads=4,
        intermediate_size=128,
        dim_ffn_output=128,
    )
    decoder = L24SqViTDecoder(cfg)
    grid = np.random.randint(0, 1024, size=(4, 4), dtype=np.int32)

    png_bytes = decoder.decode_to_png(grid)
    img = Image.open(io.BytesIO(png_bytes))
    assert img.size == (64, 64)
    assert img.mode == "RGB"


def test_l24sq_vit_progressive_live_preview() -> None:
    cfg = L24SqViTConfig(
        n_embed=512,
        embed_dim=24,
        patch_size=16,
        width=64,
        layers=1,
        heads=4,
        intermediate_size=128,
        dim_ffn_output=128,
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
