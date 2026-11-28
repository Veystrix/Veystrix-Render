"""Unit tests for H3 layout, CPU seed-parity noise, and upgraded Web Studio features."""

from __future__ import annotations

import numpy as np

from veystrix_render.backends.dit_h3.layout import (
    FAST_MIN_AREA,
    IMAGE_TAG,
    QUALITY_MIN_AREA,
    TEXT_TAG,
    PackedLayout,
    canvas_size,
    patchify_chw,
    sampling_grid,
    unpatchify_chw,
)
from veystrix_render.backends.dit_h3.torch_randn import Generator, randn


def test_canvas_size_fast_vs_quality() -> None:
    # Fast native mode keeps 1024x1024 at 1024x1024 (no 4MP upscale overhead)
    assert canvas_size(1024, 1024, min_generation_area=FAST_MIN_AREA) == (1024, 1024)
    # 4MP quality mode scales 1024x1024 up to 2048x2048
    assert canvas_size(1024, 1024, min_generation_area=QUALITY_MIN_AREA) == (2048, 2048)
    # 16:9 stays multiple of 32
    h, w = canvas_size(768, 1344, min_generation_area=FAST_MIN_AREA)
    assert h % 32 == 0 and w % 32 == 0


def test_sampling_grid_and_packed_layout_runs() -> None:
    t, sigmas = sampling_grid()
    assert len(t) == 6
    assert len(sigmas) == 7
    assert sigmas[0] == np.float32(1.0)
    assert sigmas[-1] == np.float32(0.0)

    lay = PackedLayout(
        n_text=5,
        text_tags=np.full(5, TEXT_TAG),
        reference_grids=[(8, 8)],
        latent_h=16,
        latent_w=16,
    )
    assert lay.n_reference_rows == 16
    assert lay.n_target_rows == 64
    assert lay.target_start == 21
    assert lay.length == 85

    pos = lay.position_ids()
    assert pos.shape == (85, 3)
    runs = lay.runs(step_t_index=2, reference_t_index=6)
    # Run 0: text at step_t=2, tag=TEXT_TAG; Run 1: ref at ref_t=6, tag=IMAGE_TAG; Run 2: target at step_t=2, tag=IMAGE_TAG
    assert runs == [
        (0, 5, 2, TEXT_TAG),
        (5, 21, 6, IMAGE_TAG),
        (21, 85, 2, IMAGE_TAG),
    ]


def test_patchify_unpatchify_roundtrip() -> None:
    arr = np.arange(24 * 8 * 10, dtype=np.float32).reshape(24, 8, 10)
    rows = patchify_chw(arr, patch=2)
    assert rows.shape == (20, 96)
    rec = unpatchify_chw(rows, 8, 10, channels=24, patch=2)
    assert rec.shape == (1, 24, 8, 10)
    np.testing.assert_array_equal(rec[0], arr)


def test_torch_randn_determinism_and_stream() -> None:
    a = randn((1, 24, 1, 8, 8), seed=42)
    b = randn((1, 24, 1, 8, 8), seed=42)
    c = randn((1, 24, 1, 8, 8), seed=43)
    assert a.dtype == np.float32
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    assert abs(float(a.mean())) < 0.15
    assert 0.85 < float(a.std()) < 1.15

    g = Generator(1234)
    d1 = g.randn((2, 16))
    d2 = g.randn((2, 16))
    assert not np.array_equal(d1, d2)
