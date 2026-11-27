"""Unit tests for group-64 quantization packing and lm_head visual-row slicing."""

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from safetensors.numpy import save_file

from veystrix_render.backends.ar_image.lm_head_slice import VisualLMHeadSlicer
from veystrix_render.convert import (
    NEMOTRON_WIDTHS,
    ROUTED_GROUP_SIZE,
    classify_tensor_precision,
    convert_checkpoint,
    pack_affine_tensor,
    validate_group_size,
)


def test_nemotron_widths_group_64_vs_256() -> None:
    for width in NEMOTRON_WIDTHS:
        validate_group_size(width, ROUTED_GROUP_SIZE)
        with pytest.raises(ValueError):
            validate_group_size(width, 256)


def test_pack_affine_shapes_q4_and_q8() -> None:
    # Routed expert width=1856, out=2688 -> 4-bit group 64
    w_routed = mx.random.normal((64, 1856)).astype(mx.bfloat16)
    wq4, s4, b4 = pack_affine_tensor(w_routed, bits=4, group_size=64)
    assert wq4.shape == (64, 1856 * 4 // 32)
    assert s4.shape == (64, 1856 // 64)
    assert b4.shape == (64, 1856 // 64)

    # Shared expert width=3712 -> 8-bit group 64
    w_shared = mx.random.normal((64, 3712)).astype(mx.bfloat16)
    wq8, s8, b8 = pack_affine_tensor(w_shared, bits=8, group_size=64)
    assert wq8.shape == (64, 3712 * 8 // 32)
    assert s8.shape == (64, 3712 // 64)
    assert b8.shape == (64, 3712 // 64)


def test_convert_checkpoint_mixed_precision(tmp_path: Path) -> None:
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    save_file(
        {
            "layers.1.moe.experts.up_proj.weight": np.zeros((16, 1856), dtype=np.float32),
            "layers.1.moe.shared_expert.down_proj.weight": np.zeros((16, 3712), dtype=np.float32),
            "lm_head.weight": np.zeros((64, 2688), dtype=np.float32),
        },
        str(src / "model-00001.safetensors"),
    )
    (src / "config.json").write_text("{}", encoding="utf-8")

    assert classify_tensor_precision("layers.1.moe.experts.up_proj.weight") == "routed_q4"
    assert classify_tensor_precision("layers.1.moe.shared_expert.down_proj.weight") == "shared_q8"
    assert classify_tensor_precision("lm_head.weight") == "bf16"

    summary = convert_checkpoint(src, dst)
    assert summary.routed_4bit_tensors == 1
    assert summary.shared_8bit_tensors == 1
    assert summary.bf16_tensors == 1
    assert (dst / "manifest.json").exists()
    assert (dst / "shard_0000.safetensors").exists()


def test_lm_head_visual_row_slicer() -> None:
    vocab = 512
    hidden = 64
    vis_start = 128
    vis_count = 300
    vis_row_id = 126
    img_end_id = 127

    full_head = mx.random.normal((vocab, hidden)).astype(mx.bfloat16)
    slicer = VisualLMHeadSlicer(
        full_head,
        vis_row_id=vis_row_id,
        img_end_id=img_end_id,
        visual_vocab_start=vis_start,
        visual_vocab_size=vis_count,
    )
    assert slicer.sliced_vocab_size == vis_count + 2

    h = mx.random.normal((1, hidden)).astype(mx.bfloat16)
    sliced_logits = slicer.project(h)
    full_logits = mx.matmul(h, full_head.T)
    mx.eval(sliced_logits, full_logits)

    assert mx.allclose(sliced_logits[0, :vis_count], full_logits[0, vis_start : vis_start + vis_count])
    assert mx.allclose(sliced_logits[0, vis_count], full_logits[0, vis_row_id])
    assert mx.allclose(sliced_logits[0, vis_count + 1], full_logits[0, img_end_id])
    assert slicer.local_to_global_id(0) == vis_start
    assert slicer.local_to_global_id(vis_count) == vis_row_id
    assert slicer.local_to_global_id(vis_count + 1) == img_end_id
