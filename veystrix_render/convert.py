"""Group-64 mixed-precision converter for Nemotron-Labs-Image-30B-A3B SSD shards."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

ROUTED_BITS = 4
ROUTED_GROUP_SIZE = 64  # Widths 2688, 1856, 3712 are divisible by 64 (NOT 256).
SHARED_BITS = 8
SHARED_GROUP_SIZE = 64

# Nemotron-Labs-Image-30B-A3B widths that must remain divisible by ROUTED_GROUP_SIZE.
NEMOTRON_WIDTHS = (2688, 1856, 3712)


@dataclass(frozen=True)
class ConvertSummary:
    """Summary of converted tensors and byte sizes."""

    routed_4bit_tensors: int
    shared_8bit_tensors: int
    bf16_tensors: int
    output_dir: Path


def classify_tensor_precision(name: str) -> str:
    """Classify a checkpoint tensor into 'routed_q4', 'shared_q8', or 'bf16'."""
    lower = name.lower()
    # Keep lm_head, router/gate, norms, convolutions, embeddings, and codebook in bfloat16.
    if lower.endswith(".d") or any(
        token in lower
        for token in (
            "lm_head",
            "embed_tokens",
            "embedding",
            "codebook",
            "conv1d",
            "norm",
            "router",
            "gate.weight",
            "a_log",
            "dt_bias",
        )
    ):
        return "bf16"

    if "shared_expert" in lower or "shared_experts" in lower:
        if lower.endswith(".weight"):
            return "shared_q8"
        return "bf16"

    if ("experts" in lower or "switch_mlp" in lower) and lower.endswith(".weight"):
        return "routed_q4"

    return "bf16"


def validate_group_size(width: int, group_size: int = ROUTED_GROUP_SIZE) -> None:
    """Enforce group_size=64 compatibility (reject group_size=256 on Nemotron widths)."""
    if group_size == 256:
        raise ValueError("group_size=256 is invalid for Nemotron widths (2688, 1856, 3712)")
    if width % group_size != 0:
        raise ValueError(f"Tensor width {width} is not divisible by group_size={group_size}")


def pack_affine_tensor(
    weight: mx.array,
    bits: int,
    group_size: int = ROUTED_GROUP_SIZE,
) -> tuple[mx.array, mx.array, mx.array]:
    """Quantize a 2D/3D weight tensor with MLX affine quantization at group_size=64."""
    if weight.ndim < 2:
        raise ValueError(f"Expected >= 2D weight for quantization, got {weight.shape}")
    validate_group_size(weight.shape[-1], group_size)
    packed, scales, biases = mx.quantize(weight, group_size=group_size, bits=bits, mode="affine")
    mx.eval(packed, scales, biases)
    return packed, scales, biases


def convert_checkpoint(src_dir: Path, dst_dir: Path, group_size: int = ROUTED_GROUP_SIZE) -> ConvertSummary:
    """Convert upstream Nemotron-Labs-Image-30B-A3B safetensors into SSD-streamed layout."""
    if group_size != ROUTED_GROUP_SIZE:
        validate_group_size(1856, group_size)
    if not src_dir.exists():
        raise FileNotFoundError(f"Source directory does not exist: {src_dir}")

    dst_dir.mkdir(parents=True, exist_ok=True)
    safetensor_files = sorted(src_dir.glob("*.safetensors"))
    if not safetensor_files:
        raise FileNotFoundError(f"No .safetensors files found in {src_dir}")

    routed_count = 0
    shared_count = 0
    bf16_count = 0
    manifest: dict[str, Any] = {
        "format": "veystrix-render-g64-v1",
        "routed_bits": ROUTED_BITS,
        "routed_group_size": ROUTED_GROUP_SIZE,
        "shared_bits": SHARED_BITS,
        "shared_group_size": SHARED_GROUP_SIZE,
        "tensors": {},
    }

    for shard_idx, sf_path in enumerate(safetensor_files):
        out_tensors: dict[str, np.ndarray] = {}
        with safe_open(str(sf_path), framework="numpy") as f:
            for key in f.keys():
                arr = mx.array(f.get_tensor(key))
                precision = classify_tensor_precision(key)

                if precision == "routed_q4" and arr.ndim >= 2 and arr.shape[-1] % ROUTED_GROUP_SIZE == 0:
                    w_q, scales, biases = pack_affine_tensor(arr, bits=ROUTED_BITS, group_size=ROUTED_GROUP_SIZE)
                    out_tensors[f"{key}.packed"] = np.asarray(w_q)
                    out_tensors[f"{key}.scales"] = np.asarray(scales.astype(mx.float16))
                    out_tensors[f"{key}.biases"] = np.asarray(biases.astype(mx.float16))
                    manifest["tensors"][key] = {"precision": "q4_g64", "shard": f"shard_{shard_idx:04d}.safetensors"}
                    routed_count += 1
                elif precision == "shared_q8" and arr.ndim >= 2 and arr.shape[-1] % SHARED_GROUP_SIZE == 0:
                    w_q, scales, biases = pack_affine_tensor(arr, bits=SHARED_BITS, group_size=SHARED_GROUP_SIZE)
                    out_tensors[f"{key}.packed"] = np.asarray(w_q)
                    out_tensors[f"{key}.scales"] = np.asarray(scales.astype(mx.float16))
                    out_tensors[f"{key}.biases"] = np.asarray(biases.astype(mx.float16))
                    manifest["tensors"][key] = {"precision": "q8_g64", "shard": f"shard_{shard_idx:04d}.safetensors"}
                    shared_count += 1
                else:
                    # Preserve bfloat16 (stored as uint16 view in numpy/safetensors or float32 fallback).
                    bf16_arr = arr.astype(mx.bfloat16) if arr.dtype != mx.bfloat16 else arr
                    mx.eval(bf16_arr)
                    out_tensors[key] = np.asarray(bf16_arr.view(mx.uint16))
                    manifest["tensors"][key] = {"precision": "bf16_u16", "shard": f"shard_{shard_idx:04d}.safetensors"}
                    bf16_count += 1

        save_file(out_tensors, str(dst_dir / f"shard_{shard_idx:04d}.safetensors"))

    for meta_name in ("config.json", "decoder_config.json", "tokenizer.json", "tokenizer_config.json"):
        src_meta = src_dir / meta_name
        if src_meta.exists():
            (dst_dir / meta_name).write_bytes(src_meta.read_bytes())

    (dst_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return ConvertSummary(
        routed_4bit_tensors=routed_count,
        shared_8bit_tensors=shared_count,
        bf16_tensors=bf16_count,
        output_dir=dst_dir,
    )
