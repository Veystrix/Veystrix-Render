"""Group-64 mixed-precision converter for Nemotron-Labs-Image-30B-A3B SSD shards."""

from __future__ import annotations

import json
import re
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

NEMOTRON_WIDTHS = (2688, 1856, 3712)
HIDDEN_SIZE = 2688
MOE_INTERMEDIATE_SIZE = 1856

# Fixed byte size per (layer, expert) Q4 G64 record (up_proj + down_proj packed + scales + biases).
EXPERT_RECORD_BYTES = (
    (MOE_INTERMEDIATE_SIZE * (HIDDEN_SIZE * ROUTED_BITS // 32) * 4)
    + (MOE_INTERMEDIATE_SIZE * (HIDDEN_SIZE // ROUTED_GROUP_SIZE) * 2 * 2)
    + (HIDDEN_SIZE * (MOE_INTERMEDIATE_SIZE * ROUTED_BITS // 32) * 4)
    + (HIDDEN_SIZE * (MOE_INTERMEDIATE_SIZE // ROUTED_GROUP_SIZE) * 2 * 2)
)

_EXPERT_KEY_RE = re.compile(
    r"^(?:backbone|model)\.layers\.(\d+)\.mixer\.experts\.(\d+)\.(up_proj|down_proj)\.weight$"
)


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
    if lower.endswith(".d") or any(
        token in lower
        for token in (
            "lm_head",
            "embed_tokens",
            "embeddings",
            "embedding",
            "codebook",
            "conv1d",
            "norm",
            "router",
            "gate.weight",
            "e_score_correction_bias",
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


def _write_expert_part(
    dst_dir: Path,
    layer: int,
    expert: int,
    proj: str,
    w_q: mx.array,
    scales: mx.array,
    biases: mx.array,
) -> None:
    """Write a packed up_proj or down_proj into its fixed-stride (layer, expert) slot."""
    bin_path = dst_dir / f"experts_layer_{layer}.bin"
    up_bytes = (
        (MOE_INTERMEDIATE_SIZE * (HIDDEN_SIZE * ROUTED_BITS // 32) * 4)
        + (MOE_INTERMEDIATE_SIZE * (HIDDEN_SIZE // ROUTED_GROUP_SIZE) * 2 * 2)
    )
    base_offset = expert * EXPERT_RECORD_BYTES + (0 if proj == "up_proj" else up_bytes)
    payload = (
        np.asarray(w_q).tobytes()
        + np.asarray(scales.astype(mx.float16)).tobytes()
        + np.asarray(biases.astype(mx.float16)).tobytes()
    )
    mode = "r+b" if bin_path.exists() else "w+b"
    with open(bin_path, mode) as f:
        f.seek(base_offset)
        f.write(payload)


def convert_shard_file(
    sf_path: Path,
    dst_dir: Path,
    shard_idx: int,
    manifest: dict[str, Any],
) -> tuple[int, int, int]:
    """Convert a single safetensors shard into dense/shared safetensors + expert .bin."""
    routed_count = 0
    shared_count = 0
    bf16_count = 0
    out_tensors: dict[str, np.ndarray] = {}
    out_shard_name = f"shard_{shard_idx:04d}.safetensors"

    with safe_open(str(sf_path), framework="numpy") as f:
        for key in f.keys():
            arr = mx.array(f.get_tensor(key))
            precision = classify_tensor_precision(key)
            expert_match = _EXPERT_KEY_RE.match(key)

            if precision == "routed_q4" and arr.ndim >= 2 and arr.shape[-1] % ROUTED_GROUP_SIZE == 0:
                w_q, scales, biases = pack_affine_tensor(
                    arr, bits=ROUTED_BITS, group_size=ROUTED_GROUP_SIZE
                )
                if (
                    expert_match is not None
                    and arr.shape in ((MOE_INTERMEDIATE_SIZE, HIDDEN_SIZE), (HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE))
                ):
                    layer = int(expert_match.group(1))
                    expert = int(expert_match.group(2))
                    proj = expert_match.group(3)
                    _write_expert_part(dst_dir, layer, expert, proj, w_q, scales, biases)
                    manifest["tensors"][key] = {
                        "precision": "q4_g64_streamed",
                        "file": f"experts_layer_{layer}.bin",
                    }
                else:
                    out_tensors[f"{key}.packed"] = np.asarray(w_q)
                    out_tensors[f"{key}.scales"] = np.asarray(scales.astype(mx.float16))
                    out_tensors[f"{key}.biases"] = np.asarray(biases.astype(mx.float16))
                    manifest["tensors"][key] = {"precision": "q4_g64", "shard": out_shard_name}
                routed_count += 1
            elif precision == "shared_q8" and arr.ndim >= 2 and arr.shape[-1] % SHARED_GROUP_SIZE == 0:
                w_q, scales, biases = pack_affine_tensor(
                    arr, bits=SHARED_BITS, group_size=SHARED_GROUP_SIZE
                )
                out_tensors[f"{key}.packed"] = np.asarray(w_q)
                out_tensors[f"{key}.scales"] = np.asarray(scales.astype(mx.float16))
                out_tensors[f"{key}.biases"] = np.asarray(biases.astype(mx.float16))
                manifest["tensors"][key] = {"precision": "q8_g64", "shard": out_shard_name}
                shared_count += 1
            else:
                bf16_arr = arr.astype(mx.bfloat16) if arr.dtype != mx.bfloat16 else arr
                mx.eval(bf16_arr)
                out_tensors[key] = np.asarray(bf16_arr.view(mx.uint16))
                manifest["tensors"][key] = {"precision": "bf16_u16", "shard": out_shard_name}
                bf16_count += 1

    if out_tensors:
        save_file(out_tensors, str(dst_dir / out_shard_name))
    return routed_count, shared_count, bf16_count


def convert_checkpoint(src_dir: Path, dst_dir: Path, group_size: int = ROUTED_GROUP_SIZE) -> ConvertSummary:
    """Convert upstream Nemotron-Labs-Image-30B-A3B safetensors into SSD-streamed layout."""
    if group_size != ROUTED_GROUP_SIZE:
        validate_group_size(1856, group_size)
    if not src_dir.exists():
        raise FileNotFoundError(f"Source directory does not exist: {src_dir}")

    dst_dir.mkdir(parents=True, exist_ok=True)
    safetensor_files = sorted(src_dir.glob("model*.safetensors"))
    if not safetensor_files:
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
        "expert_record_bytes": EXPERT_RECORD_BYTES,
        "tensors": {},
    }

    for shard_idx, sf_path in enumerate(safetensor_files):
        r, s, b = convert_shard_file(sf_path, dst_dir, shard_idx, manifest)
        routed_count += r
        shared_count += s
        bf16_count += b

    for meta_name in ("config.json", "decoder_config.json", "tokenizer.json", "tokenizer_config.json"):
        src_meta = src_dir / meta_name
        if src_meta.exists():
            (dst_dir / meta_name).write_bytes(src_meta.read_bytes())

    dec_cfg = src_dir / "Nemotron-Labs-Image-Tokenizer" / "config.json"
    if dec_cfg.exists():
        (dst_dir / "decoder_config.json").write_bytes(dec_cfg.read_bytes())
    dec_weights = src_dir / "Nemotron-Labs-Image-Tokenizer" / "model.safetensors"
    if dec_weights.exists() and not (dst_dir / "decoder.safetensors").exists():
        (dst_dir / "decoder.safetensors").write_bytes(dec_weights.read_bytes())

    (dst_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return ConvertSummary(
        routed_4bit_tensors=routed_count,
        shared_8bit_tensors=shared_count,
        bf16_tensors=bf16_count,
        output_dir=dst_dir,
    )


def stream_download_and_convert(
    repo_id: str,
    dst_dir: Path,
    raw_dir: Path,
    num_shards: int = 32,
) -> ConvertSummary:
    """Download and convert one shard at a time so 124 GiB raw weights never fill SSD."""
    from huggingface_hub import hf_hub_download, snapshot_download

    raw_dir.mkdir(parents=True, exist_ok=True)
    dst_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(raw_dir),
        allow_patterns=["*.json", "*.jinja", "tokenizer*", "special_tokens*"],
    )
    hf_hub_download(
        repo_id=repo_id,
        filename="Nemotron-Labs-Image-Tokenizer/model.safetensors",
        local_dir=str(raw_dir),
    )

    routed_count = 0
    shared_count = 0
    bf16_count = 0
    manifest: dict[str, Any] = {
        "format": "veystrix-render-g64-v1",
        "routed_bits": ROUTED_BITS,
        "routed_group_size": ROUTED_GROUP_SIZE,
        "shared_bits": SHARED_BITS,
        "shared_group_size": SHARED_GROUP_SIZE,
        "expert_record_bytes": EXPERT_RECORD_BYTES,
        "tensors": {},
    }

    for i in range(1, num_shards + 1):
        fname = f"model-{i:05d}-of-{num_shards:05d}.safetensors"
        shard_path = Path(
            hf_hub_download(repo_id=repo_id, filename=fname, local_dir=str(raw_dir))
        )
        r, s, b = convert_shard_file(shard_path, dst_dir, i - 1, manifest)
        routed_count += r
        shared_count += s
        bf16_count += b
        if shard_path.exists():
            shard_path.unlink()

    for meta_name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        src_meta = raw_dir / meta_name
        if src_meta.exists():
            (dst_dir / meta_name).write_bytes(src_meta.read_bytes())

    dec_cfg = raw_dir / "Nemotron-Labs-Image-Tokenizer" / "config.json"
    if dec_cfg.exists():
        (dst_dir / "decoder_config.json").write_bytes(dec_cfg.read_bytes())
    dec_weights = raw_dir / "Nemotron-Labs-Image-Tokenizer" / "model.safetensors"
    if dec_weights.exists():
        dec_weights.replace(dst_dir / "decoder.safetensors")

    (dst_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return ConvertSummary(
        routed_4bit_tensors=routed_count,
        shared_8bit_tensors=shared_count,
        bf16_tensors=bf16_count,
        output_dir=dst_dir,
    )
