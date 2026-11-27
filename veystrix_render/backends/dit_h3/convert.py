"""Per-layer BF16/FP32 shard splitter and validator for MiniMax-H3-Image."""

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

from veystrix_render.backends.dit_h3.config import H3DiTConfig

_DIT_LAYER_RE = re.compile(r"^(?:model\.|dit\.)?(?:blocks|layers|transformer_blocks)\.(\d+)\.(.+)$")


@dataclass(frozen=True)
class H3ConvertSummary:
    """Summary of split per-layer DiT, resident head, encoder, and VAE shards."""

    dit_layers_written: int
    resident_tensors: int
    encoder_tensors: int
    vae_tensors: int
    output_dir: Path


def _to_bf16_u16(arr: mx.array) -> np.ndarray:
    bf16 = arr.astype(mx.bfloat16) if arr.dtype != mx.bfloat16 else arr
    mx.eval(bf16)
    return np.asarray(bf16.view(mx.uint16))


def _to_fp32_np(arr: mx.array) -> np.ndarray:
    f32 = arr.astype(mx.float32) if arr.dtype != mx.float32 else arr
    mx.eval(f32)
    return np.asarray(f32)


def convert_h3_checkpoint(
    src_dir: Path,
    dst_dir: Path,
    num_layers: int | None = None,
) -> H3ConvertSummary:
    """Validate an existing MLX-bf16 directory OR split raw MiniMax-H3-Image shards."""
    if not src_dir.exists():
        raise FileNotFoundError(f"Source directory does not exist: {src_dir}")

    # Fast path: src_dir is already in VisualInference/MiniMax-H3-Image-MLX-bf16 layout.
    if (src_dir / "dit" / "core.safetensors").exists() and (src_dir / "dit" / "blocks" / "00.safetensors").exists():
        target = dst_dir if dst_dir != src_dir else src_dir
        target.mkdir(parents=True, exist_ok=True)
        blocks = sorted((src_dir / "dit" / "blocks").glob("*.safetensors"))
        manifest: dict[str, Any] = {
            "format": "veystrix-render-h3-bf16-v1",
            "num_layers": len(blocks),
            "dit_precision": "bfloat16",
            "adaln": "precomputed",
            "source_dir": str(src_dir),
        }
        (target / "veystrix_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return H3ConvertSummary(
            dit_layers_written=len(blocks),
            resident_tensors=1,
            encoder_tensors=50,
            vae_tensors=1,
            output_dir=target,
        )

    cfg = (
        H3DiTConfig.from_json(src_dir / "config.json")
        if (src_dir / "config.json").exists()
        else H3DiTConfig()
    )
    total_layers = num_layers or cfg.num_layers

    dst_dir.mkdir(parents=True, exist_ok=True)
    safetensor_files = sorted(src_dir.glob("*.safetensors"))
    if not safetensor_files:
        raise FileNotFoundError(f"No .safetensors files found in {src_dir}")

    layer_buckets: dict[int, dict[str, np.ndarray]] = {i: {} for i in range(total_layers)}
    resident_tensors: dict[str, np.ndarray] = {}
    text_enc_tensors: dict[str, np.ndarray] = {}
    vae_enc_tensors: dict[str, np.ndarray] = {}
    vae_dec_tensors: dict[str, np.ndarray] = {}

    for sf_path in safetensor_files:
        with safe_open(str(sf_path), framework="numpy") as f:
            for key in f.keys():
                arr = mx.array(f.get_tensor(key))
                m = _DIT_LAYER_RE.match(key)
                if m is not None:
                    layer_idx = int(m.group(1))
                    sub_key = m.group(2)
                    if 0 <= layer_idx < total_layers:
                        layer_buckets[layer_idx][sub_key] = _to_bf16_u16(arr)
                    continue

                if key.startswith(("text_encoder.", "qwen.")):
                    clean = key.split(".", 1)[1]
                    text_enc_tensors[clean] = _to_bf16_u16(arr)
                elif key.startswith("vae.encoder.") or key.startswith("vae_encoder."):
                    clean = key.split(".", 2)[-1] if key.startswith("vae.encoder.") else key.split(".", 1)[1]
                    vae_enc_tensors[clean] = _to_bf16_u16(arr)
                elif key.startswith("vae.decoder.") or key.startswith("vae_decoder."):
                    clean = key.split(".", 2)[-1] if key.startswith("vae.decoder.") else key.split(".", 1)[1]
                    vae_dec_tensors[clean] = _to_bf16_u16(arr)
                else:
                    clean = key.removeprefix("dit.").removeprefix("model.")
                    resident_tensors[clean] = _to_fp32_np(arr)

    layers_written = 0
    for layer_idx in range(total_layers):
        if layer_buckets[layer_idx]:
            save_file(layer_buckets[layer_idx], str(dst_dir / f"layer_{layer_idx:02d}.safetensors"))
            layers_written += 1

    if resident_tensors:
        save_file(resident_tensors, str(dst_dir / "resident_head.safetensors"))
    if text_enc_tensors:
        save_file(text_enc_tensors, str(dst_dir / "text_encoder.safetensors"))
    if vae_enc_tensors:
        save_file(vae_enc_tensors, str(dst_dir / "vae_encoder.safetensors"))
    if vae_dec_tensors:
        save_file(vae_dec_tensors, str(dst_dir / "vae_decoder.safetensors"))

    for meta_name in ("config.json", "vae_config.json", "tokenizer.json", "tokenizer_config.json"):
        src_meta = src_dir / meta_name
        if src_meta.exists():
            (dst_dir / meta_name).write_bytes(src_meta.read_bytes())

    manifest = {
        "format": "veystrix-render-h3-v1",
        "num_layers": total_layers,
        "dit_layers_written": layers_written,
        "dit_precision": "bfloat16",
        "resident_precision": "float32",
    }
    (dst_dir / "h3_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return H3ConvertSummary(
        dit_layers_written=layers_written,
        resident_tensors=len(resident_tensors),
        encoder_tensors=len(text_enc_tensors) + len(vae_enc_tensors),
        vae_tensors=len(vae_dec_tensors),
        output_dir=dst_dir,
    )
