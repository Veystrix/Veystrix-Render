"""Streaming block-by-block ConvRot W8A8 INT8 converter for MiniMax-H3-Image.

Converts a 94 GB BF16 tier into a ~49 GB ConvRot W8A8 INT8 tier (halving SSD I/O from 231 GB -> ~115 GB
while preserving near-BF16 fidelity via 256-dim orthogonal Sylvester Walsh-Hadamard outlier rotation).
Fuses Q/K/V (DiT + TE) and Gate/Up (TE) projections on disk for single-launch M4 Metal GEMM with zero math change.
Processes one block/layer file at a time in <2 GB peak RAM with atomic resume-safe writes.
"""

from __future__ import annotations

import gc
import json
import shutil
from pathlib import Path

import mlx.core as mx

from veystrix_render.backends.dit_h3.metal_w8a8 import hadamard_256

_DIT_LINEARS = (
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "ff.net.0.proj",
    "ff.net.2",
)
_TE_LINEARS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)

# Projection groups to fuse along output rows (bit-identical to separate per-channel W8A8 GEMMs)
_DIT_FUSIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("attn.to_qkv", ("attn.to_q", "attn.to_k", "attn.to_v")),
)
_TE_FUSIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("self_attn.qkv_proj", ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")),
    ("mlp.gate_up_proj", ("mlp.gate_proj", "mlp.up_proj")),
)


def _convrot_quantize_weight(w: mx.array, h256: mx.array) -> tuple[mx.array, mx.array]:
    """Rotate rows by orthonormal H256 and quantize per-channel to symmetric int8 + float32 scale."""
    out_dim, in_dim = int(w.shape[0]), int(w.shape[1])
    wf = w.astype(mx.float32)
    rot = (wf.reshape(-1, 256) @ h256).reshape(out_dim, in_dim)
    scale = mx.maximum(mx.max(mx.abs(rot), axis=-1) / 127.0, 1e-20).astype(mx.float32)
    wq = mx.clip(mx.round(rot / scale[:, None]), -127.0, 127.0).astype(mx.int8)
    return wq, scale


def _fuse_w8a8_groups(
    out: dict[str, mx.array],
    fusions: tuple[tuple[str, tuple[str, ...]], ...],
) -> None:
    """Concatenate quantized (weight, weight_scale[, bias]) along output dim for single-launch GEMMs."""
    prefixes = sorted({k.rsplit(src + ".weight", 1)[0] for _, srcs in fusions for src in srcs for k in out if k.endswith(src + ".weight")})
    for prefix in prefixes:
        for fused_name, src_names in fusions:
            w_keys = [f"{prefix}{s}.weight" for s in src_names]
            s_keys = [f"{prefix}{s}.weight_scale" for s in src_names]
            if not all(k in out for k in w_keys) or not all(k in out for k in s_keys):
                continue
            out[f"{prefix}{fused_name}.weight"] = mx.concatenate([out.pop(k) for k in w_keys], axis=0)
            out[f"{prefix}{fused_name}.weight_scale"] = mx.concatenate([out.pop(k) for k in s_keys], axis=0)
            b_keys = [f"{prefix}{s}.bias" for s in src_names]
            if all(k in out for k in b_keys):
                out[f"{prefix}{fused_name}.bias"] = mx.concatenate([out.pop(k) for k in b_keys], axis=0)


def _convert_file_w8a8(
    src: Path,
    dst: Path,
    linear_names: tuple[str, ...],
    fusions: tuple[tuple[str, tuple[str, ...]], ...],
    h256: mx.array,
) -> None:
    params = mx.load(str(src))
    out: dict[str, mx.array] = {}
    for k, v in params.items():
        if k.endswith(".weight") and any(k.endswith(f".{ln}.weight") or k == f"{ln}.weight" for ln in linear_names):
            arr = mx.view(v, mx.bfloat16) if v.dtype == mx.uint16 else v
            if arr.ndim == 2 and int(arr.shape[1]) % 256 == 0:
                wq, wscale = _convrot_quantize_weight(arr, h256)
                base = k[: -len(".weight")]
                out[f"{base}.weight"] = wq
                out[f"{base}.weight_scale"] = wscale
                continue
        out[k] = v
    _fuse_w8a8_groups(out, fusions)
    mx.eval(list(out.values()))
    dst.parent.mkdir(parents=True, exist_ok=True)
    # MLX save_safetensors auto-appends ".safetensors" if the path does not end with it
    tmp_dst = dst.with_name(f".{dst.stem}.tmp.safetensors")
    mx.save_safetensors(str(tmp_dst), out)
    if not tmp_dst.exists() or tmp_dst.stat().st_size == 0:
        raise RuntimeError(f"Failed to write quantized shard: {tmp_dst}")
    tmp_dst.replace(dst)
    del params, out
    gc.collect()
    mx.clear_cache()


def convert_h3_to_w8a8(src_dir: Path, dst_dir: Path, delete_source_blocks: bool = False) -> Path:
    """Stream-convert MiniMax-H3-Image-MLX-bf16 into a ~49 GB ConvRot W8A8 INT8 tier."""
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    h256 = hadamard_256()
    mx.eval(h256)

    for rel in (
        "config.json",
        "dit/core.safetensors",
        "dit/refiner.safetensors",
        "te/embed.safetensors",
        "te/visual.safetensors",
    ):
        sp = src_dir / rel
        dp = dst_dir / rel
        if sp.exists() and not dp.exists():
            dp.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sp, dp)

    for folder in ("dit/modulation", "vae", "tokenizer"):
        sp = src_dir / folder
        dp = dst_dir / folder
        if sp.exists() and not dp.exists():
            shutil.copytree(sp, dp)

    dit_blocks = sorted((src_dir / "dit" / "blocks").glob("*.safetensors"))
    for idx, sf in enumerate(dit_blocks):
        dst_file = dst_dir / "dit" / "blocks" / sf.name
        if dst_file.exists() and dst_file.stat().st_size > 0:
            print(f"[DiT {idx + 1}/{len(dit_blocks)}] Already converted -> {sf.name} (skipping)")
        else:
            print(f"[DiT {idx + 1}/{len(dit_blocks)}] ConvRot W8A8 (fused QKV) -> {sf.name}")
            _convert_file_w8a8(sf, dst_file, _DIT_LINEARS, _DIT_FUSIONS, h256)
        if delete_source_blocks and dst_file.exists() and dst_file.stat().st_size > 0:
            sf.unlink()

    (dst_dir / "dit" / "dit.json").write_text(
        json.dumps(
            {"quantized": True, "format": "w8a8_convrot", "bits": 8, "rot_group": 256, "hadamard": "sylvester", "fused_qkv": True},
            indent=2,
        ),
        encoding="utf-8",
    )

    te_layers = sorted((src_dir / "te" / "layers").glob("*.safetensors"))
    for idx, sf in enumerate(te_layers):
        dst_file = dst_dir / "te" / "layers" / sf.name
        if dst_file.exists() and dst_file.stat().st_size > 0:
            print(f"[TE  {idx + 1}/{len(te_layers)}] Already converted -> {sf.name} (skipping)")
        else:
            print(f"[TE  {idx + 1}/{len(te_layers)}] ConvRot W8A8 (fused QKV + GateUp) -> {sf.name}")
            _convert_file_w8a8(sf, dst_file, _TE_LINEARS, _TE_FUSIONS, h256)
        if delete_source_blocks and dst_file.exists() and dst_file.stat().st_size > 0:
            sf.unlink()

    (dst_dir / "te" / "te.json").write_text(
        json.dumps(
            {
                "quantized": True,
                "format": "w8a8_convrot",
                "bits": 8,
                "rot_group": 256,
                "hadamard": "sylvester",
                "fused_qkv": True,
                "fused_gate_up": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return dst_dir
