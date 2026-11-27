"""Clean-room 50-layer dense single-stream DiT and SSD layer streamer for H3-Image."""

from __future__ import annotations

import math
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from safetensors import safe_open

from veystrix_render.backends.dit_h3.config import H3DiTConfig


def apply_3d_multimodal_rope(
    x: mx.array,
    coords: mx.array,
    theta: float = 10000.0,
) -> mx.array:
    """Apply 3D multimodal RoPE to [B, H, N, D] using integer [N, 3] (t, y, x) coords."""
    _, _, _, d = x.shape
    axis_dim = (d // 6) * 2  # even dimension per axis; remainder stays unrotated
    if axis_dim == 0:
        return x

    def _rot_axis(part: mx.array, pos: mx.array) -> mx.array:
        half = part.shape[-1] // 2
        inv = 1.0 / (theta ** (mx.arange(0, half, dtype=mx.float32) / float(half)))
        ang = pos.astype(mx.float32)[:, None] * inv[None, :]
        cos = mx.cos(ang)[None, None, :, :].astype(part.dtype)
        sin = mx.sin(ang)[None, None, :, :].astype(part.dtype)
        p0 = part[..., :half]
        p1 = part[..., half:]
        return mx.concatenate([p0 * cos - p1 * sin, p1 * cos + p0 * sin], axis=-1)

    t_part = _rot_axis(x[..., :axis_dim], coords[:, 0])
    y_part = _rot_axis(x[..., axis_dim : 2 * axis_dim], coords[:, 1])
    x_part = _rot_axis(x[..., 2 * axis_dim : 3 * axis_dim], coords[:, 2])
    tail = x[..., 3 * axis_dim :]
    parts = [t_part, y_part, x_part]
    if tail.shape[-1] > 0:
        parts.append(tail)
    return mx.concatenate(parts, axis=-1)


class H3DiTBlock(nn.Module):
    """Single-stream dense DiT transformer block (BF16 on SSD, streamed per layer)."""

    def __init__(self, cfg: H3DiTConfig) -> None:
        super().__init__()
        h = cfg.hidden_size
        self.num_heads = cfg.num_attention_heads
        self.head_dim = cfg.head_dim
        self.scale = self.head_dim ** -0.5
        self.rope_theta = cfg.rope_theta

        self.adaLN = nn.Linear(h, 6 * h, bias=True)
        self.norm1 = nn.RMSNorm(h, eps=cfg.norm_eps)
        self.qkv = nn.Linear(h, 3 * h, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=cfg.norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=cfg.norm_eps)
        self.proj = nn.Linear(h, h, bias=False)

        self.norm2 = nn.RMSNorm(h, eps=cfg.norm_eps)
        self.gate_proj = nn.Linear(h, cfg.ffn_hidden_size, bias=False)
        self.up_proj = nn.Linear(h, cfg.ffn_hidden_size, bias=False)
        self.down_proj = nn.Linear(cfg.ffn_hidden_size, h, bias=False)

    def __call__(
        self,
        x: mx.array,
        cond: mx.array,
        coords: mx.array,
    ) -> mx.array:
        b, n, c = x.shape
        mods = nn.silu(cond)
        chunks = self.adaLN(mods).reshape(b, 1, 6, c)
        shift_msa = chunks[:, :, 0, :]
        scale_msa = chunks[:, :, 1, :]
        gate_msa = chunks[:, :, 2, :]
        shift_mlp = chunks[:, :, 3, :]
        scale_mlp = chunks[:, :, 4, :]
        gate_mlp = chunks[:, :, 5, :]

        h = self.norm1(x) * (1.0 + scale_msa) + shift_msa
        qkv = self.qkv(h).reshape(b, n, 3, self.num_heads, self.head_dim)
        q = self.q_norm(qkv[:, :, 0]).transpose(0, 2, 1, 3)
        k = self.k_norm(qkv[:, :, 1]).transpose(0, 2, 1, 3)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)

        q = apply_3d_multimodal_rope(q, coords, theta=self.rope_theta)
        k = apply_3d_multimodal_rope(k, coords, theta=self.rope_theta)

        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        attn_out = self.proj(attn.transpose(0, 2, 1, 3).reshape(b, n, c))
        x = x + gate_msa * attn_out

        h2 = self.norm2(x) * (1.0 + scale_mlp) + shift_mlp
        mlp_out = self.down_proj(nn.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + gate_mlp * mlp_out


class H3DiTResidentHead(nn.Module):
    """Small FP32 resident embeddings, timestep MLP, and output projection."""

    def __init__(self, cfg: H3DiTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden_size
        self.img_in = nn.Linear(cfg.patch_dim, h, bias=True)
        self.txt_in = nn.Linear(cfg.text_hidden_size, h, bias=True)
        self.time_fc1 = nn.Linear(256, h, bias=True)
        self.time_fc2 = nn.Linear(h, h, bias=True)
        self.final_norm = nn.RMSNorm(h, eps=cfg.norm_eps)
        self.final_adaLN = nn.Linear(h, 2 * h, bias=True)
        self.final_out = nn.Linear(h, cfg.patch_dim, bias=True)

    def embed_timestep(self, timestep: float) -> mx.array:
        """Compute sinusoidal + MLP timestep embedding [1, hidden_size] in FP32."""
        half = 128
        freqs = mx.exp(
            -math.log(10000.0) * mx.arange(0, half, dtype=mx.float32) / float(half)
        )
        args = mx.array([float(timestep) * 1000.0], dtype=mx.float32)[:, None] * freqs[None, :]
        emb = mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)
        return self.time_fc2(nn.silu(self.time_fc1(emb)))

    def project_inputs(
        self,
        img_patches: mx.array,
        text_embeds: mx.array,
        ref_patches: mx.array | None,
    ) -> tuple[mx.array, mx.array, mx.array | None]:
        """Project FP32/BF16 input tokens to DiT hidden_size in BF16."""
        img_h = self.img_in(img_patches.astype(mx.float32)).astype(mx.bfloat16)
        txt_h = self.txt_in(text_embeds.astype(mx.float32)).astype(mx.bfloat16)
        ref_h = (
            self.img_in(ref_patches.astype(mx.float32)).astype(mx.bfloat16)
            if ref_patches is not None
            else None
        )
        return img_h, txt_h, ref_h

    def project_output(self, img_hidden: mx.array, cond: mx.array) -> mx.array:
        """Project final image hidden tokens back to patch_dim in FP32."""
        b, _, c = img_hidden.shape
        mods = self.final_adaLN(nn.silu(cond.astype(mx.float32))).reshape(b, 1, 2, c)
        shift = mods[:, :, 0, :]
        scale = mods[:, :, 1, :]
        h = self.final_norm(img_hidden.astype(mx.float32)) * (1.0 + scale) + shift
        return self.final_out(h)

    @classmethod
    def from_pretrained(cls, model_dir: Path, cfg: H3DiTConfig) -> H3DiTResidentHead:
        head = cls(cfg)
        sf_path = model_dir / "resident_head.safetensors"
        if sf_path.exists():
            weights = []
            with safe_open(str(sf_path), framework="numpy") as f:
                for k in f.keys():
                    arr = mx.array(f.get_tensor(k))
                    if arr.dtype == mx.uint16:
                        arr = mx.view(arr, mx.bfloat16)
                    weights.append((k, arr.astype(mx.float32)))
            if weights:
                head.load_weights(weights, strict=False)
                mx.eval(head.parameters())
        return head


class LayerStreamLoader:
    """Streams layer_00..layer_49.safetensors off SSD with 1-layer single-thread prefetch."""

    def __init__(
        self,
        model_dir: Path,
        cfg: H3DiTConfig,
        prefetch: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.cfg = cfg
        self.prefetch = bool(prefetch)
        # Hard rule: at most 1 background I/O thread for double-buffered layer prefetch.
        self._executor = ThreadPoolExecutor(max_workers=1) if self.prefetch else None
        self._pending: dict[int, Future[H3DiTBlock]] = {}
        self._lock = threading.Lock()

    def _load_layer_sync(self, layer_idx: int) -> H3DiTBlock:
        block = H3DiTBlock(self.cfg)
        sf_path = self.model_dir / f"layer_{layer_idx:02d}.safetensors"
        if sf_path.exists():
            weights: list[tuple[str, mx.array]] = []
            with safe_open(str(sf_path), framework="numpy") as f:
                for k in f.keys():
                    arr = mx.array(f.get_tensor(k))
                    if arr.dtype == mx.uint16:
                        arr = mx.view(arr, mx.bfloat16)
                    weights.append((k, arr.astype(mx.bfloat16)))
            if weights:
                block.load_weights(weights, strict=False)
                mx.eval(block.parameters())
        else:
            block.set_dtype(mx.bfloat16)
            mx.eval(block.parameters())
        return block

    def schedule_prefetch(self, layer_idx: int) -> None:
        if not self.prefetch or self._executor is None or layer_idx >= self.cfg.num_layers:
            return
        with self._lock:
            if layer_idx not in self._pending:
                self._pending[layer_idx] = self._executor.submit(self._load_layer_sync, layer_idx)

    def acquire_layer(self, layer_idx: int) -> H3DiTBlock:
        fut: Future[H3DiTBlock] | None = None
        with self._lock:
            fut = self._pending.pop(layer_idx, None)
        if fut is not None:
            return fut.result()
        return self._load_layer_sync(layer_idx)

    def close(self) -> None:
        with self._lock:
            for fut in self._pending.values():
                fut.cancel()
            self._pending.clear()
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None
