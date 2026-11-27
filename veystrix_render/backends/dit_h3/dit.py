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
    axis_dim = (d // 6) * 2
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
        inner = cfg.attn_inner_dim
        self.num_heads = cfg.num_attention_heads
        self.head_dim = cfg.head_dim
        self.scale = self.head_dim ** -0.5
        self.rope_theta = cfg.rope_theta

        self.norm1 = nn.RMSNorm(h, eps=cfg.norm_eps)
        self.to_q = nn.Linear(h, inner, bias=False)
        self.to_k = nn.Linear(h, inner, bias=False)
        self.to_v = nn.Linear(h, inner, bias=False)
        self.norm_q = nn.RMSNorm(self.head_dim, eps=cfg.norm_eps)
        self.norm_k = nn.RMSNorm(self.head_dim, eps=cfg.norm_eps)
        self.to_out = nn.Linear(inner, h, bias=False)

        self.norm2 = nn.RMSNorm(h, eps=cfg.norm_eps)
        self.ff_proj = nn.Linear(h, cfg.ffn_hidden_size * 2, bias=False)
        self.ff_out = nn.Linear(cfg.ffn_hidden_size, h, bias=False)

        self.mod_table: mx.array | None = None  # [7, 2, 6, hidden_size] BF16

    def __call__(
        self,
        x: mx.array,
        coords: mx.array,
        step_idx: int = 0,
        n_img: int | None = None,
    ) -> mx.array:
        b, n, c = x.shape
        if self.mod_table is not None:
            # Precomputed AdaLN table: [7, 2, 6, C] -> select step_idx, stream 0 (img) & 1 (txt).
            img_mod = self.mod_table[step_idx, 0]  # [6, C]
            txt_mod = self.mod_table[step_idx, 1]  # [6, C]
            if n_img is not None and 0 < n_img < n:
                img_s = mx.broadcast_to(img_mod[:, None, :], (6, n_img, c))
                txt_s = mx.broadcast_to(txt_mod[:, None, :], (6, n - n_img, c))
                mods = mx.concatenate([img_s, txt_s], axis=1)
            else:
                mods = mx.broadcast_to(img_mod[:, None, :], (6, n, c))
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                mods[0][None],
                mods[1][None],
                mods[2][None],
                mods[3][None],
                mods[4][None],
                mods[5][None],
            )
        else:
            zeros = mx.zeros((1, 1, c), dtype=x.dtype)
            ones = mx.ones((1, 1, c), dtype=x.dtype)
            shift_msa = shift_mlp = zeros
            scale_msa = scale_mlp = zeros
            gate_msa = gate_mlp = ones

        h = self.norm1(x) * (1.0 + scale_msa) + shift_msa
        q = self.norm_q(self.to_q(h).reshape(b, n, self.num_heads, self.head_dim)).transpose(0, 2, 1, 3)
        k = self.norm_k(self.to_k(h).reshape(b, n, self.num_heads, self.head_dim)).transpose(0, 2, 1, 3)
        v = self.to_v(h).reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        q = apply_3d_multimodal_rope(q, coords, theta=self.rope_theta)
        k = apply_3d_multimodal_rope(k, coords, theta=self.rope_theta)

        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        attn_out = self.to_out(attn.transpose(0, 2, 1, 3).reshape(b, n, self.num_heads * self.head_dim))
        x = x + gate_msa * attn_out

        h2 = self.norm2(x) * (1.0 + scale_mlp) + shift_mlp
        gate_up = self.ff_proj(h2)
        up, gate = mx.split(gate_up, 2, axis=-1)
        mlp_out = self.ff_out(up * nn.silu(gate))
        return x + gate_mlp * mlp_out


class H3TokenRefiner(nn.Module):
    """2-layer token refiner for text conditioning tokens (dit/refiner.safetensors)."""

    def __init__(self, cfg: H3DiTConfig) -> None:
        super().__init__()
        self.blocks = [H3DiTBlock(cfg) for _ in range(2)]
        self.final_norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)

    def __call__(self, x: mx.array, coords: mx.array) -> mx.array:
        for blk in self.blocks:
            x = blk(x, coords)
        return self.final_norm(x)


class H3DiTResidentHead(nn.Module):
    """Small FP32/BF16 resident embeddings, timestep MLP, refiner, and 6 PDD output heads."""

    def __init__(self, cfg: H3DiTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden_size
        self.proj_in = nn.Linear(cfg.patch_dim, h, bias=True)
        self.context_embedder = nn.Linear(cfg.text_hidden_size, h, bias=True)
        self.time_fc1 = nn.Linear(256, h, bias=True)
        self.time_fc2 = nn.Linear(h, h // 2, bias=True)
        self.norm_out_norm = nn.RMSNorm(h, eps=cfg.norm_eps)
        self.norm_out_linear = nn.Linear(h // 2, 2 * h, bias=True)
        self.pdd_proj_out = [nn.Linear(h, cfg.patch_dim, bias=True) for _ in range(6)]
        self.norm_out_table: mx.array | None = None  # [7, 2, 5376] BF16
        self.refiner: H3TokenRefiner | None = None

    def embed_timestep(self, timestep: float) -> mx.array:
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
        text_coords: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array | None]:
        img_h = self.proj_in(img_patches.astype(mx.float32)).astype(mx.bfloat16)
        txt_h = self.context_embedder(text_embeds.astype(mx.bfloat16))
        if self.refiner is not None:
            txt_h = self.refiner(txt_h, text_coords)
        ref_h = (
            self.proj_in(ref_patches.astype(mx.float32)).astype(mx.bfloat16)
            if ref_patches is not None
            else None
        )
        return img_h, txt_h, ref_h

    def project_output(self, img_hidden: mx.array, cond: mx.array, step_idx: int) -> mx.array:
        b, _, c = img_hidden.shape
        if self.norm_out_table is not None:
            shift = self.norm_out_table[step_idx, 0].astype(mx.float32).reshape(1, 1, c)
            scale = self.norm_out_table[step_idx, 1].astype(mx.float32).reshape(1, 1, c)
        else:
            mods = self.norm_out_linear(nn.silu(cond.astype(mx.float32))).reshape(b, 1, 2, c)
            shift = mods[:, :, 0, :]
            scale = mods[:, :, 1, :]
        h = self.norm_out_norm(img_hidden.astype(mx.float32)) * (1.0 + scale) + shift
        return self.pdd_proj_out[step_idx](h)

    @classmethod
    def from_pretrained(cls, model_dir: Path, cfg: H3DiTConfig) -> H3DiTResidentHead:
        head = cls(cfg)
        core_path = model_dir / "dit" / "core.safetensors"
        if not core_path.exists():
            core_path = model_dir / "resident_head.safetensors"

        if core_path.exists():
            raw = mx.load(str(core_path))
            weights: list[tuple[str, mx.array]] = []
            for k, arr in raw.items():
                if arr.dtype == mx.uint16:
                    arr = mx.view(arr, mx.bfloat16)
                mapped = (
                    k.replace("time_embedder.linear_1.", "time_fc1.")
                    .replace("time_embedder.linear_2.", "time_fc2.")
                    .replace("norm_out.norm.", "norm_out_norm.")
                    .replace("norm_out.linear.", "norm_out_linear.")
                )
                weights.append((mapped, arr.astype(mx.float32)))
            if weights:
                head.load_weights(weights, strict=False)
                mx.eval(head.parameters())

        norm_out_mod = model_dir / "dit" / "modulation" / "norm_out.safetensors"
        if norm_out_mod.exists():
            raw_mod = mx.load(str(norm_out_mod))
            if "table" in raw_mod:
                arr = raw_mod["table"]
                head.norm_out_table = (
                    mx.view(arr, mx.bfloat16) if arr.dtype == mx.uint16 else arr.astype(mx.bfloat16)
                )
                mx.eval(head.norm_out_table)

        refiner_path = model_dir / "dit" / "refiner.safetensors"
        if refiner_path.exists():
            ref = H3TokenRefiner(cfg)
            raw_ref = mx.load(str(refiner_path))
            r_weights: list[tuple[str, mx.array]] = []
            for k, arr in raw_ref.items():
                mk = (
                    k.removeprefix("token_refiner.")
                    .replace("refiner_blocks.", "blocks.")
                    .replace(".attn.to_q.", ".to_q.")
                    .replace(".attn.to_k.", ".to_k.")
                    .replace(".attn.to_v.", ".to_v.")
                    .replace(".attn.norm_q.", ".norm_q.")
                    .replace(".attn.norm_k.", ".norm_k.")
                    .replace(".attn.to_out.0.", ".to_out.")
                    .replace(".ff.net.0.proj.", ".ff_proj.")
                    .replace(".ff.net.2.", ".ff_out.")
                )
                if arr.dtype == mx.uint16:
                    arr = mx.view(arr, mx.bfloat16)
                r_weights.append((mk, arr.astype(mx.bfloat16)))
            ref.load_weights(r_weights, strict=False)
            mx.eval(ref.parameters())
            head.refiner = ref

        return head


class LayerStreamLoader:
    """Streams BF16 DiT blocks + precomputed AdaLN tables with 1-layer single-thread prefetch."""

    def __init__(
        self,
        model_dir: Path,
        cfg: H3DiTConfig,
        prefetch: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.cfg = cfg
        self.prefetch = bool(prefetch)
        self._executor = ThreadPoolExecutor(max_workers=1) if self.prefetch else None
        self._pending: dict[int, Future[H3DiTBlock]] = {}
        self._lock = threading.Lock()

    def _load_layer_sync(self, layer_idx: int) -> H3DiTBlock:
        block = H3DiTBlock(self.cfg)
        sf_path = self.model_dir / "dit" / "blocks" / f"{layer_idx:02d}.safetensors"
        if not sf_path.exists():
            sf_path = self.model_dir / f"layer_{layer_idx:02d}.safetensors"

        if sf_path.exists():
            prefix = f"transformer_blocks.{layer_idx}."
            raw_blk = mx.load(str(sf_path))
            weights: list[tuple[str, mx.array]] = []
            for k, arr in raw_blk.items():
                mk = (
                    k.removeprefix(prefix)
                    .replace("attn.to_q.", "to_q.")
                    .replace("attn.to_k.", "to_k.")
                    .replace("attn.to_v.", "to_v.")
                    .replace("attn.norm_q.", "norm_q.")
                    .replace("attn.norm_k.", "norm_k.")
                    .replace("attn.to_out.0.", "to_out.")
                    .replace("ff.net.0.proj.", "ff_proj.")
                    .replace("ff.net.2.", "ff_out.")
                )
                if arr.dtype == mx.uint16:
                    arr = mx.view(arr, mx.bfloat16)
                weights.append((mk, arr.astype(mx.bfloat16)))
            if weights:
                block.load_weights(weights, strict=False)
                mx.eval(block.parameters())
        else:
            block.set_dtype(mx.bfloat16)
            mx.eval(block.parameters())

        mod_path = self.model_dir / "dit" / "modulation" / f"{layer_idx:02d}.safetensors"
        if mod_path.exists():
            raw_mod = mx.load(str(mod_path))
            if "table" in raw_mod:
                arr = raw_mod["table"]
                block.mod_table = (
                    mx.view(arr, mx.bfloat16) if arr.dtype == mx.uint16 else arr.astype(mx.bfloat16)
                )
                mx.eval(block.mod_table)
        return block

    def schedule_prefetch(self, layer_idx: int) -> None:
        if not self.prefetch or self._executor is None or layer_idx >= self.cfg.num_layers:
            return
        with self._lock:
            if layer_idx not in self._pending:
                self._pending[layer_idx] = self._executor.submit(self._load_layer_sync, layer_idx)

    def acquire_layer(self, layer_idx: int) -> H3DiTBlock:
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
