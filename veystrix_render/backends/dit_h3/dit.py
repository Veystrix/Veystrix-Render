"""High-speed 50-layer single-stream DiT with double-buffered GPU pipelining and zero-copy I/O."""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any, Callable

import mlx.core as mx
import numpy as np

from veystrix_render.backends.dit_h3.config import H3DiTConfig
from veystrix_render.backends.dit_h3.fast_io import SafetensorsPrefetcher
from veystrix_render.backends.dit_h3.ops import (
    BF16,
    F32,
    apply_rope_dit,
    arrays,
    linear,
    modulate_affine,
    qlinear,
    rms_norm_torch,
    swiglu,
)

ROPE_FREQ = 16
ROPE_THETA = 10000.0
DIT_EPS = 1e-5
NUM_REFINER = 2
_LINEARS = (
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "ff.net.0.proj",
    "ff.net.2",
)
_NORMS = ("norm1.weight", "norm2.weight", "attn.norm_q.weight", "attn.norm_k.weight")


def _compile_opt(fn):
    c = getattr(mx, "compile", None)
    if callable(c):
        try:
            return c(fn)
        except Exception:
            return fn
    return fn


_swiglu_compiled = _compile_opt(swiglu)
_rope_compiled = _compile_opt(apply_rope_dit)


def _select_rows(ids: mx.array, table: mx.array, rows: tuple[int, ...]) -> mx.array:
    value = table[rows[-1]]
    for r in reversed(rows[:-1]):
        value = mx.where(ids == r, table[r], value)
    return value


@cache
def _shift_kernel(rows: tuple[int, ...]):
    return _compile_opt(
        lambda x, ids, scale, shift: x * (1.0 + _select_rows(ids, scale, rows)) + _select_rows(ids, shift, rows)
    )


@cache
def _gated_add_kernel(rows: tuple[int, ...]):
    return _compile_opt(
        lambda x, y, ids, gate: x + y * _select_rows(ids, gate, rows)
    )


def _build_segment_index(block_runs: list[tuple[int, int, int]]) -> tuple[mx.array, tuple[int, ...]]:
    ids = np.concatenate([np.full(e - s, c, dtype=np.int32) for s, e, c in block_runs])
    rows = tuple(sorted({c for _, _, c in block_runs}))
    return mx.array(ids[:, None]), rows


def _as_bf16(v: mx.array) -> mx.array:
    return mx.view(v, BF16) if v.dtype == mx.uint16 else v


def _cast_tree(tree: Any, dtype) -> Any:
    if dtype == BF16:
        return tree
    if isinstance(tree, dict):
        return {k: _cast_tree(v, dtype) for k, v in tree.items()}
    if isinstance(tree, mx.array) and tree.dtype in (BF16, F32, mx.float16):
        return tree.astype(dtype)
    return tree


def _extract_block_fast(
    params: dict[str, mx.array],
    prefix: str,
    quant: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """O(1) direct key extraction supporting fused QKV and standard linear layouts."""
    if prefix and f"{prefix}norm1.weight" not in params:
        prefix = ""
    out: dict[str, Any] = {}
    is_quant = bool(quant and quant.get("quantized"))
    candidates = ("attn.to_qkv",) + _LINEARS
    for name in candidates:
        w_key = f"{prefix}{name}.weight"
        if w_key not in params:
            continue
        layer: dict[str, Any] = {"weight": _as_bf16(params[w_key])}
        b_key = f"{prefix}{name}.bias"
        if b_key in params:
            layer["bias"] = _as_bf16(params[b_key])
        ws_key = f"{prefix}{name}.weight_scale"
        if ws_key in params:
            layer["weight_scale"] = params[ws_key]
        elif is_quant:
            s_key = f"{prefix}{name}.scales"
            if s_key in params:
                layer["scales"] = _as_bf16(params[s_key])
                layer["biases"] = _as_bf16(params[f"{prefix}{name}.biases"])
                q = (quant or {}).get("per_layer", {}).get(name, quant or {})
                layer["bits"] = int(q.get("bits", 8))
                layer["group_size"] = int(q.get("group_size", 64))
        out[name] = layer
    for name in _NORMS:
        out[name] = _as_bf16(params[f"{prefix}{name}"])
    return out


def rope_tables(
    position_ids: np.ndarray,
    head_dim: int = 128,
    dtype=BF16,
    theta: float = ROPE_THETA,
) -> tuple[mx.array, mx.array]:
    """Precompute 3-axis rotary (cos, sin) tables once per image."""
    rope_freq = ROPE_FREQ if head_dim >= 96 else max(1, head_dim // 6)
    inv_freq = (
        np.float32(1.0)
        / np.power(
            np.float32(theta),
            np.arange(0, 2 * rope_freq, 2, dtype=np.float32) / np.float32(2 * rope_freq),
        )
    ).astype(np.float32)
    pos = position_ids.astype(np.float32)
    freqs = (pos[:, :, None] * inv_freq[None, None, :]).astype(np.float32)
    freqs = freqs.reshape(len(pos), -1)
    freqs = np.concatenate([freqs, freqs], axis=-1)
    f64 = freqs.astype(np.float64)
    cos = mx.array(np.cos(f64).astype(np.float32)).astype(dtype)
    sin = mx.array(np.sin(f64).astype(np.float32)).astype(dtype)
    return cos, sin


def _attention(
    x: mx.array,
    w: dict[str, Any],
    heads: int,
    head_dim: int,
    cos: mx.array | None = None,
    sin: mx.array | None = None,
    fast_math: bool = False,
) -> mx.array:
    n = x.shape[0]
    if "attn.to_qkv" in w:
        qkv = qlinear(x, w["attn.to_qkv"])
        q, k, v = mx.split(qkv, 3, axis=-1)
        q = q.reshape(n, heads, head_dim)
        k = k.reshape(n, heads, head_dim)
        v = v.reshape(n, heads, head_dim)
    else:
        wq, wk, wv = w["attn.to_q"], w["attn.to_k"], w["attn.to_v"]
        if "weight_scale" in wq and "weight_scale" in wk and "weight_scale" in wv:
            from veystrix_render.backends.dit_h3.metal_w8a8 import (
                rotate_quantize_activations,
                w8a8_matmul_prequant,
            )

            xq, rs = rotate_quantize_activations(x)
            q = w8a8_matmul_prequant(xq, rs, wq["weight"], wq["weight_scale"], x.dtype, wq.get("bias")).reshape(n, heads, head_dim)
            k = w8a8_matmul_prequant(xq, rs, wk["weight"], wk["weight_scale"], x.dtype, wk.get("bias")).reshape(n, heads, head_dim)
            v = w8a8_matmul_prequant(xq, rs, wv["weight"], wv["weight_scale"], x.dtype, wv.get("bias")).reshape(n, heads, head_dim)
        else:
            q = qlinear(x, wq).reshape(n, heads, head_dim)
            k = qlinear(x, wk).reshape(n, heads, head_dim)
            v = qlinear(x, wv).reshape(n, heads, head_dim)
    q = rms_norm_torch(q, w["attn.norm_q.weight"], DIT_EPS, fast_math=fast_math)
    k = rms_norm_torch(k, w["attn.norm_k.weight"], DIT_EPS, fast_math=fast_math)
    if cos is not None and sin is not None:
        q = _rope_compiled(q, cos, sin)
        k = _rope_compiled(k, cos, sin)
    o = mx.fast.scaled_dot_product_attention(
        q.transpose(1, 0, 2)[None],
        k.transpose(1, 0, 2)[None],
        v.transpose(1, 0, 2)[None],
        scale=head_dim**-0.5,
    )
    o = o[0].transpose(1, 0, 2).reshape(n, heads * head_dim)
    return qlinear(o, w["attn.to_out.0"])


def _feed_forward(x: mx.array, w: dict[str, Any]) -> mx.array:
    h = qlinear(x, w["ff.net.0.proj"])
    value, gate = mx.split(h, 2, axis=-1)
    return qlinear(_swiglu_compiled(value, gate), w["ff.net.2"])


def transformer_block_forward(
    h: mx.array,
    w: dict[str, Any],
    seg: tuple[mx.array, tuple[int, ...]] | None,
    mod_stack: mx.array | None,
    cos: mx.array,
    sin: mx.array,
    heads: int,
    head_dim: int,
    fast_math: bool = False,
) -> mx.array:
    """Single-stream DiT block with one-pass compiled segment AdaLN + gated residual (zero concat)."""
    norm1 = rms_norm_torch(h, w["norm1.weight"], DIT_EPS, fast_math=fast_math)
    if mod_stack is not None and seg is not None:
        ids, rows = seg
        shift_k = _shift_kernel(rows)
        gate_k = _gated_add_kernel(rows)
        n1 = shift_k(norm1, ids, mod_stack[:, 1], mod_stack[:, 0])
        h = gate_k(h, _attention(n1, w, heads, head_dim, cos, sin, fast_math=fast_math), ids, mod_stack[:, 2])
        norm2 = rms_norm_torch(h, w["norm2.weight"], DIT_EPS, fast_math=fast_math)
        n2 = shift_k(norm2, ids, mod_stack[:, 4], mod_stack[:, 3])
        return gate_k(h, _feed_forward(n2, w), ids, mod_stack[:, 5])
    h = h + _attention(norm1, w, heads, head_dim, cos, sin, fast_math=fast_math)
    return h + _feed_forward(rms_norm_torch(h, w["norm2.weight"], DIT_EPS, fast_math=fast_math), w)


def refiner_block_forward(
    h: mx.array,
    w: dict[str, Any],
    heads: int,
    head_dim: int,
    fast_math: bool = False,
) -> mx.array:
    h = h + _attention(rms_norm_torch(h, w["norm1.weight"], DIT_EPS, fast_math=fast_math), w, heads, head_dim, fast_math=fast_math)
    return h + _feed_forward(rms_norm_torch(h, w["norm2.weight"], DIT_EPS, fast_math=fast_math), w)


class H3DiT:
    """Streaming or resident MiniMax-H3-Image DiT with background preadv + double-buffered async_eval."""

    def __init__(
        self,
        model_dir: Path,
        cfg: H3DiTConfig,
        stream: bool | None = None,
        prefetch: bool = True,
        resident_blocks: int = 0,
        fast_math: bool = True,
        dtype=BF16,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.dit_dir = self.model_dir / "dit"
        self.cfg = cfg
        self.dtype = dtype
        self.prefetch = bool(prefetch)
        self.fast_math = bool(fast_math)

        meta_path = self.dit_dir / "dit.json"
        self.meta: dict[str, Any] = (
            json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        )

        self._block_paths: list[Path] = []
        for i in range(cfg.num_layers):
            p = self.dit_dir / "blocks" / f"{i:02d}.safetensors"
            if not p.exists():
                p = self.model_dir / f"layer_{i:02d}.safetensors"
            self._block_paths.append(p)

        core_path = self.dit_dir / "core.safetensors"
        if not core_path.exists():
            core_path = self.model_dir / "resident_head.safetensors"

        h = cfg.hidden_size
        pdim = cfg.patch_dim
        if core_path.exists():
            core = mx.load(str(core_path))

            def _get(k: str, shape: tuple[int, ...], dt, ones: bool = False) -> mx.array:
                if k in core:
                    return _as_bf16(core[k]).astype(dt)
                return mx.ones(shape, dtype=dt) if ones else mx.zeros(shape, dtype=dt)

            self.proj_in = (
                _get("proj_in.weight", (h, pdim), F32),
                _get("proj_in.bias", (h,), F32),
            )
            self.context_embedder = (
                _get("context_embedder.weight", (h, cfg.text_hidden_size), dtype),
                _get("context_embedder.bias", (h,), dtype),
            )
            self.norm_out_weight = _get("norm_out.norm.weight", (h,), dtype, ones=True)
            self.heads = [
                (
                    _get(f"pdd_proj_out.{i}.weight", (pdim, h), F32),
                    _get(f"pdd_proj_out.{i}.bias", (pdim,), F32),
                )
                for i in range(6)
            ]
        else:
            self.proj_in = (mx.zeros((h, pdim), dtype=F32), mx.zeros((h,), dtype=F32))
            self.context_embedder = (
                mx.zeros((h, cfg.text_hidden_size), dtype=dtype),
                mx.zeros((h,), dtype=dtype),
            )
            self.norm_out_weight = mx.ones((h,), dtype=dtype)
            self.heads = [
                (mx.zeros((pdim, h), dtype=F32), mx.zeros((pdim,), dtype=F32)) for _ in range(6)
            ]

        mod_out_path = self.dit_dir / "modulation" / "norm_out.safetensors"
        if mod_out_path.exists():
            mod_out = mx.load(str(mod_out_path))
            self.norm_out_table: mx.array | None = _as_bf16(mod_out["table"]).astype(dtype)
            if "timesteps" in mod_out:
                self.timesteps = np.array(mod_out["timesteps"]).astype(np.float32)
            else:
                from veystrix_render.backends.dit_h3.layout import REFERENCE_T, sampling_grid

                t_grid, _ = sampling_grid()
                self.timesteps = np.concatenate([t_grid, np.array([REFERENCE_T], dtype=np.float32)])
        else:
            self.norm_out_table = None
            from veystrix_render.backends.dit_h3.layout import REFERENCE_T, sampling_grid

            t_grid, _ = sampling_grid()
            self.timesteps = np.concatenate([t_grid, np.array([REFERENCE_T], dtype=np.float32)])

        self.tables: list[mx.array | None] = []
        for i in range(cfg.num_layers):
            mp = self.dit_dir / "modulation" / f"{i:02d}.safetensors"
            if mp.exists():
                self.tables.append(_as_bf16(mx.load(str(mp))["table"]).astype(dtype))
            else:
                self.tables.append(None)

        to_eval = [self.proj_in, self.context_embedder, self.norm_out_weight, self.heads]
        if self.norm_out_table is not None:
            to_eval.append(self.norm_out_table)
        valid_tables = [t for t in self.tables if t is not None]
        if valid_tables:
            to_eval.append(valid_tables)
        mx.eval(*to_eval)

        self.stream = True if stream is None else bool(stream)
        self.resident_blocks = (
            cfg.num_layers if not self.stream else max(0, min(cfg.num_layers, int(resident_blocks)))
        )
        self._prefetcher = SafetensorsPrefetcher(enabled=self.stream and self.prefetch)
        self._pin_cache: dict[int, dict[str, Any]] = {}
        if not self.stream:
            for i in range(cfg.num_layers):
                self._pin_cache[i] = self._load_block(i)
            mx.eval(arrays(self._pin_cache))

    def close(self) -> None:
        self._prefetcher.close()
        self._pin_cache.clear()

    def t_index(self, t: float) -> int:
        hits = np.nonzero(np.isclose(self.timesteps, np.float32(t), atol=1e-5))[0]
        if not len(hits):
            return int(np.argmin(np.abs(self.timesteps - np.float32(t))))
        return int(hits[0])

    def _synthetic_block(self) -> dict[str, Any]:
        h = self.cfg.hidden_size
        inner = self.cfg.attn_inner_dim
        ffn = self.cfg.ffn_hidden_size
        dt = self.dtype
        return {
            "attn.to_q": {"weight": mx.zeros((inner, h), dtype=dt)},
            "attn.to_k": {"weight": mx.zeros((inner, h), dtype=dt)},
            "attn.to_v": {"weight": mx.zeros((inner, h), dtype=dt)},
            "attn.to_out.0": {"weight": mx.zeros((h, inner), dtype=dt)},
            "ff.net.0.proj": {"weight": mx.zeros((ffn * 2, h), dtype=dt)},
            "ff.net.2": {"weight": mx.zeros((h, ffn), dtype=dt)},
            "norm1.weight": mx.ones((h,), dtype=dt),
            "norm2.weight": mx.ones((h,), dtype=dt),
            "attn.norm_q.weight": mx.ones((self.cfg.head_dim,), dtype=dt),
            "attn.norm_k.weight": mx.ones((self.cfg.head_dim,), dtype=dt),
        }

    def _load_block(self, i: int) -> dict[str, Any]:
        sf_path = self._block_paths[i]
        if not sf_path.exists():
            return self._synthetic_block()
        params = self._prefetcher.acquire(sf_path)
        layers = _extract_block_fast(params, f"transformer_blocks.{i}.", self.meta)
        return _cast_tree(layers, self.dtype) if self.dtype != BF16 else layers

    def block(self, i: int) -> dict[str, Any]:
        cached = self._pin_cache.get(i)
        if cached is not None:
            return cached
        blk = self._load_block(i)
        if i < self.resident_blocks:
            self._pin_cache[i] = blk
        return blk

    def warm_first_block(self) -> None:
        """Start background preadv of block 0 while embed_text/proj_in runs on GPU."""
        if self.stream and self.prefetch and self._block_paths and 0 not in self._pin_cache:
            self._prefetcher.prefetch(self._block_paths[0])

    def embed_text(self, prompt_embeds: mx.array) -> mx.array:
        """Run context_embedder + 2-layer token refiner ONCE per image -> (N_text, hidden)."""
        if prompt_embeds.ndim == 3:
            prompt_embeds = prompt_embeds[0]
        h = linear(prompt_embeds.astype(self.dtype), *self.context_embedder)
        refiner_path = self.dit_dir / "refiner.safetensors"
        if refiner_path.exists():
            params = mx.load(str(refiner_path))
            for i in range(NUM_REFINER):
                w = _extract_block_fast(params, f"token_refiner.refiner_blocks.{i}.")
                if self.dtype != BF16:
                    w = _cast_tree(w, self.dtype)
                h = refiner_block_forward(
                    h, w, self.cfg.num_attention_heads, self.cfg.head_dim, fast_math=self.fast_math
                )
                mx.eval(h)
                del w
            fn_w = _as_bf16(params["token_refiner.final_norm.weight"]).astype(self.dtype)
            h = rms_norm_torch(h, fn_w, DIT_EPS, fast_math=self.fast_math)
            del params
        mx.eval(h)
        return h

    def forward_step(
        self,
        image_rows: mx.array,
        text_h: mx.array,
        runs: list[tuple[int, int, int, int]],
        rope: tuple[mx.array, mx.array],
        head_idx: int,
        target: slice,
        on_block: Callable[[int, int], None] | None = None,
        has_next_step: bool = False,
    ) -> mx.array:
        """Double-buffered GPU async_eval + background page-aligned preadv across all 50 blocks."""
        cos, sin = rope
        image_h = mx.addmm(self.proj_in[1], image_rows.astype(F32), self.proj_in[0].T).astype(self.dtype)
        h = mx.concatenate([text_h, image_h], axis=0)

        combos = sorted({(t, tag) for _, _, t, tag in runs})
        key = {c: j for j, c in enumerate(combos)}
        block_runs = [(s, e, key[(t, tag)]) for s, e, t, tag in runs]
        seg = _build_segment_index(block_runs)

        n_blocks = self.cfg.num_layers
        heads = self.cfg.num_attention_heads
        head_dim = self.cfg.head_dim
        fast_math = self.fast_math
        do_prefetch = self.stream and self.prefetch

        previous: mx.array | None = None
        for i in range(n_blocks):
            if on_block is not None:
                on_block(i + 1, n_blocks)

            # Kick off background SSD preadv of the NEXT block before acquiring current block
            if do_prefetch:
                if i + 1 < n_blocks and (i + 1) not in self._pin_cache:
                    self._prefetcher.prefetch(self._block_paths[i + 1])
                elif i + 1 == n_blocks and has_next_step and 0 not in self._pin_cache:
                    self._prefetcher.prefetch(self._block_paths[0])

            w = self.block(i)
            table = self.tables[i]
            mod_stack = (
                mx.stack([table[t, tag] for (t, tag) in combos], axis=0)
                if table is not None
                else None
            )
            h = transformer_block_forward(
                h, w, seg, mod_stack, cos, sin, heads, head_dim, fast_math=fast_math
            )
            # Double-buffered GPU pipelining: queue block i asynchronously, wait only for block i-1!
            # Keeps at most 2 blocks alive (~2.2 GB peak) while eliminating GPU idle stalls.
            if do_prefetch:
                mx.async_eval(h)
                if previous is not None:
                    mx.eval(previous)
                previous = h
            else:
                mx.eval(h)
            del w

        if previous is not None:
            mx.eval(previous)

        t_target = runs[-1][2]
        ht = rms_norm_torch(h[target], self.norm_out_weight, DIT_EPS, fast_math=fast_math)
        if self.norm_out_table is not None:
            shift = self.norm_out_table[t_target, 0]
            scale = self.norm_out_table[t_target, 1]
            ht = modulate_affine(ht, scale, shift).astype(F32)
        else:
            ht = ht.astype(F32)
        weight, bias = self.heads[head_idx]
        return mx.addmm(bias, ht, weight.T)
