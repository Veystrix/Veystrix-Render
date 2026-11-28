"""Stage 1 Qwen3-VL 50-layer text encoder with row-only embed read, background preadv, and async_eval."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import mlx.core as mx
import numpy as np

from veystrix_render.backends.dit_h3.fast_io import SafetensorsPrefetcher, read_safetensors_rows
from veystrix_render.backends.dit_h3.ops import (
    BF16,
    apply_rope_1d,
    qlinear,
    rms_norm_hf,
    swiglu,
)

MAX_TOKENS = 4096
DEFAULT_THETA = 5_000_000.0
DEFAULT_EPS = 1e-6
_LAYER_NAMES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
_NORM_NAMES = (
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
)


@dataclass(frozen=True)
class PackedConditioning:
    """Single-stream packed text + reference image conditioning and 3D RoPE coordinates."""

    text_embeds: mx.array         # [1, N_txt, text_hidden_size] bfloat16
    ref_patches: mx.array | None  # [1, N_ref, patch_dim] bfloat16
    ref_coords: mx.array | None   # [N_ref, 3] float32 (stream_id, y, x)
    text_coords: mx.array         # [N_txt, 3] float32 (i, 0, 0)


def _as_bf16(v: mx.array) -> mx.array:
    return mx.view(v, BF16) if v.dtype == mx.uint16 else v


def mrope_tables(
    pos3: np.ndarray,
    head_dim: int = 128,
    theta: float = DEFAULT_THETA,
    dtype=BF16,
    section: tuple[int, int, int] = (24, 20, 20),
) -> tuple[mx.array, mx.array]:
    """Precompute interleaved M-RoPE (cos, sin) tables (1, 1, n, head_dim) for edit positions."""
    inv = (
        np.float32(1.0)
        / np.power(
            np.float32(theta),
            np.arange(0, head_dim, 2, dtype=np.int64).astype(np.float32) / np.float32(head_dim),
        )
    ).astype(np.float32)
    freqs = (pos3.astype(np.float32)[:, :, None] * inv[None, None, :]).astype(np.float32)
    f = freqs[0].copy()
    f[:, 1 : section[1] * 3 : 3] = freqs[1][:, 1 : section[1] * 3 : 3]
    f[:, 2 : section[2] * 3 : 3] = freqs[2][:, 2 : section[2] * 3 : 3]
    emb = np.concatenate([f, f], axis=-1).astype(np.float64)
    return (
        mx.array(np.cos(emb).astype(np.float32)).astype(dtype)[None, None],
        mx.array(np.sin(emb).astype(np.float32)).astype(dtype)[None, None],
    )


def _extract_layer_fast(
    params: dict[str, mx.array],
    prefix: str,
    quant: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    is_quant = bool(quant and quant.get("quantized"))
    candidates = ("self_attn.qkv_proj", "mlp.gate_up_proj") + _LAYER_NAMES
    for name in candidates:
        w_key = f"{prefix}{name}.weight"
        if w_key not in params:
            continue
        layer: dict[str, Any] = {"weight": _as_bf16(params[w_key])}
        ws_key = f"{prefix}{name}.weight_scale"
        if ws_key in params:
            layer["weight_scale"] = params[ws_key]
        elif is_quant:
            s_key = f"{prefix}{name}.scales"
            if s_key in params:
                layer["scales"] = _as_bf16(params[s_key])
                layer["biases"] = _as_bf16(params[f"{prefix}{name}.biases"])
                layer["bits"] = int((quant or {}).get("bits", 8))
                layer["group_size"] = int((quant or {}).get("group_size", 64))
        out[name] = layer
    for name in _NORM_NAMES:
        out[name] = _as_bf16(params[f"{prefix}{name}"])
    return out


def decoder_layer_forward(
    h: mx.array,
    w: dict[str, Any],
    cos: mx.array | None,
    sin: mx.array | None,
    num_heads: int = 64,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    eps: float = DEFAULT_EPS,
    fast_math: bool = True,
) -> mx.array:
    """Single Qwen3-VL causal decoder layer using native mx.fast.rope for 1D prompts."""
    n = h.shape[0]
    x = rms_norm_hf(h, w["input_layernorm.weight"], eps, fast_math=fast_math)
    if "self_attn.qkv_proj" in w:
        q_dim = num_heads * head_dim
        kv_dim = num_kv_heads * head_dim
        qkv = qlinear(x, w["self_attn.qkv_proj"])
        q_raw, k_raw, v_raw = mx.split(qkv, [q_dim, q_dim + kv_dim], axis=-1)
    else:
        wq, wk, wv = w["self_attn.q_proj"], w["self_attn.k_proj"], w["self_attn.v_proj"]
        if "weight_scale" in wq and "weight_scale" in wk and "weight_scale" in wv:
            from veystrix_render.backends.dit_h3.metal_w8a8 import (
                rotate_quantize_activations,
                w8a8_matmul_prequant,
            )

            xq, rs = rotate_quantize_activations(x)
            q_raw = w8a8_matmul_prequant(xq, rs, wq["weight"], wq["weight_scale"], x.dtype, wq.get("bias"))
            k_raw = w8a8_matmul_prequant(xq, rs, wk["weight"], wk["weight_scale"], x.dtype, wk.get("bias"))
            v_raw = w8a8_matmul_prequant(xq, rs, wv["weight"], wv["weight_scale"], x.dtype, wv.get("bias"))
        else:
            q_raw = qlinear(x, wq)
            k_raw = qlinear(x, wk)
            v_raw = qlinear(x, wv)

    q = rms_norm_hf(q_raw.reshape(n, num_heads, head_dim), w["self_attn.q_norm.weight"], eps, fast_math=fast_math)
    k = rms_norm_hf(k_raw.reshape(n, num_kv_heads, head_dim), w["self_attn.k_norm.weight"], eps, fast_math=fast_math)
    v = v_raw.reshape(n, num_kv_heads, head_dim)
    q, k, v = (t.transpose(1, 0, 2)[None] for t in (q, k, v))
    if cos is None or sin is None:
        q = mx.fast.rope(q, head_dim, traditional=False, base=DEFAULT_THETA, scale=1.0, offset=0)
        k = mx.fast.rope(k, head_dim, traditional=False, base=DEFAULT_THETA, scale=1.0, offset=0)
    else:
        q = apply_rope_1d(q, cos, sin)
        k = apply_rope_1d(k, cos, sin)
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=head_dim**-0.5, mask="causal")
    o = o[0].transpose(1, 0, 2).reshape(n, num_heads * head_dim)
    h = h + qlinear(o, w["self_attn.o_proj"])
    x = rms_norm_hf(h, w["post_attention_layernorm.weight"], eps, fast_math=fast_math)
    if "mlp.gate_up_proj" in w:
        gu = qlinear(x, w["mlp.gate_up_proj"])
        g_out, u_out = mx.split(gu, 2, axis=-1)
    else:
        wg, wu = w["mlp.gate_proj"], w["mlp.up_proj"]
        if "weight_scale" in wg and "weight_scale" in wu:
            from veystrix_render.backends.dit_h3.metal_w8a8 import (
                rotate_quantize_activations,
                w8a8_matmul_prequant,
            )

            xq2, rs2 = rotate_quantize_activations(x)
            g_out = w8a8_matmul_prequant(xq2, rs2, wg["weight"], wg["weight_scale"], x.dtype, wg.get("bias"))
            u_out = w8a8_matmul_prequant(xq2, rs2, wu["weight"], wu["weight_scale"], x.dtype, wu.get("bias"))
        else:
            g_out = qlinear(x, wg)
            u_out = qlinear(x, wu)
    x = qlinear(swiglu(u_out, g_out), w["mlp.down_proj"])
    return h + x


class Qwen3VLStreamTextEncoder:
    """Streams Qwen3-VL layers with row-only embed read, background preadv, and double-buffered async_eval."""

    def __init__(
        self,
        model_dir: Path,
        hidden_size: int = 5120,
        num_layers: int = 50,
        num_heads: int = 64,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        intermediate_size: int = 25600,
        dtype=BF16,
        prefetch: bool = True,
        fast_math: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.dtype = dtype
        self.prefetch = bool(prefetch)
        self.fast_math = bool(fast_math)

        meta_path = self.model_dir / "te" / "te.json"
        self.quant: dict[str, Any] = (
            json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        )
        self._layer_paths = [self.model_dir / "te" / "layers" / f"{i:02d}.safetensors" for i in range(num_layers)]
        self._tokenizer = None

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            tok_candidates = [
                self.model_dir / "tokenizer" / "tokenizer.json",
                self.model_dir / "tokenizer.json",
            ]
            tok_path = next((p for p in tok_candidates if p.exists()), None)
            if tok_path is not None:
                from tokenizers import Tokenizer

                self._tokenizer = Tokenizer.from_file(str(tok_path))
        return self._tokenizer

    def tokenize(self, prompt: str) -> list[int]:
        clean = prompt.strip()
        if not clean:
            raise ValueError("Prompt must not be empty")
        tok = self.tokenizer
        if tok is not None:
            ids = list(tok.encode(clean, add_special_tokens=False).ids)[:MAX_TOKENS]
        else:
            ids = [b % 151936 for b in clean.encode("utf-8")]
        return ids or [1]

    def _embed_ids(self, token_ids: list[int]) -> mx.array:
        embed_path = self.model_dir / "te" / "embed.safetensors"
        if embed_path.exists():
            # Read ONLY the prompt's token rows (~20 KB) instead of the entire 1.55 GB embedding table!
            rows = read_safetensors_rows(
                embed_path,
                "model.language_model.embed_tokens.weight",
                token_ids,
            ).astype(self.dtype)
            mx.eval(rows)
            return rows
        return mx.zeros((len(token_ids), self.hidden_size), dtype=self.dtype)

    def encode_ids(
        self,
        token_ids: list[int],
        on_layer: Callable[[int, int], None] | None = None,
        image_embeds: mx.array | None = None,
        deepstack: list[mx.array] | None = None,
        positions: np.ndarray | None = None,
    ) -> mx.array:
        """Stream layers 0..num_layers-1 with background preadv + double-buffered GPU async_eval."""
        prefetcher = SafetensorsPrefetcher(enabled=self.prefetch)
        try:
            if self.prefetch and self._layer_paths:
                prefetcher.prefetch(self._layer_paths[0])

            h = self._embed_ids(token_ids)
            image_rows = None
            if image_embeds is not None:
                image_rows = mx.array(np.nonzero(np.asarray(token_ids) == 151655)[0].astype(np.int32))
                h[image_rows] = image_embeds.astype(h.dtype)

            cos: mx.array | None = None
            sin: mx.array | None = None
            if positions is not None:
                cos, sin = mrope_tables(positions, head_dim=self.head_dim, dtype=self.dtype)
                mx.eval(cos, sin)

            previous: mx.array | None = None
            for idx in range(self.num_layers):
                if on_layer is not None:
                    on_layer(idx + 1, self.num_layers)
                if self.prefetch and idx + 1 < self.num_layers:
                    prefetcher.prefetch(self._layer_paths[idx + 1])

                layer_path = self._layer_paths[idx]
                if layer_path.exists():
                    raw = prefetcher.acquire(layer_path)
                    if self.dtype != BF16:
                        raw = {k: v.astype(self.dtype) for k, v in raw.items()}
                    w = _extract_layer_fast(raw, f"model.language_model.layers.{idx}.", self.quant)
                    h = decoder_layer_forward(
                        h,
                        w,
                        cos,
                        sin,
                        num_heads=self.num_heads,
                        num_kv_heads=self.num_kv_heads,
                        head_dim=self.head_dim,
                        fast_math=self.fast_math,
                    )
                    del raw, w
                if deepstack is not None and image_rows is not None and idx < len(deepstack):
                    h[image_rows] = h[image_rows] + deepstack[idx].astype(h.dtype)

                if self.prefetch and idx + 1 < self.num_layers:
                    mx.async_eval(h)
                    if previous is not None:
                        mx.eval(previous)
                    previous = h
                else:
                    mx.eval(h)

            if previous is not None:
                mx.eval(previous)
            mx.eval(h)
            return h
        finally:
            prefetcher.close()

    def encode_prompt(
        self,
        prompt: str,
        on_layer: Callable[[int, int], None] | None = None,
    ) -> mx.array:
        token_ids = self.tokenize(prompt)
        h = self.encode_ids(token_ids, on_layer=on_layer)
        return h[None, :, :]


def patchify_latents_2x2(latents: mx.array, patch_size: int = 2) -> tuple[mx.array, int, int]:
    """Patchify [B, H, W, C] latents into [B, (H/P)*(W/P), C*P*P] (C-first)."""
    b, h, w, c = latents.shape
    if h % patch_size != 0 or w % patch_size != 0:
        raise ValueError(f"Latent spatial shape {(h, w)} must be divisible by patch_size={patch_size}")
    gh = h // patch_size
    gw = w // patch_size
    x = latents.reshape(b, gh, patch_size, gw, patch_size, c)
    x = x.transpose(0, 1, 3, 5, 2, 4).reshape(b, gh * gw, c * patch_size * patch_size)
    return x, gh, gw


def unpatchify_latents_2x2(
    tokens: mx.array,
    gh: int,
    gw: int,
    channels: int,
    patch_size: int = 2,
) -> mx.array:
    """Unpatchify [B, gh*gw, C*P*P] (C-first) back into [B, gh*P, gw*P, C]."""
    b = tokens.shape[0]
    x = tokens.reshape(b, gh, gw, channels, patch_size, patch_size)
    return x.transpose(0, 1, 4, 2, 5, 3).reshape(b, gh * patch_size, gw * patch_size, channels)


def build_grid_coords(stream_id: int, gh: int, gw: int) -> mx.array:
    """Build 3D multimodal RoPE coordinates [gh*gw, 3] = (cursor, y, x)."""
    area = (gh * gw) ** 0.5

    def _axis(n: int) -> np.ndarray:
        return (np.arange(n, dtype=np.float32) * (1.0 / area) + (1.0 - n / area) * 0.5) * 32.0

    yy, xx = np.meshgrid(_axis(gh), _axis(gw), indexing="ij")
    ts = np.full(gh * gw, float(stream_id), dtype=np.float32)
    return mx.array(np.stack([ts, yy.flatten(), xx.flatten()], axis=-1))


def pack_single_stream_conditioning(
    text_embeds: mx.array,
    ref_latents: list[mx.array] | None = None,
    patch_size: int = 2,
    max_ref_images: int = 16,
) -> PackedConditioning:
    """Pack text embeddings and up to 16 reference image latents into one sequence."""
    n_txt = int(text_embeds.shape[1])
    t_coords = np.zeros((n_txt, 3), dtype=np.float32)
    t_coords[:, 0] = np.arange(n_txt, dtype=np.float32)
    text_coords = mx.array(t_coords)

    if not ref_latents:
        return PackedConditioning(
            text_embeds=text_embeds,
            ref_patches=None,
            ref_coords=None,
            text_coords=text_coords,
        )

    if len(ref_latents) > max_ref_images:
        raise ValueError(
            f"MiniMax-H3-Image supports at most {max_ref_images} reference images, got {len(ref_latents)}"
        )

    patch_list: list[mx.array] = []
    coord_list: list[mx.array] = []
    for idx, lat in enumerate(ref_latents):
        patches, gh, gw = patchify_latents_2x2(lat, patch_size=patch_size)
        patch_list.append(patches)
        coord_list.append(build_grid_coords(stream_id=n_txt + idx, gh=gh, gw=gw))

    ref_patches = mx.concatenate(patch_list, axis=1)
    ref_coords = mx.concatenate(coord_list, axis=0)
    mx.eval(ref_patches, ref_coords)
    return PackedConditioning(
        text_embeds=text_embeds,
        ref_patches=ref_patches,
        ref_coords=ref_coords,
        text_coords=text_coords,
    )
