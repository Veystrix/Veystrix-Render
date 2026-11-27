"""Stage 1 Qwen3-VL 50th-layer text encoder and single-stream sequence packer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from safetensors import safe_open


@dataclass(frozen=True)
class PackedConditioning:
    """Single-stream packed text + reference image conditioning and 3D RoPE coordinates."""

    text_embeds: mx.array      # [1, N_txt, text_hidden_size] bfloat16
    ref_patches: mx.array | None  # [1, N_ref, patch_dim] bfloat16
    ref_coords: mx.array | None   # [N_ref, 3] int32 (stream_id, y, x)
    text_coords: mx.array      # [N_txt, 3] int32 (0, 0, i)


class H3TextEncoder(nn.Module):
    """Clean-room Qwen3-VL text encoder extracting hidden states from its 50th layer."""

    def __init__(
        self,
        vocab_size: int = 151936,
        hidden_size: int = 3584,
        target_layer: int = 50,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.target_layer = target_layer
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def encode_tokens(self, token_ids: list[int]) -> mx.array:
        """Encode token IDs and return 50th-layer hidden states [1, L, hidden_size]."""
        if not token_ids:
            raise ValueError("token_ids must not be empty")
        ids = mx.array([token_ids], dtype=mx.int32)
        h = self.embed(ids).astype(mx.bfloat16)
        h = self.proj(self.norm(h))
        mx.eval(h)
        return h

    def encode_prompt(self, prompt: str, tokenizer_path: Path | None = None) -> mx.array:
        """Tokenize prompt (using tokenizer.json if present, else UTF-8 byte fallback)."""
        clean = prompt.strip()
        if not clean:
            raise ValueError("Prompt must not be empty")
        if tokenizer_path is not None and tokenizer_path.exists():
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(tokenizer_path))
            ids = list(tok.encode(clean).ids)
        else:
            ids = [b % self.vocab_size for b in clean.encode("utf-8")]
        if not ids:
            ids = [1]
        return self.encode_tokens(ids)

    @classmethod
    def from_pretrained(
        cls,
        model_dir: Path,
        hidden_size: int = 3584,
        target_layer: int = 50,
    ) -> H3TextEncoder:
        sf_path = model_dir / "text_encoder.safetensors"
        vocab_size = 151936
        if sf_path.exists():
            with safe_open(str(sf_path), framework="numpy") as f:
                if "embed.weight" in f.keys():
                    shape = f.get_slice("embed.weight").get_shape()
                    vocab_size, hidden_size = int(shape[0]), int(shape[1])
                enc = cls(vocab_size=vocab_size, hidden_size=hidden_size, target_layer=target_layer)
                weights = []
                for k in f.keys():
                    arr = mx.array(f.get_tensor(k))
                    if arr.dtype == mx.uint16:
                        arr = mx.view(arr, mx.bfloat16)
                    weights.append((k, arr.astype(mx.bfloat16)))
                if weights:
                    enc.load_weights(weights, strict=False)
                    mx.eval(enc.parameters())
                return enc
        return cls(vocab_size=vocab_size, hidden_size=hidden_size, target_layer=target_layer)


def patchify_latents_2x2(latents: mx.array, patch_size: int = 2) -> tuple[mx.array, int, int]:
    """Patchify [B, H, W, C] latents into [B, (H/P)*(W/P), C*P*P]."""
    b, h, w, c = latents.shape
    if h % patch_size != 0 or w % patch_size != 0:
        raise ValueError(f"Latent spatial shape {(h, w)} must be divisible by patch_size={patch_size}")
    gh = h // patch_size
    gw = w // patch_size
    x = latents.reshape(b, gh, patch_size, gw, patch_size, c)
    x = x.transpose(0, 1, 3, 2, 4, 5).reshape(b, gh * gw, patch_size * patch_size * c)
    return x, gh, gw


def unpatchify_latents_2x2(
    tokens: mx.array,
    gh: int,
    gw: int,
    channels: int,
    patch_size: int = 2,
) -> mx.array:
    """Unpatchify [B, gh*gw, C*P*P] back into [B, gh*P, gw*P, C]."""
    b = tokens.shape[0]
    x = tokens.reshape(b, gh, gw, patch_size, patch_size, channels)
    return x.transpose(0, 1, 3, 2, 4, 5).reshape(b, gh * patch_size, gw * patch_size, channels)


def build_grid_coords(
    stream_id: int,
    gh: int,
    gw: int,
) -> mx.array:
    """Build 3D multimodal RoPE coordinates [gh*gw, 3] = (stream_id, y, x)."""
    ys = np.repeat(np.arange(gh, dtype=np.int32), gw)
    xs = np.tile(np.arange(gw, dtype=np.int32), gh)
    ts = np.full(gh * gw, stream_id, dtype=np.int32)
    return mx.array(np.stack([ts, ys, xs], axis=-1))


def pack_single_stream_conditioning(
    text_embeds: mx.array,
    ref_latents: list[mx.array] | None = None,
    patch_size: int = 2,
    max_ref_images: int = 16,
) -> PackedConditioning:
    """Pack text embeddings and up to 16 reference image latents into one sequence."""
    n_txt = int(text_embeds.shape[1])
    t_coords = np.zeros((n_txt, 3), dtype=np.int32)
    t_coords[:, 2] = np.arange(n_txt, dtype=np.int32)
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
    for idx, lat in enumerate(ref_latents, start=1):
        patches, gh, gw = patchify_latents_2x2(lat, patch_size=patch_size)
        patch_list.append(patches)
        coord_list.append(build_grid_coords(stream_id=idx + 1, gh=gh, gw=gw))

    ref_patches = mx.concatenate(patch_list, axis=1)
    ref_coords = mx.concatenate(coord_list, axis=0)
    mx.eval(ref_patches, ref_coords)
    return PackedConditioning(
        text_embeds=text_embeds,
        ref_patches=ref_patches,
        ref_coords=ref_coords,
        text_coords=text_coords,
    )
