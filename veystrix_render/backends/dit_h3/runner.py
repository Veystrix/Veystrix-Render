"""High-speed 3-stage SSD-streamed runner for MiniMax-H3-Image on Apple Silicon."""

from __future__ import annotations

import gc
import hashlib
import io
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image, ImageOps

from veystrix_render.backends.base import GenerationProgress, ProgressCallback
from veystrix_render.backends.dit_h3.config import (
    H3DiTConfig,
    H3VAEConfig,
    validate_h3_resolution,
)
from veystrix_render.backends.dit_h3.dit import H3DiT, rope_tables
from veystrix_render.backends.dit_h3.layout import (
    FAST_MIN_AREA,
    IMAGE_TAG,
    MULTIPLE,
    QUALITY_MIN_AREA,
    REFERENCE_T,
    TEXT_TAG,
    PackedLayout,
    canvas_size,
    patchify_chw,
    sampling_grid,
    unpatchify_chw,
)
from veystrix_render.backends.dit_h3.scheduler import PDD6StepScheduler
from veystrix_render.backends.dit_h3.text_encoder import Qwen3VLStreamTextEncoder
from veystrix_render.backends.dit_h3.torch_randn import Generator, randn
from veystrix_render.backends.dit_h3.vae import (
    H3ImageVAEEncoder,
    H3ViTVAEDecoder,
    latent_preview_png,
)
from veystrix_render.backends.dit_h3.vision import (
    IMAGE_PAD,
    VISION_END,
    VISION_START,
    Qwen3VLVisionTower,
    edit_positions,
    preprocess_vision_image,
)

# Process-wide LRU cache for Stage 1 prompt embeddings (~1-2 MB each, saves ~15-20s on repeat/batch runs)
_PROMPT_CACHE_LOCK = threading.Lock()
_PROMPT_CACHE: OrderedDict[str, tuple[np.ndarray, np.ndarray, int]] = OrderedDict()
_PROMPT_CACHE_MAX = 8

# Subsampled 4-step Turbo PDD indices into the 6-step schedule (33% fewer DiT block passes)
_TURBO_4_INDICES = (0, 2, 4, 5)


@dataclass
class H3ModelStatus:
    """Readiness status for local MiniMax-H3-Image BF16/quantized shards."""

    model_dir: Path
    ready: bool
    message: str


def inspect_h3_status(model_dir: Path) -> H3ModelStatus:
    """Check whether MiniMax-H3-Image-MLX shards exist locally."""
    if not model_dir.exists():
        return H3ModelStatus(
            model_dir=model_dir,
            ready=False,
            message=f"H3-Image directory not found: {model_dir}",
        )
    has_mlx_bf16 = (
        (model_dir / "dit" / "core.safetensors").exists()
        and (model_dir / "dit" / "blocks" / "00.safetensors").exists()
        and (model_dir / "vae" / "diffusion_pytorch_model.safetensors").exists()
    )
    has_converted = (model_dir / "h3_manifest.json").exists() and (
        (model_dir / "layer_00.safetensors").exists()
        or (model_dir / "dit" / "blocks" / "00.safetensors").exists()
    )
    if has_mlx_bf16 or has_converted:
        dit_meta = model_dir / "dit" / "dit.json"
        tier_label = "BF16"
        if dit_meta.exists():
            try:
                import json

                m = json.loads(dit_meta.read_text(encoding="utf-8"))
                if m.get("format") == "w8a8_convrot":
                    tier_label = "W8A8 Metal"
                elif m.get("quantized"):
                    tier_label = f"{m.get('bits', 8)}-bit"
            except Exception:
                pass
        return H3ModelStatus(model_dir=model_dir, ready=True, message=f"H3-Image {tier_label} Ready")
    return H3ModelStatus(
        model_dir=model_dir,
        ready=False,
        message="Run `veystrix-render download --model h3-image`.",
    )


def _active_mb() -> float:
    try:
        return float(mx.get_active_memory()) / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def _peak_mb() -> float:
    try:
        return float(mx.get_peak_memory()) / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def _free_stage() -> None:
    """Release inter-stage buffers without thrashing Metal cache inside layer loops."""
    gc.collect()
    mx.clear_cache()


def _bound_short_edge(width: int, height: int, lo: int, hi: int, multiple: int = MULTIPLE) -> tuple[int, int]:
    short = min(width, height)
    if lo <= short <= hi:
        return width, height
    scale = (lo if short < lo else hi) / float(short)
    return (
        max(multiple, int(round(width * scale / multiple)) * multiple),
        max(multiple, int(round(height * scale / multiple)) * multiple),
    )


def _prompt_cache_key(model_dir: Path, prompt: str, pil_refs: list[Image.Image], fast_math: bool) -> str:
    h = hashlib.sha256()
    h.update(str(model_dir.resolve()).encode("utf-8"))
    h.update(b"\x00")
    h.update(prompt.encode("utf-8"))
    h.update(b"\x01" if fast_math else b"\x00")
    for im in pil_refs:
        thumb = im.resize((32, 32), Image.Resampling.BILINEAR).tobytes()
        h.update(thumb)
    return h.hexdigest()


class MiniMaxH3Runner:
    """High-speed 3-stage SSD-streamed runner for MiniMax-H3-Image on Apple Silicon."""

    def __init__(
        self,
        model_dir: Path,
        prefetch: bool = True,
        stream: bool | None = None,
        cache_limit_gb: float | None = 0.5,
        batch_tiles: int = 16,
        resident_blocks: int = 0,
        min_generation_area: int = FAST_MIN_AREA,
        dit_config: H3DiTConfig | None = None,
        vae_config: H3VAEConfig | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.prefetch = bool(prefetch)
        self.stream = stream
        self.cache_limit_gb = cache_limit_gb
        self.batch_tiles = max(1, int(batch_tiles))
        self.resident_blocks = max(0, int(resident_blocks))
        self.min_generation_area = int(min_generation_area)
        self.dit_cfg = dit_config or (
            H3DiTConfig.from_json(self.model_dir / "config.json")
            if (self.model_dir / "config.json").exists()
            else H3DiTConfig()
        )
        vae_cfg_path = (
            self.model_dir / "vae" / "config.json"
            if (self.model_dir / "vae" / "config.json").exists()
            else self.model_dir / "vae_config.json"
        )
        self.vae_cfg = vae_config or (
            H3VAEConfig.from_json(vae_cfg_path)
            if vae_cfg_path.exists()
            else H3VAEConfig()
        )

    def generate_image(
        self,
        prompt: str,
        width: int = 1024,
        height: int = 1024,
        seed: int = 42,
        temperature: float = 1.0,
        top_p: float = 1.0,
        live_preview: bool = False,
        on_progress: ProgressCallback | None = None,
        reference_images: list[Path | Image.Image] | None = None,
        negative_prompt: str | None = None,
        min_generation_area: int | None = None,
        quality_mode: str | None = None,
        speed_preset: str | None = None,
        resident_blocks: int | None = None,
    ) -> bytes:
        """Run Stage 1 (Cached/Streamed Qwen3-VL) -> Stage 2 (4/6-Step DiT) -> Stage 3 (Batched VAE)."""
        del temperature, top_p
        validate_h3_resolution(width, height)
        scheduler = PDD6StepScheduler(
            num_inference_steps=self.dit_cfg.num_inference_steps,
            guidance_scale=self.dit_cfg.guidance_scale,
        )
        scheduler.validate_negative_prompt(negative_prompt)

        if self.cache_limit_gb is not None:
            try:
                mx.set_cache_limit(int(self.cache_limit_gb * 1e9))
            except Exception:
                pass

        # Resolve speed preset: "turbo" (4-step fast math), "balanced" (6-step fast math), "ultra" (6-step 4MP exact)
        preset = (speed_preset or "").lower().strip()
        if not preset:
            preset = "ultra" if quality_mode == "4mp" else "balanced"

        fast_math = preset != "ultra"
        step_indices = _TURBO_4_INDICES if preset == "turbo" else (0, 1, 2, 3, 4, 5)
        total_steps = len(step_indices)
        pin_blocks = self.resident_blocks if resident_blocks is None else max(0, int(resident_blocks))

        if min_generation_area is not None:
            area_floor = int(min_generation_area)
        elif preset == "ultra" or quality_mode == "4mp":
            area_floor = QUALITY_MIN_AREA
        else:
            area_floor = 1024  # Native resolution (no forced upscaling!)

        if width < 256 or height < 256:
            gen_h, gen_w = height, width
        else:
            gen_h, gen_w = canvas_size(height, width, min_generation_area=area_floor)

        t0 = time.monotonic()
        timings: dict[str, float] = {}
        prompt_cached = False
        total_layers = self.dit_cfg.num_layers
        total_dit_blocks = total_steps * total_layers
        dit_start_t: float | None = None

        def _emit(
            phase: str,
            step: int,
            layer_idx: int,
            stage: int = 1,
            preview_png: bytes | None = None,
        ) -> None:
            if on_progress is None:
                return
            elapsed = time.monotonic() - t0
            layers_per_sec = 0.0
            eta_sec: float | None = None
            if stage == 2 and dit_start_t is not None and step >= 1:
                done_blocks = (step - 1) * total_layers + layer_idx
                dt = max(time.monotonic() - dit_start_t, 1e-3)
                if done_blocks > 0:
                    layers_per_sec = done_blocks / dt
                    rem = max(0, total_dit_blocks - done_blocks)
                    eta_sec = rem / layers_per_sec
            cancel = on_progress(
                GenerationProgress(
                    step=step,
                    max_tokens=total_steps,
                    tokens_per_sec=round(layers_per_sec, 2),
                    rows_done=layer_idx,
                    rows_total=total_layers,
                    phase=phase,
                    preview_png=preview_png,
                    pool_resident_mb=_active_mb(),
                    extra={
                        "stage": stage,
                        "step": step,
                        "total_steps": total_steps,
                        "layer": layer_idx,
                        "total_layers": total_layers,
                        "layers_per_sec": round(layers_per_sec, 2),
                        "eta_sec": round(eta_sec, 1) if eta_sec is not None else None,
                        "peak_ram_mb": round(_peak_mb(), 1),
                        "elapsed_sec": round(elapsed, 2),
                        "canvas_width": gen_w,
                        "canvas_height": gen_h,
                        "prompt_cached": prompt_cached,
                        "speed_preset": preset,
                        "timings": dict(timings),
                    },
                )
            )
            if cancel:
                raise RuntimeError("Generation cancelled")

        pil_refs: list[Image.Image] = []
        if reference_images:
            if len(reference_images) > self.dit_cfg.max_ref_images:
                raise ValueError(
                    f"At most {self.dit_cfg.max_ref_images} reference images are supported"
                )
            for ref in reference_images:
                im = ref if isinstance(ref, Image.Image) else Image.open(ref)
                pil_refs.append(ImageOps.exif_transpose(im).convert("RGB"))

        # ------------------------------------------------------------------ #
        # Stage 1: Qwen3-VL Text (+ VisionTower) with Instant LRU Cache      #
        # ------------------------------------------------------------------ #
        t_stage1 = time.monotonic()
        cache_key = _prompt_cache_key(self.model_dir, prompt, pil_refs, fast_math)
        cached_entry = None
        if self.dit_cfg.num_layers >= 10:  # Only cache real models, not tiny synthetic unit test configs
            with _PROMPT_CACHE_LOCK:
                if cache_key in _PROMPT_CACHE:
                    _PROMPT_CACHE.move_to_end(cache_key)
                    cached_entry = _PROMPT_CACHE[cache_key]

        visual_path = self.model_dir / "te" / "visual.safetensors"
        use_vision_tower = bool(pil_refs) and visual_path.exists()

        if cached_entry is not None:
            emb_np, text_tags, n_text = cached_entry
            text_embeds = mx.array(emb_np, dtype=mx.bfloat16)
            prompt_cached = True
            timings["text_encoder_s"] = 0.0
            _emit("Stage 1/3: Prompt Cache Hit (0.0s)", 0, self.dit_cfg.text_layer_idx, stage=1)
        else:
            text_enc = Qwen3VLStreamTextEncoder(
                self.model_dir,
                hidden_size=self.dit_cfg.text_hidden_size,
                num_layers=self.dit_cfg.text_layer_idx,
                num_heads=self.dit_cfg.text_num_heads,
                num_kv_heads=self.dit_cfg.text_num_kv_heads,
                head_dim=self.dit_cfg.text_head_dim,
                intermediate_size=self.dit_cfg.text_intermediate_size,
                prefetch=self.prefetch,
                fast_math=fast_math,
            )

            if use_vision_tower:
                _emit("Stage 1/3: Encoding Reference Vision", 0, 0, stage=1)
                tower = Qwen3VLVisionTower(mx.load(str(visual_path)))
                ids: list[int] = []
                tags: list[int] = []
                grids: list[tuple[int, int, int]] = []
                v_embeds: list[mx.array] = []
                deep: list[list[mx.array]] = [[], [], []]
                for i, im in enumerate(pil_refs):
                    vsize = _bound_short_edge(im.width, im.height, 1024, 1024)
                    vim = im if im.size == vsize else im.resize(vsize, Image.Resampling.LANCZOS)
                    patches, grid = preprocess_vision_image(np.asarray(vim))
                    e, d = tower(patches, grid)
                    label = text_enc.tokenize(f"Picture {i + 1}: ")
                    n_pad = grid[1] * grid[2] // 4
                    ids += label + [VISION_START] + [IMAGE_PAD] * n_pad + [VISION_END]
                    tags += [TEXT_TAG] * len(label) + [IMAGE_TAG] * (n_pad + 2)
                    grids.append(grid)
                    v_embeds.append(e)
                    for k in range(3):
                        deep[k].append(d[k])
                del tower
                prompt_ids = text_enc.tokenize(prompt)
                ids += prompt_ids
                tags += [TEXT_TAG] * len(prompt_ids)
                text_embeds = text_enc.encode_ids(
                    ids,
                    on_layer=lambda l_idx, n_l: _emit(
                        f"Stage 1/3: Encoding Prompt [Layer {l_idx}/{n_l}]", 0, l_idx, stage=1
                    ),
                    image_embeds=mx.concatenate(v_embeds),
                    deepstack=[mx.concatenate(d) for d in deep],
                    positions=edit_positions(ids, grids),
                )
                text_tags = np.asarray(tags, dtype=np.int64)
                n_text = len(ids)
            else:
                prompt_ids = text_enc.tokenize(prompt)
                text_embeds = text_enc.encode_ids(
                    prompt_ids,
                    on_layer=lambda l_idx, n_l: _emit(
                        f"Stage 1/3: Encoding Prompt [Layer {l_idx}/{n_l}]", 0, l_idx, stage=1
                    ),
                )
                n_text = len(prompt_ids)
                text_tags = np.full(n_text, TEXT_TAG, dtype=np.int64)

            if self.dit_cfg.num_layers >= 10:
                emb_host = np.asarray(text_embeds.astype(mx.float32)).astype(np.float16)
                with _PROMPT_CACHE_LOCK:
                    _PROMPT_CACHE[cache_key] = (emb_host, text_tags.copy(), n_text)
                    while len(_PROMPT_CACHE) > _PROMPT_CACHE_MAX:
                        _PROMPT_CACHE.popitem(last=False)

            del text_enc
            _free_stage()
            timings["text_encoder_s"] = round(time.monotonic() - t_stage1, 2)

        # Reference image VAE encoding (when editing)
        gen = Generator(int(seed))
        ref_latents_chw: list[np.ndarray] = []
        if pil_refs:
            _emit("Stage 1/3: Encoding Reference Latents", 0, self.dit_cfg.text_layer_idx, stage=1)
            vae_enc = H3ImageVAEEncoder.from_pretrained(self.model_dir, self.vae_cfg)
            for im in pil_refs:
                if use_vision_tower:
                    rsize = _bound_short_edge(im.width, im.height, 1024, 2048)
                    rim = im if im.size == rsize else im.resize(rsize, Image.Resampling.LANCZOS)
                else:
                    rim = im
                lat_nhwc = vae_enc.encode_pil(rim, seed=int(seed), generator=gen)
                lat_chw = np.asarray(lat_nhwc[0].transpose(2, 0, 1).astype(mx.float32))
                ref_latents_chw.append(lat_chw)
            del vae_enc
            _free_stage()

        # ------------------------------------------------------------------ #
        # Stage 2: 4/6-Step 50-Layer DiT (Hybrid RAM Pin + mx.async_eval)    #
        # ------------------------------------------------------------------ #
        dit_start_t = time.monotonic()
        lat_h = gen_h // self.dit_cfg.vae_spatial_downsample
        lat_w = gen_w // self.dit_cfg.vae_spatial_downsample
        channels = self.dit_cfg.latent_channels
        patch = self.dit_cfg.patch_size

        lay = PackedLayout(
            n_text=n_text,
            text_tags=text_tags,
            reference_grids=[(int(z.shape[-2]), int(z.shape[-1])) for z in ref_latents_chw],
            latent_h=lat_h,
            latent_w=lat_w,
            patch=patch,
        )

        if ref_latents_chw:
            target_noise = gen.randn((1, channels, 1, lat_h, lat_w))
            t_ref = np.float32(REFERENCE_T)
            cond_parts: list[np.ndarray] = []
            for z in ref_latents_chw:
                noise = gen.randn(z.shape)
                noised = (t_ref * z + (np.float32(1.0) - t_ref) * noise).astype(np.float32)
                cond_parts.append(patchify_chw(noised, patch=patch))
            rows_np = np.concatenate(
                cond_parts + [patchify_chw(target_noise.reshape(channels, lat_h, lat_w), patch=patch)],
                axis=0,
            )
            rows = mx.array(rows_np, dtype=mx.float32)
        else:
            noise_np = randn((1, channels, 1, lat_h, lat_w), int(seed))
            rows = mx.array(patchify_chw(noise_np.reshape(channels, lat_h, lat_w), patch=patch), dtype=mx.float32)

        n_ref = lay.n_reference_rows
        target_slice = slice(lay.target_start, lay.length)

        dit = H3DiT(
            self.model_dir,
            self.dit_cfg,
            stream=self.stream,
            prefetch=self.prefetch,
            resident_blocks=pin_blocks,
            fast_math=fast_math,
        )
        dit.warm_first_block()
        text_h = dit.embed_text(text_embeds)
        del text_embeds

        rope = rope_tables(
            lay.position_ids(),
            head_dim=self.dit_cfg.head_dim,
            dtype=dit.dtype,
            theta=self.dit_cfg.rope_theta,
        )
        mx.eval(rope[0], rope[1])

        t_full, sigmas_full = sampling_grid()
        reference_t_idx = dit.t_index(REFERENCE_T)

        try:
            for pos_idx, orig_step in enumerate(step_indices):
                step_t_idx = dit.t_index(float(t_full[orig_step]))
                runs = lay.runs(step_t_idx, reference_t_idx)
                v = dit.forward_step(
                    rows,
                    text_h,
                    runs,
                    rope,
                    head_idx=orig_step,
                    target=target_slice,
                    on_block=lambda l_idx, n_l, s=pos_idx: _emit(
                        f"Stage 2/3: Denoising [Step {s + 1}/{total_steps} · Layer {l_idx}/{n_l}]",
                        s + 1,
                        l_idx,
                        stage=2,
                    ),
                    has_next_step=(pos_idx + 1 < total_steps),
                )
                sigma_cur = np.float32(sigmas_full[orig_step])
                sigma_nxt = (
                    np.float32(sigmas_full[step_indices[pos_idx + 1]])
                    if pos_idx + 1 < total_steps
                    else np.float32(0.0)
                )
                dsigma = mx.array(sigma_cur - sigma_nxt, dtype=mx.float32)
                if n_ref > 0:
                    rows = mx.concatenate([rows[:n_ref], rows[n_ref:] + dsigma * v], axis=0)
                else:
                    rows = rows + dsigma * v
                mx.eval(rows)

                if live_preview:
                    prev_bytes = latent_preview_png(
                        rows[n_ref:], lat_h, lat_w, channels=channels, patch=patch
                    )
                    _emit(
                        f"Stage 2/3: Denoising [Step {pos_idx + 1}/{total_steps} complete]",
                        pos_idx + 1,
                        total_layers,
                        stage=2,
                        preview_png=prev_bytes,
                    )
        finally:
            dit.close()
            del dit, text_h, rope
            _free_stage()

        timings["denoise_s"] = round(time.monotonic() - dit_start_t, 2)

        # ------------------------------------------------------------------ #
        # Stage 3: Batched 2D ViT VAE Pixel Decode                           #
        # ------------------------------------------------------------------ #
        t_stage3 = time.monotonic()
        _emit("Stage 3/3: Decoding VAE", total_steps, total_layers, stage=3)
        vae_dec = H3ViTVAEDecoder.from_pretrained(self.model_dir, self.vae_cfg)
        latents_nchw = unpatchify_chw(rows[n_ref:], lat_h, lat_w, channels=channels, patch=patch)
        png_bytes = vae_dec.decode_to_png(latents_nchw, batch_tiles=self.batch_tiles, nchw=True)

        if (gen_w, gen_h) != (width, height):
            img = Image.open(io.BytesIO(png_bytes)).resize((width, height), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            png_bytes = buf.getvalue()

        del vae_dec, rows, latents_nchw
        _free_stage()
        timings["vae_s"] = round(time.monotonic() - t_stage3, 2)
        timings["total_s"] = round(time.monotonic() - t0, 2)
        return png_bytes
