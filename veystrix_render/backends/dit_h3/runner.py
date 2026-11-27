"""3-stage SSD-streamed runner for MiniMax-H3-Image on 16 GB Apple Silicon."""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
from PIL import Image

from veystrix_render.backends.base import GenerationProgress, ProgressCallback
from veystrix_render.backends.dit_h3.config import (
    H3DiTConfig,
    H3VAEConfig,
    validate_h3_resolution,
)
from veystrix_render.backends.dit_h3.dit import H3DiTResidentHead, LayerStreamLoader
from veystrix_render.backends.dit_h3.scheduler import PDD6StepScheduler
from veystrix_render.backends.dit_h3.text_encoder import (
    Qwen3VLStreamTextEncoder,
    build_grid_coords,
    pack_single_stream_conditioning,
    patchify_latents_2x2,
    unpatchify_latents_2x2,
)
from veystrix_render.backends.dit_h3.vae import H3ImageVAEEncoder, H3ViTVAEDecoder


@dataclass
class H3ModelStatus:
    """Readiness status for local MiniMax-H3-Image BF16 shards."""

    model_dir: Path
    ready: bool
    message: str


def inspect_h3_status(model_dir: Path) -> H3ModelStatus:
    """Check whether MiniMax-H3-Image-MLX-bf16 or converted H3-Image shards exist."""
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
        return H3ModelStatus(model_dir=model_dir, ready=True, message="H3-Image BF16 Ready")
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


class MiniMaxH3Runner:
    """3-stage SSD-streamed runner for MiniMaxAI/MiniMax-H3-Image."""

    def __init__(
        self,
        model_dir: Path,
        prefetch: bool = True,
        dit_config: H3DiTConfig | None = None,
        vae_config: H3VAEConfig | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.prefetch = bool(prefetch)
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
    ) -> bytes:
        """Run Stage 1 (Encode) -> Stage 2 (6-step 50-layer SSD DiT) -> Stage 3 (ViT VAE)."""
        del temperature, top_p, live_preview
        validate_h3_resolution(width, height)
        scheduler = PDD6StepScheduler(
            num_inference_steps=self.dit_cfg.num_inference_steps,
            guidance_scale=self.dit_cfg.guidance_scale,
        )
        scheduler.validate_negative_prompt(negative_prompt)

        t0 = time.monotonic()
        total_layers = self.dit_cfg.num_layers
        total_steps = scheduler.num_inference_steps

        def _emit(phase: str, step: int, layer_idx: int) -> None:
            if on_progress is None:
                return
            cancel = on_progress(
                GenerationProgress(
                    step=step,
                    max_tokens=total_steps,
                    tokens_per_sec=0.0,
                    rows_done=layer_idx,
                    rows_total=total_layers,
                    phase=phase,
                    pool_resident_mb=_active_mb(),
                    extra={"elapsed_sec": round(time.monotonic() - t0, 2)},
                )
            )
            if cancel:
                raise RuntimeError("Generation cancelled")

        # ------------------------------------------------------------------ #
        # Stage 1: Text & Reference Encoding (Streamed, Then Unloaded)       #
        # ------------------------------------------------------------------ #
        text_enc: Qwen3VLStreamTextEncoder | None = Qwen3VLStreamTextEncoder(
            self.model_dir,
            hidden_size=self.dit_cfg.text_hidden_size,
            num_layers=self.dit_cfg.text_layer_idx,
            num_heads=self.dit_cfg.text_num_heads,
            num_kv_heads=self.dit_cfg.text_num_kv_heads,
            head_dim=self.dit_cfg.text_head_dim,
            intermediate_size=self.dit_cfg.text_intermediate_size,
        )
        text_embeds = text_enc.encode_prompt(
            prompt,
            on_layer=lambda l_idx, n_l: _emit(
                f"Stage 1/3: Encoding Prompt [Layer {l_idx}/{n_l}]", 0, l_idx
            ),
        )

        ref_latents: list[mx.array] = []
        if reference_images:
            if len(reference_images) > self.dit_cfg.max_ref_images:
                raise ValueError(
                    f"At most {self.dit_cfg.max_ref_images} reference images are supported"
                )
            vae_enc: H3ImageVAEEncoder | None = H3ImageVAEEncoder.from_pretrained(
                self.model_dir, self.vae_cfg
            )
            for ref in reference_images:
                pil_img = ref if isinstance(ref, Image.Image) else Image.open(ref)
                ref_latents.append(vae_enc.encode_pil(pil_img))
            del vae_enc

        n_refs = len(ref_latents)
        packed = pack_single_stream_conditioning(
            text_embeds,
            ref_latents=ref_latents or None,
            patch_size=self.dit_cfg.patch_size,
            max_ref_images=self.dit_cfg.max_ref_images,
        )
        del text_enc, text_embeds, ref_latents
        gc.collect()
        mx.clear_cache()

        # ------------------------------------------------------------------ #
        # Stage 2: Layer-by-Layer SSD-Streamed 33.1B DiT (6 Steps)           #
        # ------------------------------------------------------------------ #
        # MiniMax-H3-Image generates sizes under 4 MP at 4 MP and downscales,
        # except for tiny synthetic test grids (< 256px).
        gen_w, gen_h = width, height
        if width >= 256 and height >= 256 and (width * height) < (2048 * 2048):
            import math
            scale = math.sqrt((2048.0 * 2048.0) / float(width * height))
            gen_w = min(4096, max(32, int(round(width * scale / 32.0)) * 32))
            gen_h = min(4096, max(32, int(round(height * scale / 32.0)) * 32))

        lat_h = gen_h // self.dit_cfg.vae_spatial_downsample
        lat_w = gen_w // self.dit_cfg.vae_spatial_downsample
        mx.random.seed(int(seed))
        latents = mx.random.normal(
            (1, lat_h, lat_w, self.dit_cfg.latent_channels)
        ).astype(mx.bfloat16)

        resident_head: H3DiTResidentHead | None = H3DiTResidentHead.from_pretrained(
            self.model_dir, self.dit_cfg
        )
        loader = LayerStreamLoader(self.model_dir, self.dit_cfg, prefetch=self.prefetch)
        timesteps = scheduler.timesteps()

        try:
            for step_idx, t_val in enumerate(timesteps):
                img_patches, gh, gw = patchify_latents_2x2(
                    latents, patch_size=self.dit_cfg.patch_size
                )
                n_img = int(img_patches.shape[1])
                img_coords = build_grid_coords(
                    stream_id=int(packed.text_coords.shape[0]) + n_refs, gh=gh, gw=gw
                )

                img_h, txt_h, ref_h = resident_head.project_inputs(
                    img_patches, packed.text_embeds, packed.ref_patches, packed.text_coords
                )
                seq_parts = [img_h, txt_h]
                coord_parts = [img_coords, packed.text_coords]
                if ref_h is not None and packed.ref_coords is not None:
                    seq_parts.append(ref_h)
                    coord_parts.append(packed.ref_coords)

                x = mx.concatenate(seq_parts, axis=1)
                coords = mx.concatenate(coord_parts, axis=0)
                cond = resident_head.embed_timestep(t_val).astype(mx.bfloat16)
                mx.eval(x, coords, cond)

                if self.prefetch:
                    loader.schedule_prefetch(0)

                for layer_idx in range(total_layers):
                    _emit(
                        f"Stage 2/3: Denoising [Step {step_idx + 1}/{total_steps} · Layer {layer_idx + 1}/{total_layers}]",
                        step_idx + 1,
                        layer_idx + 1,
                    )
                    if self.prefetch and layer_idx + 1 < total_layers:
                        loader.schedule_prefetch(layer_idx + 1)

                    layer = loader.acquire_layer(layer_idx)
                    x = layer(x, coords, step_idx=step_idx, n_img=n_img)
                    mx.eval(x)
                    del layer
                    mx.clear_cache()

                vel_patches = resident_head.project_output(x[:, :n_img, :], cond, step_idx=step_idx)
                vel_latents = unpatchify_latents_2x2(
                    vel_patches, gh, gw, self.dit_cfg.latent_channels, self.dit_cfg.patch_size
                )
                latents = scheduler.step(vel_latents, step_idx, latents)
                mx.eval(latents)
        finally:
            loader.close()
            del resident_head, packed
            gc.collect()
            mx.clear_cache()

        # ------------------------------------------------------------------ #
        # Stage 3: 2D ViT VAE Pixel Decode (Load on Demand, Then Unload)     #
        # ------------------------------------------------------------------ #
        _emit("Stage 3/3: Decoding VAE", total_steps, total_layers)
        vae_dec: H3ViTVAEDecoder | None = H3ViTVAEDecoder.from_pretrained(
            self.model_dir, self.vae_cfg
        )
        png_bytes = vae_dec.decode_to_png(latents)
        if (gen_w, gen_h) != (width, height):
            import io
            img = Image.open(io.BytesIO(png_bytes)).resize((width, height), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            png_bytes = buf.getvalue()
        del vae_dec, latents
        gc.collect()
        mx.clear_cache()
        return png_bytes
