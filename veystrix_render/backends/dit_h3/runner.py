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
    H3TextEncoder,
    build_grid_coords,
    pack_single_stream_conditioning,
    patchify_latents_2x2,
    unpatchify_latents_2x2,
)
from veystrix_render.backends.dit_h3.vae import H3ImageVAEEncoder, H3ViTVAEDecoder


@dataclass
class H3ModelStatus:
    """Readiness status for converted MiniMax-H3-Image shards."""

    model_dir: Path
    ready: bool
    message: str


def inspect_h3_status(model_dir: Path) -> H3ModelStatus:
    """Check whether converted H3-Image per-layer shards exist."""
    if not model_dir.exists():
        return H3ModelStatus(
            model_dir=model_dir,
            ready=False,
            message=f"H3-Image directory not found: {model_dir}",
        )
    has_manifest = (model_dir / "h3_manifest.json").exists()
    has_layer0 = (model_dir / "layer_00.safetensors").exists()
    if has_manifest and has_layer0:
        return H3ModelStatus(model_dir=model_dir, ready=True, message="H3-Image Ready")
    return H3ModelStatus(
        model_dir=model_dir,
        ready=False,
        message="Run `veystrix-render download --model h3-image` and `veystrix-render convert --model h3-image`.",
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
        self.vae_cfg = vae_config or (
            H3VAEConfig.from_json(self.model_dir / "vae_config.json")
            if (self.model_dir / "vae_config.json").exists()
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
        del temperature, top_p, live_preview  # Fixed 6-step deterministic flow matching.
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
        # Stage 1: Text & Reference Encoding (Run Once, Then Unload)         #
        # ------------------------------------------------------------------ #
        _emit("Encoding", 0, 0)
        text_enc: H3TextEncoder | None = H3TextEncoder.from_pretrained(
            self.model_dir,
            hidden_size=self.dit_cfg.text_hidden_size,
            target_layer=self.dit_cfg.text_layer_idx,
        )
        tok_path = self.model_dir / "tokenizer.json"
        text_embeds = text_enc.encode_prompt(prompt, tokenizer_path=tok_path)

        ref_latents: list[mx.array] = []
        if reference_images:
            if len(reference_images) > self.dit_cfg.max_ref_images:
                raise ValueError(
                    f"At most {self.dit_cfg.max_ref_images} reference images are supported"
                )
            vae_enc: H3ImageVAEEncoder | None = H3ImageVAEEncoder(self.vae_cfg)
            for ref in reference_images:
                pil_img = ref if isinstance(ref, Image.Image) else Image.open(ref)
                ref_latents.append(vae_enc.encode_pil(pil_img))
            del vae_enc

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
        lat_h = height // self.dit_cfg.vae_spatial_downsample
        lat_w = width // self.dit_cfg.vae_spatial_downsample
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
                img_coords = build_grid_coords(stream_id=1, gh=gh, gw=gw)

                img_h, txt_h, ref_h = resident_head.project_inputs(
                    img_patches, packed.text_embeds, packed.ref_patches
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
                        f"Denoising Step {step_idx + 1}/{total_steps} · Layer {layer_idx + 1}/{total_layers}",
                        step_idx + 1,
                        layer_idx + 1,
                    )
                    if self.prefetch and layer_idx + 1 < total_layers:
                        loader.schedule_prefetch(layer_idx + 1)

                    layer = loader.acquire_layer(layer_idx)
                    x = layer(x, cond, coords)
                    mx.eval(x)
                    del layer
                    mx.clear_cache()

                vel_patches = resident_head.project_output(x[:, :n_img, :], cond)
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
        _emit("Decoding VAE", total_steps, total_layers)
        vae_dec: H3ViTVAEDecoder | None = H3ViTVAEDecoder.from_pretrained(
            self.model_dir, self.vae_cfg
        )
        png_bytes = vae_dec.decode_to_png(latents)
        del vae_dec, latents
        gc.collect()
        mx.clear_cache()
        return png_bytes
