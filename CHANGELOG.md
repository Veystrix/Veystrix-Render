# Changelog

All notable changes to `Veystrix-Render` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Layer-by-layer SSD-streamed `MiniMaxAI/MiniMax-H3-Image` backend (`veystrix_render/backends/dit_h3/`):
  - Stage 1 Qwen3-VL 50th-layer text encoder + Image VAE CNN encoder (up to 16 reference images) with post-stage unload and `mx.clear_cache()`.
  - Stage 2 50-layer dense single-stream BF16 DiT (`hidden_size=5376`, 56 heads, `FFN=14336`, 3D multimodal RoPE, FP32 resident head), fixed 6-step PDD scheduler (`guidance_scale=1.0`), and 1-layer double-buffered single-thread SSD prefetch (`--no-prefetch` fallback).
  - Stage 3 24-layer 2D ViT VAE decoder (`16x` downsampling, 24 latent channels) supporting up to `4096x4096`.
  - Aligned `dit_h3` to `VisualInference/MiniMax-H3-Image-MLX-bf16` (zero-copy `mx.load` BF16, precomputed 7-timestep AdaLN tables, `pdd_proj_out.0..5` F32 heads, 2-layer `token_refiner`, streamed Qwen3-VL layers `0..49`, and 24-layer 2D ViT VAE with register tokens and latent mean/std).
  - Added `veystrix-render doctor`, `--size auto` for `<Picture 1>` aspect matching, drag-and-drop multi-reference badges in Web Studio, and defaulted CLI/Web Studio to `h3-image`.
  - Per-layer shard splitter (`veystrix-render convert --model h3-image <src> <dst>`).
  - CLI `--model h3-image` support for `download`, `convert`, and `generate` (`--ref`, `--no-prefetch`).
  - Web Studio model selector, license notice badges, multi-reference image upload, and stage/layer SSE progress.

## [0.1.0] - 2026-11-27

### Added
- Initial standalone release targeting Apple Silicon (16 GB M4 MacBook Air).
- C++20 + Metal `nemotron_h` SSD-streaming engine with S3-FIFO expert pool and token-ID streaming callback.
- Group-64 mixed-precision converter (`veystrix-render convert`) for 4-bit routed experts, 8-bit shared experts, and `bfloat16` dense/head/codebook weights.
- `lm_head` visual-row RAM slicer restricting visual token generation to the 196,560 Leech-lattice codebook rows plus `<|vis_row|>` and `<|img_end|>`.
- Clean-room MLX `l24sq_vit` pixel decoder with post-generation pool trim and optional `--live-preview` progressive row decoding.
- Prompt framing, resolution presets, and `(H/16) x (W/16)` codebook grid parser/validator.
- Local loopback Web Studio (`127.0.0.1:8090` with auto-port fallback), root `/ -> /studio` and `/r/<job_id>` permalink redirects, SSE progress streaming, cancel support, and local PNG gallery.
- CLI commands: `web`, `download`, `convert`, `generate`, and `--version`.
