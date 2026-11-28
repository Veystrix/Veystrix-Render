# Changelog

All notable changes to `Veystrix-Render` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-11-28

### Added
- **SSD-Streamed `MiniMaxAI/MiniMax-H3-Image` Engine (`veystrix_render/backends/dit_h3/`):**
  - Clean-room M4-native **ConvRot W8A8 Metal kernels** (`vr_fwht256_quant.metal` with register-level `simd_shuffle_xor` Sylvester FWHT-256 + `vr_w8a8_m4.metal` single-buffered 10.2 KB bank-conflict-free SIMD-group GEMM).
  - On-disk fused `attn.to_qkv` (DiT), `self_attn.qkv_proj` (TE), and `mlp.gate_up_proj` (TE) projections with streaming block-by-block `--in-place` converter (`veystrix-render convert-w8a8 --in-place`).
  - Zero-copy page-aligned `os.preadv` background prefetcher with macOS `F_NOCACHE` + `F_RDAHEAD=0` and double-buffered `mx.async_eval` GPU pipelining (~1.58 GB peak RAM on 16 GB M4 MacBook Air).
  - Stage 1 Qwen3-VL 50-layer text encoder with row-only embedding reads (~20 KB vs 1.55 GB), LRU prompt cache, and VisionTower + DeepStack + M-RoPE multi-reference editing (`<Picture 1..16>`).
  - Stage 3 batched 24-layer 2D ViT VAE decoder with cached 2D RoPE and `<5 ms` live latent preview.
- **Light-Themed Local Web Studio (`veystrix_render/web/`):**
  - 3-pane workspace (Studio Canvas with zoom/pan + live 3-stage HUD, draggable Node Pipeline Graph with Workflow JSON import/export, and A/B Split Compare), FIFO queue, persistent disk gallery, batch variations (`1×/2×/4×`), `<Picture 1..16>` paste tray, and Dark mode toggle.
- **Distribution & CLI (`veystrix_render/cli.py`):**
  - H3-Image-only v0.1.0 CLI (`doctor`, `download`, `convert`, `convert-w8a8`, `generate`, `web`) defaulting `download` to `Joyboyreturns/MiniMax-H3-Image-MLX-w8a8`.
  - Apple Silicon `curl` installer (`install.sh`) and Homebrew formula (`veystrix/veystrix/veystrix-render`).
