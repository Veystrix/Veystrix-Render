# Veystrix-Render

**Veystrix-Render** (`v0.1.0`) is a standalone, Apache-2.0 macOS engine for SSD-streamed local image generation on Apple Silicon, engineered for 16 GB unified-memory Macs (such as the M4 MacBook Air).

## Architecture (`MiniMaxAI/MiniMax-H3-Image` — 33.1B Dense DiT, 6-Step)

1. **Stage 1 — Encode & Unload:** Runs the Qwen3-VL 50-layer text encoder with row-only embedding reads (~20 KB vs 1.55 GB), an LRU prompt cache (`0.0 s` on repeat prompts), and optional VisionTower + DeepStack + M-RoPE multi-reference editing (`<Picture 1>` … `<Picture 16>`), then unloads encoders and clears MLX cache.
2. **Stage 2 — M4-Native ConvRot W8A8 SSD-Streamed DiT (6 Steps):**
   - **Custom Metal Kernels:** `vr_fwht256_quant.metal` performs register-level `simd_shuffle_xor` Sylvester FWHT-256 rotation and dynamic INT8 activation quantization; `vr_w8a8_m4.metal` executes a single-buffered 10.2 KB bank-conflict-free SIMD-group W8A8 GEMM.
   - **On-Disk Fused Projections:** `attn.to_qkv` (DiT), `self_attn.qkv_proj` (TE), and `mlp.gate_up_proj` (TE) are fused on disk, while `core`, `refiner`, `modulation`, `embed`, `visual`, and `vae` remain full-precision.
   - **Zero-Copy Streaming:** Page-aligned `os.preadv` background prefetcher with macOS `F_NOCACHE` + `F_RDAHEAD=0` and double-buffered `mx.async_eval` GPU pipelining.
3. **Stage 3 — Batched 2D ViT VAE Decode:** Loads the 24-layer 2D ViT VAE decoder with cached 2D RoPE and `<5 ms` live latent preview, renders PNGs (`1024x1024` up to `4096x4096`), and unloads.

### Measured Performance (16 GB M4 MacBook Air, `1024x1024`, 6 Steps, W8A8)

| Stage | Time |
| --- | --- |
| Stage 1 (Text Encoder) | `7.39 s` (`0.0 s` cached) |
| Stage 2 (50-Layer DiT) | `89.36 s` |
| Stage 3 (VAE Decode) | `3.05 s` |
| **Total** | **`99.80 s`** |
| **Peak RAM** | **`1.58 GB` (zero swap)** |

## Web Studio

The built-in light-themed 3-pane Web Studio (`127.0.0.1:8090` with automatic open-port fallback) provides:
- **Studio Canvas:** Zoom/pan viewport, live 3-stage HUD, and A/B Split Compare.
- **Node Pipeline Graph:** Draggable node graph with Workflow JSON import/export.
- **Queue & Gallery:** FIFO render queue, persistent disk gallery with `/r/<job_id>` permalinks, batch variations (`1×`/`2×`/`4×`), `<Picture 1..16>` reference paste tray, and Dark mode toggle.

## Installation

Requires macOS on Apple Silicon (`arm64`) and Python 3.11+.

### Homebrew

```bash
brew install veystrix/veystrix/veystrix-render
```

### `curl` Installer

```bash
curl -fsSL https://raw.githubusercontent.com/Veystrix/Veystrix-Render/main/install.sh | bash
```

## Quick Start

```bash
veystrix-render doctor
veystrix-render download
veystrix-render web
```

### CLI Examples

```bash
# Text-to-image (1024x1024, 6 steps)
veystrix-render generate "a sunlit alpine valley with a clear mountain lake" --size 1024x1024 --seed 42 --out valley.png

# Multi-reference editing using <Picture 1>, <Picture 2>, ... (up to 16 images)
veystrix-render generate "studio portrait of <Picture 1> in golden light" --size auto --ref subject.png --out portrait.png

# Optional BF16 tier download or in-place BF16 -> W8A8 conversion
veystrix-render download --tier bf16
veystrix-render convert-w8a8 --in-place
```

## Testing (From Source)

```bash
git clone https://github.com/Veystrix/Veystrix-Render.git
cd Veystrix-Render
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v
```

## License

- **Veystrix-Render Source Code:** Licensed under the **Apache License, Version 2.0** (`Copyright 2026 Vardhanapu Kiran Vincent`). See [LICENSE](LICENSE) and [NOTICE](NOTICE).
- **MiniMax-H3-Image Weights:** `MiniMaxAI/MiniMax-H3-Image` weights are **not** included in this repository and are governed by the **MiniMax-H3-Image Community License** (which excludes the US, EU, UK, and South Korea, and requires written permission above \$1M annual revenue or for third-party hosted services).
