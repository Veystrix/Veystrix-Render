# Veystrix-Render

**Veystrix-Render** (`v0.1.0`) is a standalone, Apache 2.0 macOS engine for SSD-streamed local image generation on Apple Silicon, engineered for 16 GB unified-memory Macs (such as the M4 MacBook Air).

## Supported Models

### 1. `MiniMaxAI/MiniMax-H3-Image` (33.1B Dense Single-Stream DiT, 6-Step)
- **3-Stage Memory-Disciplined Pipeline (~2.5–4.0 GB peak RAM at 1024x1024):**
  1. **Stage 1 (Encode & Unload):** Runs the Qwen3-VL 50th-layer text encoder and optional Image VAE CNN encoder (up to 16 reference images), packs into a single-stream conditioning sequence, then drops encoders and calls `mx.clear_cache()`.
  2. **Stage 2 (SSD-Streamed 50-Layer DiT, Fixed 6 Steps):** Streams `layer_00.safetensors` … `layer_49.safetensors` in **BF16** (with small embeddings/timestep/output head resident in **FP32**) using a 1-layer single-thread async prefetch (`--no-prefetch` fallback) and PDD-distilled 6-step flow matching (`guidance_scale=1.0`).
  3. **Stage 3 (On-Demand 2D ViT VAE Decode):** Loads the 24-layer 2D ViT VAE decoder (`16x` spatial downsampling, `24` channels), renders RGB PNG (1024x1024 up to 4096x4096), and unloads.

```bash
veystrix-render download --model h3-image
veystrix-render convert --model h3-image ~/.veystrix-render/raw-h3 ~/.veystrix-render/models/minimax-h3-image
veystrix-render generate "a sunlit alpine valley" --model h3-image --size 1024x1024 --seed 42 --out valley.png
# Multi-reference editing (up to 16 images):
veystrix-render generate "studio portrait in golden light" --model h3-image --ref subject.png --out portrait.png
```

### 2. `nvidia/Nemotron-Labs-Image-30B-A3B` (AR-MoE)
- **SSD-Streamed 30B-A3B Autoregressive Image Generation:** Runs `nvidia/Nemotron-Labs-Image-30B-A3B` (52-layer hybrid Mamba-2 + GQA + Sparse MoE) with an S3-FIFO expert pool and bounded `<= 4` thread positioned reads (`pread`) so peak MLX/process RAM stays under `11.8 GB` and swap under `3 GB`.
- **Group-64 Mixed-Precision Packer:** Quantizes routed experts to 4-bit (`group_size=64`), shared experts to 8-bit (`group_size=64`), and preserves `lm_head`, router, norms, convolutions, embeddings, and the 196,560-entry Leech-lattice codebook in `bfloat16`.
- **`lm_head` Visual-Row RAM Slicing:** Once `<|img_start|>` is emitted, `lm_head` matmuls are restricted to the 196,560 visual codebook rows plus `<|vis_row|>` and `<|img_end|>`, saving ~700 MB of hot RAM.
- **Clean-Room MLX `l24sq_vit` Pixel Decoder:** Reconstructs 16x16 Leech-lattice patches into RGB PNGs. In default mode, the S3-FIFO expert pool is trimmed after `<|img_end|>` before loading the ~0.63 GiB decoder; `--live-preview` reserves ~0.65 GiB headroom for progressive row-by-row decoding.
- **Local Web Studio:** Loopback HTTP/SSE server (`127.0.0.1:8090` with automatic open-port fallback), root `/` -> `/studio` and `/r/<job_id>` -> `/studio?job=<job_id>` redirects, automatic browser launch, live SSE metrics, cancel support, and local PNG gallery.
- **Phase 2 Ready:** Clean backend protocol (`veystrix_render/backends/base.py`) so block-streamed video DiTs can slot under `veystrix_render/backends/video/` without touching the autoregressive image engine.

## Installation

Requires macOS 14+ on Apple Silicon, Python 3.11+, CMake 3.24+, and Apple Clang (C++20).

```bash
git clone https://github.com/Veystrix/Veystrix-Render.git
cd Veystrix-Render
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Build the C++20 + Metal engine
MLX_ROOT=$(.venv/bin/python -c "import mlx.core, pathlib; print(pathlib.Path(mlx.core.__file__).parent)")
cmake -S cpp -B cpp/build -DMLX_ROOT="$MLX_ROOT"
cmake --build cpp/build -j4
```

## Usage

### 1. Download & Convert Weights

```bash
veystrix-render download --out ~/.veystrix-render/raw
veystrix-render convert ~/.veystrix-render/raw ~/.veystrix-render/models/nemotron-image-30b-g64
```

### 2. Launch the Local Web Studio

```bash
veystrix-render
# or explicitly:
veystrix-render web --port 8090
```

This starts the loopback server on `http://127.0.0.1:8090/`, prints the clickable URL, and opens it in your default browser (use `--no-open` for headless use). Every render receives a local permalink at `/r/<job_id>` redirecting to `/studio?job=<job_id>`.

### 3. CLI Image Generation

```bash
veystrix-render generate "a misty cedar forest at dawn" --size 1024x1024 --seed 42 --out forest.png
# Optional progressive preview mode:
veystrix-render generate "a misty cedar forest at dawn" --size 1184x880 --live-preview --out forest.png
```

Supported presets: `1024x1024`, `1184x880`, `1248x832`, `880x1184`, or any positive multiples of `16` fitting within `max_tokens=4352`.

## Testing

```bash
./cpp/build/test_s3fifo_pool
.venv/bin/pytest -v
```

## License

- **Veystrix-Render Source Code:** Licensed under the **Apache License, Version 2.0** (`Copyright 2026 Vardhanapu Kiran Vincent`). See [LICENSE](LICENSE) and [NOTICE](NOTICE).
- **MiniMax-H3-Image Weights:** `MiniMaxAI/MiniMax-H3-Image` weights are **not** included in this repository and are governed by the **MiniMax-H3-Image Community License** (which excludes the US, EU, UK, and South Korea, and requires written permission above \$1M annual revenue or for third-party hosted services).
- **Nemotron-Labs-Image-30B-A3B Weights:** `nvidia/Nemotron-Labs-Image-30B-A3B` weights are **not** included in this repository and are licensed by NVIDIA for **non-commercial research and evaluation only**. Users are responsible for complying with upstream model weight licenses.

