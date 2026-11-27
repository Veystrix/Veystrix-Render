# Changelog

All notable changes to `Veystrix-Render` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
