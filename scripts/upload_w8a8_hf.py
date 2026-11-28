#!/usr/bin/env python3
"""Write the Hugging Face model card and upload MiniMax-H3-Image-MLX-w8a8."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

DEFAULT_MODEL_DIR = Path.home() / "models" / "MiniMax-H3-Image-MLX-w8a8"
DEFAULT_REPO_ID = "Joyboyreturns/MiniMax-H3-Image-MLX-w8a8"

MODEL_CARD = """---
license: other
license_name: minimax-h3-image-community-license
base_model:
  - MiniMaxAI/MiniMax-H3-Image
  - VisualInference/MiniMax-H3-Image-MLX-bf16
tags:
  - mlx
  - apple-silicon
  - metal
  - w8a8
  - convrot
  - text-to-image
  - image-editing
pipeline_tag: text-to-image
---

# MiniMax-H3-Image-MLX-w8a8

ConvRot Sylvester W8A8 MLX/Metal weights for [`MiniMaxAI/MiniMax-H3-Image`](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image), converted from [`VisualInference/MiniMax-H3-Image-MLX-bf16`](https://huggingface.co/VisualInference/MiniMax-H3-Image-MLX-bf16) for SSD-streamed execution in [Veystrix-Render](https://github.com/Veystrix/Veystrix-Render).

## Format & Precision Details

- **Quantization:** ConvRot Sylvester FWHT-256 + per-channel INT8 W8A8 (`vr_fwht256_quant.metal` + `vr_w8a8_m4.metal`).
- **On-Disk Fused Projections:** `attn.to_qkv` (DiT), `self_attn.qkv_proj` (Text Encoder), and `mlp.gate_up_proj` (Text Encoder).
- **Full-Precision Components:** `core`, `refiner`, `modulation`, `embed`, `visual`, and `vae` are kept in full precision.

## Usage with Veystrix-Render

```bash
veystrix-render download
veystrix-render web
```

Measured on a 16 GB M4 MacBook Air (`1024x1024`, 6 steps):
- Stage 1 (Text Encoder): `7.39 s` (`0.0 s` cached)
- Stage 2 (50-Layer DiT): `89.36 s`
- Stage 3 (VAE Decode): `3.05 s`
- Total: `99.80 s` at `1.58 GB` peak RAM (zero swap)

## Credits & License

- **Upstream Model:** [`MiniMaxAI/MiniMax-H3-Image`](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image)
- **BF16 MLX Conversion:** [`VisualInference/MiniMax-H3-Image-MLX-bf16`](https://huggingface.co/VisualInference/MiniMax-H3-Image-MLX-bf16)
- **License:** Governed by the **MiniMax-H3-Image Community License** (which excludes the US, EU, UK, and South Korea, and requires written permission above $1M annual revenue or for third-party hosted services).
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload MiniMax-H3-Image-MLX-w8a8 to Hugging Face.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    model_dir = args.model_dir.expanduser().resolve()
    if not model_dir.is_dir():
        raise SystemExit(f"Model directory not found: {model_dir}")

    readme_path = model_dir / "README.md"
    readme_path.write_text(MODEL_CARD, encoding="utf-8")
    print(f"Wrote model card to {readme_path}")

    api = HfApi()
    who = api.whoami()
    print(f"Authenticated as: {who.get('name')}")

    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
    print(f"Uploading {model_dir} to https://huggingface.co/{args.repo_id} ...")
    if hasattr(api, "upload_large_folder"):
        api.upload_large_folder(
            folder_path=str(model_dir),
            repo_id=args.repo_id,
            repo_type="model",
            num_workers=args.num_workers,
        )
    else:
        from huggingface_hub import CommitOperationAdd

        existing = set(api.list_repo_files(repo_id=args.repo_id, repo_type="model"))
        all_files = sorted(
            (p for p in model_dir.rglob("*") if p.is_file() and not p.name.startswith(".")),
            key=lambda p: p.stat().st_size,
        )
        pending = [
            p for p in all_files
            if p.relative_to(model_dir).as_posix() not in existing
        ]
        print(f"Found {len(all_files)} local files ({len(pending)} remaining to upload).")
        batch_size = 8
        for i in range(0, len(pending), batch_size):
            batch = pending[i : i + batch_size]
            ops = [
                CommitOperationAdd(
                    path_in_repo=p.relative_to(model_dir).as_posix(),
                    path_or_fileobj=str(p),
                )
                for p in batch
            ]
            names = ", ".join(op.path_in_repo for op in ops)
            print(f"[{i + 1}-{i + len(batch)}/{len(pending)}] Committing: {names}", flush=True)
            api.create_commit(
                repo_id=args.repo_id,
                repo_type="model",
                operations=ops,
                commit_message=f"Upload batch {i // batch_size + 1} ({len(batch)} files)",
            )
    print(f"Upload complete: https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
