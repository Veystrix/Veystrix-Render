"""Command-line interface for Veystrix-Render (v0.1.0 MiniMax-H3-Image Edition)."""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
from pathlib import Path

from veystrix_render import __version__
from veystrix_render.backends.dit_h3.config import (
    H3_COMMUNITY_LICENSE_NOTICE,
    resolve_h3_auto_size,
    validate_h3_resolution,
)
from veystrix_render.backends.dit_h3.convert import convert_h3_checkpoint
from veystrix_render.backends.dit_h3.quantize import convert_h3_to_w8a8
from veystrix_render.backends.dit_h3.runner import MiniMaxH3Runner, inspect_h3_status
from veystrix_render.web.server import start_web_studio

DEFAULT_H3_MLX_W8A8_REPO = "Joyboyreturns/MiniMax-H3-Image-MLX-w8a8"
DEFAULT_H3_MLX_BF16_REPO = "VisualInference/MiniMax-H3-Image-MLX-bf16"
DEFAULT_H3_LOCAL_W8A8_DIR = Path.home() / "models" / "MiniMax-H3-Image-MLX-w8a8"
DEFAULT_H3_LOCAL_BF16_DIR = Path.home() / "models" / "MiniMax-H3-Image-MLX-bf16"
DEFAULT_H3_FALLBACK_DIR = Path.home() / ".veystrix-render" / "models" / "minimax-h3-image"


def resolve_default_h3_dir() -> Path:
    """Prefer local ConvRot W8A8 Metal tier (2x faster SSD I/O) or BF16 tier if present."""
    if DEFAULT_H3_LOCAL_W8A8_DIR.exists():
        return DEFAULT_H3_LOCAL_W8A8_DIR
    if DEFAULT_H3_LOCAL_BF16_DIR.exists():
        return DEFAULT_H3_LOCAL_BF16_DIR
    return DEFAULT_H3_FALLBACK_DIR


def _cmd_doctor(_args: argparse.Namespace) -> int:
    import mlx.core as mx

    chip = platform.processor() or platform.machine()
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
        if out:
            chip = out
    except Exception:
        pass

    ram_gb = 0.0
    try:
        mem_bytes = int(
            subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        )
        ram_gb = mem_bytes / (1024.0**3)
    except Exception:
        pass

    metal_ok = False
    try:
        metal_ok = bool(mx.metal.is_available())
    except Exception:
        pass

    free_gb = shutil.disk_usage(Path.home()).free / (1024.0**3)
    h3_dir = resolve_default_h3_dir()
    h3_status = inspect_h3_status(h3_dir)

    print(f"Veystrix-Render v{__version__} Doctor")
    print(f"  Chip        : {chip}")
    print(f"  Unified RAM : {ram_gb:.1f} GB")
    print(f"  MLX / Metal : {'available' if metal_ok else 'unavailable'}")
    print(f"  Free SSD    : {free_gb:.1f} GB")
    print(f"  H3-Image    : {h3_status.message} ({h3_dir})")
    print(f"  License     : {H3_COMMUNITY_LICENSE_NOTICE}")
    return 0


def _cmd_download(args: argparse.Namespace) -> int:
    from huggingface_hub import snapshot_download

    tier = getattr(args, "tier", "w8a8")
    default_repo = DEFAULT_H3_MLX_W8A8_REPO if tier == "w8a8" else DEFAULT_H3_MLX_BF16_REPO
    default_dir = DEFAULT_H3_LOCAL_W8A8_DIR if tier == "w8a8" else DEFAULT_H3_LOCAL_BF16_DIR
    repo = args.repo or default_repo
    out_dir = Path(args.out or default_dir)
    print(f"Notice: {H3_COMMUNITY_LICENSE_NOTICE}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {repo} ({tier}) into {out_dir}...")
    snapshot_download(repo_id=repo, local_dir=str(out_dir))
    print("Download complete.")
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    summary = convert_h3_checkpoint(Path(args.src), Path(args.dst))
    print(
        f"Converted H3-Image into {summary.output_dir}: "
        f"{summary.dit_layers_written} BF16 DiT layers, "
        f"{summary.resident_tensors} FP32 resident tensors, "
        f"{summary.encoder_tensors} encoder tensors, "
        f"{summary.vae_tensors} VAE decoder tensors."
    )
    return 0


def _cmd_convert_w8a8(args: argparse.Namespace) -> int:
    src = Path(args.src) if args.src else DEFAULT_H3_LOCAL_BF16_DIR
    dst = Path(args.dst) if args.dst else DEFAULT_H3_LOCAL_W8A8_DIR
    out = convert_h3_to_w8a8(src, dst, delete_source_blocks=bool(args.in_place))
    print(f"ConvRot W8A8 Metal tier ready at {out}")
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    refs = [Path(p) for p in (args.ref or [])]
    if args.size.lower().strip() == "auto":
        if not refs:
            raise ValueError("--size auto requires at least one --ref image")
        width, height = resolve_h3_auto_size(refs[0])
    else:
        parts = args.size.lower().strip().split("x")
        if len(parts) != 2:
            raise ValueError(f"Invalid resolution '{args.size}'; expected WxH or 'auto'")
        width, height = int(parts[0]), int(parts[1])
    validate_h3_resolution(width, height)
    model_dir = Path(args.model_dir) if args.model_dir else resolve_default_h3_dir()
    runner = MiniMaxH3Runner(
        model_dir=model_dir,
        prefetch=not args.no_prefetch,
        stream=False if getattr(args, "resident", False) else None,
        cache_limit_gb=getattr(args, "cache_limit_gb", 0.5),
        batch_tiles=getattr(args, "batch_tiles", 16),
        resident_blocks=getattr(args, "resident_blocks", 0),
    )
    png_bytes = runner.generate_image(
        prompt=args.prompt,
        width=width,
        height=height,
        seed=args.seed,
        live_preview=args.live_preview,
        reference_images=refs or None,
        negative_prompt=args.negative_prompt,
        quality_mode=getattr(args, "quality_mode", "fast"),
        speed_preset=getattr(args, "speed_preset", None),
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(png_bytes)
    print(f"Saved {out_path} ({width}x{height})")
    return 0


def _cmd_web(args: argparse.Namespace) -> int:
    start_web_studio(
        port=args.port,
        open_browser=not args.no_open,
        output_dir=Path(args.output_dir),
        h3_model_dir=Path(args.h3_model_dir) if args.h3_model_dir else resolve_default_h3_dir(),
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="veystrix-render",
        description="SSD-streamed local MiniMax-H3-Image generation for Apple Silicon.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command")

    p_doc = sub.add_parser("doctor", help="Check Apple Silicon, RAM, MLX/Metal, SSD, and model status.")
    p_doc.set_defaults(func=_cmd_doctor)

    p_web = sub.add_parser("web", help="Start the local Web Studio and open browser.")
    p_web.add_argument("--port", type=int, default=8090)
    p_web.add_argument("--no-open", action="store_true", help="Do not launch browser.")
    p_web.add_argument("--h3-model-dir", type=Path, default=None)
    p_web.add_argument("--output-dir", type=Path, default=Path("outputs"))
    p_web.set_defaults(func=_cmd_web)

    p_dl = sub.add_parser("download", help="Download H3-Image weights (defaults to 49 GB ConvRot W8A8 tier).")
    p_dl.add_argument("--model", choices=["h3-image"], default="h3-image")
    p_dl.add_argument("--tier", choices=["w8a8", "bf16"], default="w8a8", help="Weight tier to download.")
    p_dl.add_argument("--repo", default=None, help="Override Hugging Face repo ID.")
    p_dl.add_argument("--out", type=Path, default=None)
    p_dl.set_defaults(func=_cmd_download)

    p_conv = sub.add_parser("convert", help="Pack SSD-streamed BF16 shards.")
    p_conv.add_argument("--model", choices=["h3-image"], default="h3-image")
    p_conv.add_argument("src", type=Path, help="Source Hugging Face checkpoint directory.")
    p_conv.add_argument("dst", type=Path, help="Destination SSD-streamed directory.")
    p_conv.set_defaults(func=_cmd_convert)

    p_w8 = sub.add_parser(
        "convert-w8a8",
        help="Stream-convert local BF16 H3-Image weights to ConvRot W8A8 INT8 for M4 Metal GEMM (2x less SSD I/O).",
    )
    p_w8.add_argument("--src", type=Path, default=None, help="Source BF16 tier directory.")
    p_w8.add_argument("--dst", type=Path, default=None, help="Destination W8A8 tier directory.")
    p_w8.add_argument(
        "--in-place",
        action="store_true",
        help="Delete each BF16 block immediately after its W8A8 shard is written (<1 GB extra disk needed).",
    )
    p_w8.set_defaults(func=_cmd_convert_w8a8)

    p_gen = sub.add_parser("generate", help="Generate an image from a text prompt.")
    p_gen.add_argument("prompt", type=str)
    p_gen.add_argument("--model", choices=["h3-image"], default="h3-image")
    p_gen.add_argument("--size", default="1024x1024")
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--out", type=Path, default=Path("output.png"))
    p_gen.add_argument("--live-preview", action="store_true")
    p_gen.add_argument("--no-prefetch", action="store_true", help="Disable background async prefetch.")
    p_gen.add_argument("--resident", action="store_true", help="Keep DiT blocks resident in RAM (high-memory Macs).")
    p_gen.add_argument("--quality-mode", choices=["fast", "4mp"], default="fast")
    p_gen.add_argument("--speed-preset", choices=["turbo", "balanced", "ultra"], default=None)
    p_gen.add_argument("--resident-blocks", type=int, default=0)
    p_gen.add_argument("--cache-limit-gb", type=float, default=0.5)
    p_gen.add_argument("--batch-tiles", type=int, default=16)
    p_gen.add_argument("--ref", action="append", default=None, help="Reference image path (up to 16).")
    p_gen.add_argument("--negative-prompt", default=None)
    p_gen.add_argument("--model-dir", type=Path, default=None)
    p_gen.set_defaults(func=_cmd_generate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        return _cmd_web(
            argparse.Namespace(
                port=8090,
                no_open=False,
                h3_model_dir=None,
                output_dir=Path("outputs"),
            )
        )
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
