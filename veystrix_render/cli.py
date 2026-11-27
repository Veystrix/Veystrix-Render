"""Command-line interface for Veystrix-Render."""

from __future__ import annotations

import argparse
from pathlib import Path

from veystrix_render import __version__
from veystrix_render.backends.ar_image.prompt_grid import parse_resolution
from veystrix_render.backends.ar_image.runner import NemotronImageRunner
from veystrix_render.convert import convert_checkpoint, stream_download_and_convert
from veystrix_render.web.server import start_web_studio

DEFAULT_REPO_ID = "nvidia/Nemotron-Labs-Image-30B-A3B"
DEFAULT_MODEL_DIR = Path.home() / ".veystrix-render" / "models" / "nemotron-image-30b-g64"


def _cmd_download(args: argparse.Namespace) -> int:
    from huggingface_hub import snapshot_download

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {args.repo} into {out_dir}...")
    snapshot_download(repo_id=args.repo, local_dir=str(out_dir))
    print("Download complete.")
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    if args.stream:
        summary = stream_download_and_convert(
            repo_id=DEFAULT_REPO_ID,
            dst_dir=Path(args.dst),
            raw_dir=Path(args.src),
        )
    else:
        summary = convert_checkpoint(Path(args.src), Path(args.dst))
    print(
        f"Converted into {summary.output_dir}: "
        f"{summary.routed_4bit_tensors} routed Q4-G64, "
        f"{summary.shared_8bit_tensors} shared Q8-G64, "
        f"{summary.bf16_tensors} bf16 tensors."
    )
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    width, height = parse_resolution(args.size)
    runner = NemotronImageRunner(model_dir=Path(args.model_dir))
    png_bytes = runner.generate_image(
        prompt=args.prompt,
        width=width,
        height=height,
        seed=args.seed,
        temperature=args.temperature,
        top_p=args.top_p,
        live_preview=args.live_preview,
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
        model_dir=Path(args.model_dir),
        output_dir=Path(args.output_dir),
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="veystrix-render",
        description="SSD-streamed local image generation for Apple Silicon.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command")

    p_web = sub.add_parser("web", help="Start the local Web Studio and open browser.")
    p_web.add_argument("--port", type=int, default=8090)
    p_web.add_argument("--no-open", action="store_true", help="Do not launch browser.")
    p_web.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p_web.add_argument("--output-dir", type=Path, default=Path("outputs"))
    p_web.set_defaults(func=_cmd_web)

    p_dl = sub.add_parser("download", help="Download upstream tokenizer and weights.")
    p_dl.add_argument("--repo", default=DEFAULT_REPO_ID)
    p_dl.add_argument("--out", type=Path, default=Path.home() / ".veystrix-render" / "raw")
    p_dl.set_defaults(func=_cmd_download)

    p_conv = sub.add_parser("convert", help="Pack group-64 4-bit/8-bit/bf16 SSD shards.")
    p_conv.add_argument("src", type=Path, help="Source Hugging Face checkpoint directory.")
    p_conv.add_argument("dst", type=Path, help="Destination SSD-streamed directory.")
    p_conv.add_argument("--stream", action="store_true", help="Stream-download and convert shard by shard.")
    p_conv.set_defaults(func=_cmd_convert)

    p_gen = sub.add_parser("generate", help="Generate an image from a text prompt.")
    p_gen.add_argument("prompt", type=str)
    p_gen.add_argument("--size", default="1024x1024")
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--temperature", type=float, default=0.9)
    p_gen.add_argument("--top-p", type=float, default=1.0)
    p_gen.add_argument("--out", type=Path, default=Path("output.png"))
    p_gen.add_argument("--live-preview", action="store_true")
    p_gen.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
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
                model_dir=DEFAULT_MODEL_DIR,
                output_dir=Path("outputs"),
            )
        )
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
