"""Synthetic unit tests for MiniMax-H3-Image 3-stage SSD-streamed pipeline."""

import base64
import io
import json
import threading
import time
import urllib.request
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from PIL import Image
from safetensors.numpy import save_file

from veystrix_render.backends.dit_h3.config import (
    H3DiTConfig,
    H3VAEConfig,
    validate_h3_resolution,
)
from veystrix_render.backends.dit_h3.convert import convert_h3_checkpoint
from veystrix_render.backends.dit_h3.runner import MiniMaxH3Runner
from veystrix_render.backends.dit_h3.scheduler import DEFAULT_PDD_SIGMAS, PDD6StepScheduler
from veystrix_render.backends.dit_h3.text_encoder import pack_single_stream_conditioning
from veystrix_render.cli import build_parser
from veystrix_render.web.server import create_studio_server


def test_pdd_6step_scheduler_math_and_guards() -> None:
    sched = PDD6StepScheduler(num_inference_steps=6, guidance_scale=1.0)
    sigs = sched.sigmas()
    assert tuple(sigs) == DEFAULT_PDD_SIGMAS
    assert len(sigs) == 7
    assert sigs[0] == pytest.approx(1.0)
    assert sigs[-1] == pytest.approx(0.0)
    assert all(sigs[i] > sigs[i + 1] for i in range(6))

    x = mx.ones((1, 4, 4, 24), dtype=mx.bfloat16)
    v = mx.ones((1, 4, 4, 24), dtype=mx.bfloat16)
    nxt = sched.step(v, 0, x)
    mx.eval(nxt)
    assert nxt.dtype == mx.bfloat16
    expected = 1.0 + (sigs[0] - sigs[1]) * 1.0
    assert float(nxt[0, 0, 0, 0]) == pytest.approx(expected, abs=1e-2)

    with pytest.raises(ValueError):
        PDD6StepScheduler(num_inference_steps=10)
    with pytest.raises(ValueError):
        PDD6StepScheduler(guidance_scale=3.5)
    with pytest.warns(UserWarning):
        PDD6StepScheduler.validate_negative_prompt("blurry")


def test_reference_image_packing_and_limit() -> None:
    txt = mx.zeros((1, 8, 5120), dtype=mx.bfloat16)
    refs = [mx.zeros((1, 4, 4, 24), dtype=mx.bfloat16) for _ in range(3)]
    packed = pack_single_stream_conditioning(txt, ref_latents=refs, patch_size=2, max_ref_images=16)
    assert packed.text_coords.shape == (8, 3)
    assert packed.ref_patches is not None
    assert packed.ref_patches.shape == (1, 3 * 4, 24 * 4)
    assert packed.ref_coords is not None
    assert packed.ref_coords.shape == (12, 3)

    too_many = [mx.zeros((1, 2, 2, 24), dtype=mx.bfloat16) for _ in range(17)]
    with pytest.raises(ValueError, match="16 reference images"):
        pack_single_stream_conditioning(txt, ref_latents=too_many, max_ref_images=16)


def test_convert_h3_checkpoint_splits_layers(tmp_path: Path) -> None:
    src = tmp_path / "raw_h3"
    dst = tmp_path / "ssd_h3"
    src.mkdir()
    save_file(
        {
            "dit.transformer_blocks.0.attn.to_q.weight": np.zeros((32, 32), dtype=np.float32),
            "dit.transformer_blocks.1.attn.to_q.weight": np.zeros((32, 32), dtype=np.float32),
            "dit.proj_in.weight": np.zeros((32, 16), dtype=np.float32),
            "text_encoder.norm.weight": np.ones((32,), dtype=np.float32),
            "vae.decoder.norm_out.weight": np.ones((32,), dtype=np.float32),
        },
        str(src / "model-00001.safetensors"),
    )
    (src / "config.json").write_text(json.dumps({"num_layers": 2}), encoding="utf-8")

    summary = convert_h3_checkpoint(src, dst, num_layers=2)
    assert summary.dit_layers_written == 2
    assert (dst / "layer_00.safetensors").exists()
    assert (dst / "layer_01.safetensors").exists()
    assert (dst / "resident_head.safetensors").exists()
    assert (dst / "text_encoder.safetensors").exists()
    assert (dst / "vae_decoder.safetensors").exists()
    assert (dst / "h3_manifest.json").exists()


def _write_synthetic_mlx_bf16_dir(root: Path, dit_cfg: H3DiTConfig, vae_cfg: H3VAEConfig) -> None:
    (root / "dit" / "blocks").mkdir(parents=True)
    (root / "dit" / "modulation").mkdir(parents=True)
    (root / "te" / "layers").mkdir(parents=True)
    (root / "vae").mkdir(parents=True)

    h = dit_cfg.hidden_size
    inner = dit_cfg.attn_inner_dim
    ffn = dit_cfg.ffn_hidden_size
    pdim = dit_cfg.patch_dim

    core = {
        "context_embedder.weight": np.zeros((h, dit_cfg.text_hidden_size), dtype=np.float32),
        "context_embedder.bias": np.zeros((h,), dtype=np.float32),
        "proj_in.weight": np.zeros((h, pdim), dtype=np.float32),
        "proj_in.bias": np.zeros((h,), dtype=np.float32),
        "norm_out.norm.weight": np.ones((h,), dtype=np.float32),
    }
    for s in range(6):
        core[f"pdd_proj_out.{s}.weight"] = np.zeros((pdim, h), dtype=np.float32)
        core[f"pdd_proj_out.{s}.bias"] = np.zeros((pdim,), dtype=np.float32)
    save_file(core, str(root / "dit" / "core.safetensors"))
    save_file({"table": np.zeros((7, 2, h), dtype=np.float32)}, str(root / "dit" / "modulation" / "norm_out.safetensors"))

    for i in range(dit_cfg.num_layers):
        save_file(
            {
                f"transformer_blocks.{i}.norm1.weight": np.ones((h,), dtype=np.float32),
                f"transformer_blocks.{i}.attn.to_q.weight": np.zeros((inner, h), dtype=np.float32),
                f"transformer_blocks.{i}.attn.to_k.weight": np.zeros((inner, h), dtype=np.float32),
                f"transformer_blocks.{i}.attn.to_v.weight": np.zeros((inner, h), dtype=np.float32),
                f"transformer_blocks.{i}.attn.norm_q.weight": np.ones((dit_cfg.head_dim,), dtype=np.float32),
                f"transformer_blocks.{i}.attn.norm_k.weight": np.ones((dit_cfg.head_dim,), dtype=np.float32),
                f"transformer_blocks.{i}.attn.to_out.0.weight": np.zeros((h, inner), dtype=np.float32),
                f"transformer_blocks.{i}.norm2.weight": np.ones((h,), dtype=np.float32),
                f"transformer_blocks.{i}.ff.net.0.proj.weight": np.zeros((ffn * 2, h), dtype=np.float32),
                f"transformer_blocks.{i}.ff.net.2.weight": np.zeros((h, ffn), dtype=np.float32),
            },
            str(root / "dit" / "blocks" / f"{i:02d}.safetensors"),
        )
        save_file({"table": np.zeros((7, 2, 6, h), dtype=np.float32)}, str(root / "dit" / "modulation" / f"{i:02d}.safetensors"))

    save_file(
        {"decoder.proj_in.weight": np.zeros((vae_cfg.width, vae_cfg.latent_channels), dtype=np.float32)},
        str(root / "vae" / "diffusion_pytorch_model.safetensors"),
    )


@pytest.mark.parametrize("prefetch", [True, False])
def test_h3_runner_end_to_end_synthetic(tmp_path: Path, prefetch: bool) -> None:
    dit_cfg = H3DiTConfig(
        num_layers=2,
        hidden_size=96,
        num_attention_heads=4,
        head_dim=24,
        ffn_hidden_size=192,
        latent_channels=8,
        patch_size=2,
        vae_spatial_downsample=16,
        text_hidden_size=64,
        text_layer_idx=1,
        num_inference_steps=6,
    )
    vae_cfg = H3VAEConfig(
        latent_channels=8,
        spatial_downsample=16,
        width=64,
        decoder_num_layers=2,
        decoder_num_attention_heads=4,
        decoder_attention_head_dim=16,
        decoder_ffn_mult=2,
        latents_mean=[0.0] * 8,
        latents_std=[1.0] * 8,
    )
    _write_synthetic_mlx_bf16_dir(tmp_path, dit_cfg, vae_cfg)

    phases: list[str] = []
    runner = MiniMaxH3Runner(
        model_dir=tmp_path,
        prefetch=prefetch,
        dit_config=dit_cfg,
        vae_config=vae_cfg,
    )
    ref_img = Image.new("RGB", (64, 64), color=(100, 150, 200))
    png_bytes = runner.generate_image(
        prompt="a sunlit alpine valley",
        width=64,
        height=64,
        seed=7,
        reference_images=[ref_img],
        on_progress=lambda p: phases.append(p.phase) and False,
    )
    img = Image.open(io.BytesIO(png_bytes))
    assert img.size == (64, 64)
    assert img.mode == "RGB"
    assert any("Stage 1/3: Encoding Prompt" in ph for ph in phases)
    assert any("Stage 2/3: Denoising [Step 6/6 · Layer 2/2]" in ph for ph in phases)
    assert phases[-1] == "Stage 3/3: Decoding VAE"


def test_h3_runner_mid_layer_cancel(tmp_path: Path) -> None:
    dit_cfg = H3DiTConfig(
        num_layers=4,
        hidden_size=96,
        num_attention_heads=4,
        head_dim=24,
        ffn_hidden_size=192,
        latent_channels=8,
        text_hidden_size=64,
        text_layer_idx=1,
    )
    vae_cfg = H3VAEConfig(
        latent_channels=8,
        width=64,
        decoder_num_layers=1,
        decoder_num_attention_heads=4,
        decoder_attention_head_dim=16,
        decoder_ffn_mult=2,
        latents_mean=[0.0] * 8,
        latents_std=[1.0] * 8,
    )
    runner = MiniMaxH3Runner(tmp_path, prefetch=False, dit_config=dit_cfg, vae_config=vae_cfg)

    calls = 0

    def _cancel_on_layer2(prog):
        nonlocal calls
        calls += 1
        return "Stage 2/3" in prog.phase and prog.rows_done >= 2

    with pytest.raises(RuntimeError, match="cancelled"):
        runner.generate_image("cancel test", width=64, height=64, on_progress=_cancel_on_layer2)
    assert calls >= 2


def test_h3_web_studio_status_and_sse(tmp_path: Path) -> None:
    class _FakeH3:
        def generate_image(self, prompt, width=1024, height=1024, seed=42, on_progress=None, reference_images=None):
            assert len(reference_images or []) == 1
            if on_progress:
                on_progress(
                    type(
                        "P",
                        (),
                        {
                            "phase": "Stage 2/3: Denoising [Step 1/6 · Layer 1/50]",
                            "rows_done": 1,
                            "rows_total": 50,
                            "tokens_per_sec": 0.0,
                            "pool_resident_mb": 128.0,
                            "preview_png": None,
                        },
                    )()
                )
            buf = io.BytesIO()
            Image.new("RGB", (32, 32), color=(10, 20, 30)).save(buf, format="PNG")
            return buf.getvalue()

    server = create_studio_server(
        port=0,
        model_dir=tmp_path / "nemo",
        h3_model_dir=tmp_path / "h3",
        output_dir=tmp_path / "out",
        h3_backend_factory=lambda _d: _FakeH3(),
    )
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status") as resp:
            st = json.loads(resp.read().decode("utf-8"))
            assert "h3-image" in st["models"]
            assert "Community License" in st["models"]["h3-image"]["license_badge"]

        ref_buf = io.BytesIO()
        Image.new("RGB", (32, 32), color=(255, 0, 0)).save(ref_buf, format="PNG")
        ref_b64 = "data:image/png;base64," + base64.b64encode(ref_buf.getvalue()).decode("ascii")

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/generate",
            data=json.dumps(
                {
                    "model": "h3-image",
                    "prompt": "editorial portrait of <Picture 1>",
                    "size": "auto",
                    "reference_images": [ref_b64],
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 202
            job_id = json.loads(resp.read().decode("utf-8"))["job_id"]

        for _ in range(40):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/jobs/{job_id}") as resp:
                j = json.loads(resp.read().decode("utf-8"))
                if j["status"] == "done":
                    break
            time.sleep(0.02)
        assert j["status"] == "done"
        assert j["model"] == "h3-image"
    finally:
        server.shutdown()
        server.server_close()


def test_h3_cli_and_resolution_validation() -> None:
    validate_h3_resolution(1024, 1024)
    validate_h3_resolution(4096, 4096)
    with pytest.raises(ValueError):
        validate_h3_resolution(1000, 1000)
    with pytest.raises(ValueError):
        validate_h3_resolution(4128, 4128)

    parser = build_parser()
    args = parser.parse_args(
        ["generate", "cyberpunk alley", "--size", "1024x1024", "--ref", "a.png", "--no-prefetch"]
    )
    assert args.model == "h3-image"
    assert args.ref == ["a.png"]
    assert args.no_prefetch is True
