"""Runner for Nemotron-Labs-Image-30B-A3B SSD-streamed generation + l24sq_vit decode."""

from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass
from pathlib import Path

from veystrix_render.backends.ar_image.prompt_grid import (
    DEFAULT_MAX_TOKENS,
    IMG_END_TOKEN,
    IMG_START_TOKEN,
    VIS_ROW_TOKEN,
    VISUAL_VOCAB_SIZE,
    VISUAL_VOCAB_START,
    build_generation_prompt,
    parse_visual_grid,
)
from veystrix_render.backends.base import GenerationProgress, ProgressCallback
from veystrix_render.decoders.l24sq_vit import L24SqViTDecoder

_TOKEN_CB_TYPE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int32, ctypes.c_void_p)


class _EngineConfig(ctypes.Structure):
    _fields_ = [
        ("model_dir", ctypes.c_char_p),
        ("pool_bytes", ctypes.c_uint64),
        ("io_threads", ctypes.c_int32),
        ("nocache", ctypes.c_int32),
        ("live_preview", ctypes.c_int32),
        ("visual_start_id", ctypes.c_int32),
        ("visual_row_id", ctypes.c_int32),
        ("visual_end_id", ctypes.c_int32),
        ("visual_vocab_start", ctypes.c_int32),
        ("visual_vocab_count", ctypes.c_int32),
    ]


class _GenParams(ctypes.Structure):
    _fields_ = [
        ("max_tokens", ctypes.c_int32),
        ("temperature", ctypes.c_float),
        ("top_p", ctypes.c_float),
        ("seed", ctypes.c_uint64),
        ("slice_lm_head_on_visual", ctypes.c_int32),
    ]


class _PoolStats(ctypes.Structure):
    _fields_ = [
        ("hits", ctypes.c_uint64),
        ("misses", ctypes.c_uint64),
        ("coalesced_reads", ctypes.c_uint64),
        ("physical_reads", ctypes.c_uint64),
        ("physical_bytes_read", ctypes.c_uint64),
        ("evictions", ctypes.c_uint64),
        ("resident_bytes", ctypes.c_uint64),
        ("resident_slots", ctypes.c_int32),
        ("total_slots", ctypes.c_int32),
    ]


@dataclass
class ModelStatus:
    """Readiness status for downloaded and converted model artifacts."""

    model_dir: Path
    weights_ready: bool
    decoder_ready: bool
    tokenizer_ready: bool
    message: str


def find_dylib() -> Path | None:
    """Locate compiled libveystrix_render_c.dylib if built."""
    repo_root = Path(__file__).resolve().parents[3]
    candidate = repo_root / "cpp" / "build" / "libveystrix_render_c.dylib"
    return candidate if candidate.exists() else None


def inspect_model_status(model_dir: Path) -> ModelStatus:
    """Check whether converted shards, decoder weights, and tokenizer exist."""
    if not model_dir.exists():
        return ModelStatus(
            model_dir=model_dir,
            weights_ready=False,
            decoder_ready=False,
            tokenizer_ready=False,
            message=f"Model directory not found: {model_dir}",
        )
    weights_ready = (model_dir / "manifest.json").exists() and any(model_dir.glob("*.safetensors"))
    decoder_ready = any(model_dir.glob("*.safetensors"))
    tokenizer_ready = (model_dir / "tokenizer.json").exists()
    if weights_ready and tokenizer_ready:
        msg = "Ready for local generation"
    else:
        msg = "Run `veystrix-render download` and `veystrix-render convert` to prepare weights."
    return ModelStatus(
        model_dir=model_dir,
        weights_ready=weights_ready,
        decoder_ready=decoder_ready,
        tokenizer_ready=tokenizer_ready,
        message=msg,
    )


class NemotronImageRunner:
    """Coordinates C++ SSD-streamed token generation and MLX l24sq_vit pixel decoding."""

    def __init__(self, model_dir: Path, pool_bytes: int = 4 * 1024**3, io_threads: int = 4) -> None:
        self.model_dir = Path(model_dir)
        self.pool_bytes = int(pool_bytes)
        self.io_threads = max(1, min(4, int(io_threads)))  # Hard cap: <= 4 I/O threads.

    def generate_image(
        self,
        prompt: str,
        width: int = 1024,
        height: int = 1024,
        seed: int = 42,
        temperature: float = 0.9,
        top_p: float = 1.0,
        live_preview: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> bytes:
        """Generate an RGB PNG from prompt via SSD-streamed Nemotron-H + l24sq_vit."""
        status = inspect_model_status(self.model_dir)
        if not status.weights_ready or not status.tokenizer_ready:
            raise RuntimeError(status.message)

        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        formatted = build_generation_prompt(prompt, width=width, height=height, enable_thinking=False)
        enc = tokenizer.encode(formatted)
        prompt_ids = list(enc.ids)

        img_start_id = tokenizer.token_to_id(IMG_START_TOKEN) or VISUAL_VOCAB_START - 3
        vis_row_id = tokenizer.token_to_id(VIS_ROW_TOKEN) or VISUAL_VOCAB_START - 2
        img_end_id = tokenizer.token_to_id(IMG_END_TOKEN) or VISUAL_VOCAB_START - 1

        dylib_path = find_dylib()
        if dylib_path is None:
            raise RuntimeError("Native engine library libveystrix_render_c.dylib not built in cpp/build")

        lib = ctypes.CDLL(str(dylib_path))
        lib.vr_engine_open.restype = ctypes.c_void_p
        lib.vr_engine_generate.restype = ctypes.c_int

        err_buf = ctypes.create_string_buffer(512)
        cfg = _EngineConfig(
            model_dir=str(self.model_dir).encode("utf-8"),
            pool_bytes=self.pool_bytes,
            io_threads=self.io_threads,
            nocache=0,
            live_preview=1 if live_preview else 0,
            visual_start_id=img_start_id,
            visual_row_id=vis_row_id,
            visual_end_id=img_end_id,
            visual_vocab_start=VISUAL_VOCAB_START,
            visual_vocab_count=VISUAL_VOCAB_SIZE,
        )
        eng = lib.vr_engine_open(ctypes.byref(cfg), err_buf, len(err_buf))
        if not eng:
            raise RuntimeError(err_buf.value.decode("utf-8", errors="replace"))

        decoder: L24SqViTDecoder | None = None
        if live_preview:
            decoder = L24SqViTDecoder.from_pretrained(self.model_dir)

        generated: list[int] = []
        completed_rows: list[list[int]] = []
        current_row: list[int] = []
        rows_total = height // 16
        cols_total = width // 16
        t0 = time.monotonic()

        try:
            def _on_token(tok: int, _ud: ctypes.c_void_p) -> int:
                generated.append(int(tok))
                preview_png: bytes | None = None

                if tok == vis_row_id:
                    completed_rows.append(current_row.copy())
                    current_row.clear()
                    if live_preview and decoder is not None:
                        preview_png = decoder.decode_partial_rows_png(
                            completed_rows, rows_total, cols_total
                        )
                elif tok != img_end_id and tok >= VISUAL_VOCAB_START:
                    current_row.append(int(tok) - VISUAL_VOCAB_START)

                if on_progress is not None:
                    elapsed = max(1e-6, time.monotonic() - t0)
                    stats = _PoolStats()
                    lib.vr_engine_get_stats(eng, ctypes.byref(stats))
                    should_cancel = on_progress(
                        GenerationProgress(
                            step=len(generated),
                            max_tokens=DEFAULT_MAX_TOKENS,
                            tokens_per_sec=len(generated) / elapsed,
                            rows_done=len(completed_rows),
                            rows_total=rows_total,
                            phase="generating",
                            pool_resident_mb=stats.resident_bytes / (1024.0 * 1024.0),
                            pool_hits=stats.hits,
                            pool_misses=stats.misses,
                            preview_png=preview_png,
                        )
                    )
                    if should_cancel:
                        return 1
                return 0

            cb = _TOKEN_CB_TYPE(_on_token)
            arr_type = ctypes.c_int32 * len(prompt_ids)
            c_prompt = arr_type(*prompt_ids)
            params = _GenParams(
                max_tokens=DEFAULT_MAX_TOKENS,
                temperature=float(temperature),
                top_p=float(top_p),
                seed=int(seed),
                slice_lm_head_on_visual=1,
            )
            rc = lib.vr_engine_generate(
                eng, c_prompt, len(prompt_ids), ctypes.byref(params), cb, None, err_buf, len(err_buf)
            )
            if rc < 0:
                raise RuntimeError(err_buf.value.decode("utf-8", errors="replace"))
            if rc == 1:
                raise RuntimeError("Generation cancelled")

            # Default mode: trim S3-FIFO expert pool before loading l24sq_vit decoder.
            if not live_preview:
                lib.vr_engine_trim_pool(eng)
                decoder = L24SqViTDecoder.from_pretrained(self.model_dir)
        finally:
            lib.vr_engine_close(eng)

        assert decoder is not None
        grid = parse_visual_grid(
            generated,
            expected_height=height,
            expected_width=width,
            vis_row_id=vis_row_id,
            img_end_id=img_end_id,
            img_start_id=img_start_id,
        )
        return decoder.decode_to_png(grid.indices)
