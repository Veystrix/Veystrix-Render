"""Loopback HTTP + SSE Web Studio server with FIFO job queue and persistent gallery."""

from __future__ import annotations

import base64
import io
import json
import platform
import queue
import shutil
import socket
import subprocess
import threading
import time
import urllib.parse
import uuid
import webbrowser
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from veystrix_render import __version__
from veystrix_render.backends.base import GenerationProgress
from veystrix_render.backends.dit_h3.config import (
    H3_COMMUNITY_LICENSE_NOTICE,
    resolve_h3_auto_size,
    validate_h3_resolution,
)
from veystrix_render.backends.dit_h3.runner import (
    MiniMaxH3Runner,
    inspect_h3_status,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

_MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".json": "application/json; charset=utf-8",
}


def _collect_system_info() -> dict[str, Any]:
    chip = platform.processor() or platform.machine()
    try:
        out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if out:
            chip = out
    except Exception:
        pass
    ram_gb = 0.0
    try:
        ram_gb = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) / (1024.0**3)
    except Exception:
        pass
    free_gb = 0.0
    try:
        free_gb = shutil.disk_usage(Path.home()).free / (1024.0**3)
    except Exception:
        pass
    return {
        "chip": chip,
        "ram_gb": round(ram_gb, 1),
        "free_ssd_gb": round(free_gb, 1),
        "version": __version__,
    }


@dataclass
class RenderJob:
    """Tracks a single image generation job, telemetry, and SSE subscribers."""

    job_id: str
    model: str
    prompt: str
    width: int
    height: int
    seed: int
    temperature: float
    live_preview: bool
    quality_mode: str = "fast"
    speed_preset: str = "balanced"
    resident_blocks: int = 0
    cache_limit_gb: float = 0.5
    batch_tiles: int = 16
    prompt_cached: bool = False
    favorite: bool = False
    reference_images: list[Image.Image] = field(default_factory=list)
    ref_count: int = 0
    status: str = "queued"  # queued | running | done | cancelled | error
    phase: str = "queued"
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    elapsed_sec: float = 0.0
    stage: int = 0
    step: int = 0
    total_steps: int = 6
    rows_done: int = 0
    rows_total: int = 50
    tokens_per_sec: float = 0.0
    eta_sec: float | None = None
    pool_resident_mb: float = 0.0
    peak_ram_mb: float = 0.0
    canvas_width: int = 0
    canvas_height: int = 0
    timings: dict[str, float] = field(default_factory=dict)
    image_path: Path | None = None
    preview_png: bytes | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    subscribers: list[queue.Queue[dict[str, Any] | None]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "model": self.model,
            "prompt": self.prompt,
            "width": self.width,
            "height": self.height,
            "seed": self.seed,
            "temperature": self.temperature,
            "live_preview": self.live_preview,
            "quality_mode": self.quality_mode,
            "speed_preset": self.speed_preset,
            "resident_blocks": self.resident_blocks,
            "cache_limit_gb": self.cache_limit_gb,
            "batch_tiles": self.batch_tiles,
            "prompt_cached": self.prompt_cached,
            "favorite": self.favorite,
            "ref_count": self.ref_count or len(self.reference_images),
            "status": self.status,
            "phase": self.phase,
            "error": self.error,
            "created_at": self.created_at,
            "elapsed_sec": round(self.elapsed_sec, 2),
            "stage": self.stage,
            "step": self.step,
            "total_steps": self.total_steps,
            "rows_done": self.rows_done,
            "rows_total": self.rows_total,
            "tokens_per_sec": round(self.tokens_per_sec, 2),
            "eta_sec": round(self.eta_sec, 1) if self.eta_sec is not None else None,
            "pool_resident_mb": round(self.pool_resident_mb, 1),
            "peak_ram_mb": round(self.peak_ram_mb, 1),
            "canvas_width": self.canvas_width or self.width,
            "canvas_height": self.canvas_height or self.height,
            "timings": dict(self.timings),
            "permalink": f"/r/{self.job_id}",
            "image_url": f"/api/jobs/{self.job_id}/image.png" if self.image_path else None,
            "meta_url": f"/api/jobs/{self.job_id}/meta.json" if self.image_path else None,
        }

    def publish(self, event: dict[str, Any] | None) -> None:
        with self.lock:
            for q in self.subscribers:
                q.put(event)


def _decode_data_url_images(raw_refs: list[str]) -> list[Image.Image]:
    if len(raw_refs) > 16:
        raise ValueError("At most 16 reference images are supported")
    images: list[Image.Image] = []
    for item in raw_refs:
        b64 = item.split(",", 1)[1] if "," in item else item
        raw = base64.b64decode(b64)
        images.append(Image.open(io.BytesIO(raw)).convert("RGB"))
    return images


class StudioState:
    """Thread-safe FIFO-queued + disk-backed state for the Web Studio."""

    def __init__(
        self,
        output_dir: Path,
        h3_model_dir: Path | None = None,
        h3_backend_factory: Callable[[Path], Any] | None = None,
        model_dir: Path | None = None,
        backend_factory: Callable[[Path], Any] | None = None,
    ) -> None:
        del model_dir, backend_factory
        local_w8 = Path.home() / "models" / "MiniMax-H3-Image-MLX-w8a8"
        local_bf16 = Path.home() / "models" / "MiniMax-H3-Image-MLX-bf16"
        default_h3 = (
            local_w8 if local_w8.exists()
            else local_bf16 if local_bf16.exists()
            else (Path.home() / ".veystrix-render" / "models" / "minimax-h3-image")
        )
        self.h3_model_dir = Path(h3_model_dir or default_h3)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.h3_backend_factory = h3_backend_factory or (lambda mdir: MiniMaxH3Runner(mdir))
        self.jobs: dict[str, RenderJob] = {}
        self.lock = threading.Lock()
        self._queue: queue.Queue[RenderJob] = queue.Queue()
        self._system_info = _collect_system_info()
        self._load_existing_gallery()

        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def _load_existing_gallery(self) -> None:
        """Restore completed renders from output_dir/*.json on startup."""
        for meta_path in sorted(self.output_dir.glob("*.json")):
            job_id = meta_path.stem
            img_path = self.output_dir / f"{job_id}.png"
            if not img_path.exists():
                continue
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                job = RenderJob(
                    job_id=str(data.get("job_id", job_id)),
                    model=str(data.get("model", "h3-image")),
                    prompt=str(data.get("prompt", "")),
                    width=int(data.get("width", 1024)),
                    height=int(data.get("height", 1024)),
                    seed=int(data.get("seed", 42)),
                    temperature=float(data.get("temperature", 0.9)),
                    live_preview=bool(data.get("live_preview", False)),
                    quality_mode=str(data.get("quality_mode", "fast")),
                    cache_limit_gb=float(data.get("cache_limit_gb", 1.0)),
                    batch_tiles=int(data.get("batch_tiles", 16)),
                    favorite=bool(data.get("favorite", False)),
                    ref_count=int(data.get("ref_count", 0)),
                    status="done",
                    phase="done",
                    created_at=float(data.get("created_at", img_path.stat().st_mtime)),
                    elapsed_sec=float(data.get("elapsed_sec", 0.0)),
                    rows_done=int(data.get("rows_done", 50)),
                    rows_total=int(data.get("rows_total", 50)),
                    pool_resident_mb=float(data.get("pool_resident_mb", 0.0)),
                    peak_ram_mb=float(data.get("peak_ram_mb", 0.0)),
                    canvas_width=int(data.get("canvas_width", data.get("width", 1024))),
                    canvas_height=int(data.get("canvas_height", data.get("height", 1024))),
                    timings=dict(data.get("timings") or {}),
                    image_path=img_path,
                )
                self.jobs[job.job_id] = job
            except Exception:
                continue

    def _worker_loop(self) -> None:
        """Process jobs strictly sequentially so 16 GB Apple Silicon never OOMs."""
        while True:
            job = self._queue.get()
            try:
                if job.cancel_event.is_set():
                    job.status = "cancelled"
                    job.phase = "cancelled"
                    job.publish({"type": "done", **job.to_dict()})
                    job.publish(None)
                    continue
                self._run_job(job)
            finally:
                self._queue.task_done()

    def create_job(self, payload: dict[str, Any]) -> RenderJob:
        model = str(payload.get("model", "h3-image"))
        if model != "h3-image":
            raise ValueError("Veystrix-Render v0.1.0 supports 'h3-image' (MiniMax-H3-Image) only.")

        prompt = str(payload.get("prompt", "")).strip()
        if not prompt:
            raise ValueError("Prompt must not be empty")

        raw_refs = payload.get("reference_images") or []
        ref_images = _decode_data_url_images(list(raw_refs)) if raw_refs else []

        size_str = str(payload.get("size", "1024x1024"))
        if size_str.lower().strip() == "auto":
            if not ref_images:
                raise ValueError("'auto' resolution requires at least one reference image")
            width, height = resolve_h3_auto_size(ref_images[0])
        else:
            parts = size_str.lower().strip().split("x")
            if len(parts) != 2:
                raise ValueError(f"Invalid resolution '{size_str}'")
            width, height = int(parts[0]), int(parts[1])
        validate_h3_resolution(width, height)
        rows_total = 50

        seed = int(payload.get("seed", 42))
        temperature = float(payload.get("temperature", 0.9))
        live_preview = bool(payload.get("live_preview", True if model == "h3-image" else False))
        quality_mode = str(payload.get("quality_mode", "fast"))
        if quality_mode not in ("fast", "4mp"):
            quality_mode = "fast"
        speed_preset = str(payload.get("speed_preset", "ultra" if quality_mode == "4mp" else "balanced"))
        if speed_preset not in ("turbo", "balanced", "ultra"):
            speed_preset = "balanced"
        resident_blocks = max(0, min(50, int(payload.get("resident_blocks", 0))))
        cache_limit_gb = max(0.25, min(8.0, float(payload.get("cache_limit_gb", 0.5))))
        batch_tiles = max(1, min(32, int(payload.get("batch_tiles", 16))))

        job_id = uuid.uuid4().hex[:12]
        job = RenderJob(
            job_id=job_id,
            model=model,
            prompt=prompt,
            width=width,
            height=height,
            seed=seed,
            temperature=temperature,
            live_preview=live_preview,
            quality_mode=quality_mode,
            speed_preset=speed_preset,
            resident_blocks=resident_blocks,
            cache_limit_gb=cache_limit_gb,
            batch_tiles=batch_tiles,
            reference_images=ref_images,
            ref_count=len(ref_images),
            rows_total=rows_total,
            total_steps=4 if speed_preset == "turbo" else 6,
        )
        with self.lock:
            self.jobs[job_id] = job

        self._queue.put(job)
        return job

    def _run_job(self, job: RenderJob) -> None:
        t0 = time.monotonic()
        job.status = "running"
        job.phase = "starting"
        job.publish({"type": "status", **job.to_dict()})

        def _on_progress(prog: GenerationProgress) -> bool:
            if job.cancel_event.is_set():
                return True
            job.phase = prog.phase
            job.rows_done = prog.rows_done
            job.rows_total = prog.rows_total
            job.tokens_per_sec = prog.tokens_per_sec
            job.pool_resident_mb = prog.pool_resident_mb
            job.elapsed_sec = time.monotonic() - t0
            extra = getattr(prog, "extra", None) or {}
            if "stage" in extra:
                job.stage = int(extra["stage"])
            if "step" in extra:
                job.step = int(extra["step"])
            if "total_steps" in extra:
                job.total_steps = int(extra["total_steps"])
            if "eta_sec" in extra:
                job.eta_sec = extra["eta_sec"]
            if "peak_ram_mb" in extra:
                job.peak_ram_mb = float(extra["peak_ram_mb"])
            if "canvas_width" in extra:
                job.canvas_width = int(extra["canvas_width"])
            if "canvas_height" in extra:
                job.canvas_height = int(extra["canvas_height"])
            if "prompt_cached" in extra:
                job.prompt_cached = bool(extra["prompt_cached"])
            if "timings" in extra and isinstance(extra["timings"], dict):
                job.timings.update(extra["timings"])

            event: dict[str, Any] = {"type": "progress", **job.to_dict()}
            if prog.preview_png is not None:
                job.preview_png = prog.preview_png
                event["preview_b64"] = base64.b64encode(prog.preview_png).decode("ascii")
            job.publish(event)
            return False

        try:
            if job.model == "h3-image":
                runner = self.h3_backend_factory(self.h3_model_dir)
                if hasattr(runner, "cache_limit_gb"):
                    runner.cache_limit_gb = job.cache_limit_gb
                if hasattr(runner, "batch_tiles"):
                    runner.batch_tiles = job.batch_tiles
                if hasattr(runner, "resident_blocks"):
                    runner.resident_blocks = job.resident_blocks
                kwargs: dict[str, Any] = {
                    "prompt": job.prompt,
                    "width": job.width,
                    "height": job.height,
                    "seed": job.seed,
                    "on_progress": _on_progress,
                    "reference_images": job.reference_images or None,
                }
                import inspect as _inspect

                sig = _inspect.signature(runner.generate_image)
                if "live_preview" in sig.parameters:
                    kwargs["live_preview"] = job.live_preview
                if "quality_mode" in sig.parameters:
                    kwargs["quality_mode"] = job.quality_mode
                if "speed_preset" in sig.parameters:
                    kwargs["speed_preset"] = job.speed_preset
                if "resident_blocks" in sig.parameters:
                    kwargs["resident_blocks"] = job.resident_blocks
                png_bytes = runner.generate_image(**kwargs)

            if job.cancel_event.is_set():
                job.status = "cancelled"
                job.phase = "cancelled"
            else:
                out_path = self.output_dir / f"{job.job_id}.png"
                out_path.write_bytes(png_bytes)
                meta_path = self.output_dir / f"{job.job_id}.json"
                job.image_path = out_path
                job.elapsed_sec = time.monotonic() - t0
                job.timings.setdefault("total_s", round(job.elapsed_sec, 2))
                job.rows_done = job.rows_total
                job.eta_sec = 0.0
                job.status = "done"
                job.phase = "done"
                job.reference_images = []  # free ref PIL memory once done
                meta_path.write_text(json.dumps(job.to_dict(), indent=2), encoding="utf-8")
        except Exception as exc:
            job.elapsed_sec = time.monotonic() - t0
            job.reference_images = []
            if job.cancel_event.is_set():
                job.status = "cancelled"
                job.phase = "cancelled"
            else:
                job.status = "error"
                job.phase = "error"
                job.error = str(exc)

        job.publish({"type": "done", **job.to_dict()})
        job.publish(None)

    def toggle_favorite(self, job_id: str) -> dict[str, Any] | None:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return None
            job.favorite = not job.favorite
            data = job.to_dict()
        meta_path = self.output_dir / f"{job_id}.json"
        if meta_path.exists():
            meta_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return data

    def delete_job(self, job_id: str) -> bool:
        with self.lock:
            job = self.jobs.pop(job_id, None)
        if job is None:
            return False
        job.cancel_event.set()
        for suffix in (".png", ".json"):
            p = self.output_dir / f"{job_id}{suffix}"
            if p.exists():
                p.unlink()
        return True

    def list_gallery(self) -> list[dict[str, Any]]:
        with self.lock:
            done_jobs = [j.to_dict() for j in self.jobs.values() if j.status == "done"]
        done_jobs.sort(key=lambda d: d["created_at"], reverse=True)
        return done_jobs

    def list_queue(self) -> list[dict[str, Any]]:
        with self.lock:
            active = [
                j.to_dict()
                for j in self.jobs.values()
                if j.status in ("running", "queued")
            ]
        active.sort(key=lambda d: (0 if d["status"] == "running" else 1, d["created_at"]))
        return active


class StudioServer(ThreadingHTTPServer):
    """Loopback ThreadingHTTPServer carrying StudioState."""

    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], state: StudioState) -> None:
        self.state = state
        super().__init__(server_address, _StudioHandler)


class _StudioHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, code: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_redirect(self, location: str) -> None:
        self.send_response(HTTPStatus.FOUND)
        self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _send_bytes(self, code: int, content_type: str, data: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        state: StudioState = self.server.state  # type: ignore[attr-defined]

        if path == "/":
            self._send_redirect("/studio")
            return

        if path.startswith("/r/"):
            job_id = path[len("/r/") :].strip("/")
            if not job_id:
                self._send_redirect("/studio")
            else:
                self._send_redirect(f"/studio?job={urllib.parse.quote(job_id)}")
            return

        if path == "/studio":
            index_file = STATIC_DIR / "index.html"
            self._send_bytes(200, "text/html; charset=utf-8", index_file.read_bytes())
            return

        if path.startswith("/static/"):
            rel = path[len("/static/") :].strip("/")
            if "/" in rel or ".." in rel:
                self._send_json(400, {"error": "Invalid static path"})
                return
            asset = STATIC_DIR / rel
            if asset.exists() and asset.is_file():
                ctype = _MIME_TYPES.get(asset.suffix.lower(), "application/octet-stream")
                self._send_bytes(200, ctype, asset.read_bytes())
                return
            self._send_json(404, {"error": "Static asset not found"})
            return

        if path == "/api/status":
            h3_st = inspect_h3_status(state.h3_model_dir)
            self._send_json(
                200,
                {
                    "version": __version__,
                    "system": state._system_info,
                    "h3_model_dir": str(h3_st.model_dir),
                    "ready": h3_st.ready,
                    "message": h3_st.message,
                    "models": {
                        "h3-image": {
                            "label": "MiniMax-H3-Image (6-Step DiT)",
                            "ready": h3_st.ready,
                            "message": h3_st.message,
                            "license_badge": H3_COMMUNITY_LICENSE_NOTICE,
                        }
                    },
                },
            )
            return

        if path == "/api/gallery":
            self._send_json(200, {"items": state.list_gallery()})
            return

        if path == "/api/queue":
            self._send_json(200, {"items": state.list_queue()})
            return

        if path.startswith("/api/jobs/"):
            rest = path[len("/api/jobs/") :]
            parts = rest.split("/")
            job_id = parts[0]
            with state.lock:
                job = state.jobs.get(job_id)
            if job is None:
                self._send_json(404, {"error": f"Unknown job '{job_id}'"})
                return

            if len(parts) == 1:
                self._send_json(200, job.to_dict())
                return

            if parts[1] == "image.png":
                if job.image_path and job.image_path.exists():
                    self._send_bytes(200, "image/png", job.image_path.read_bytes())
                else:
                    self._send_json(404, {"error": "Image not ready"})
                return

            if parts[1] == "meta.json":
                self._send_json(200, job.to_dict())
                return

            if parts[1] == "events":
                self._stream_sse(job)
                return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        state: StudioState = self.server.state  # type: ignore[attr-defined]

        if path == "/api/generate":
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
                batch_count = max(1, min(4, int(payload.get("batch_size", 1))))
                base_seed = int(payload.get("seed", 42))
                jobs: list[RenderJob] = []
                for idx in range(batch_count):
                    item_payload = dict(payload)
                    item_payload["seed"] = base_seed + idx
                    jobs.append(state.create_job(item_payload))
                first = jobs[0]
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(
                202,
                {
                    "job_id": first.job_id,
                    "redirect_url": f"/r/{first.job_id}",
                    "batch_job_ids": [j.job_id for j in jobs],
                    **first.to_dict(),
                },
            )
            return

        if path.startswith("/api/jobs/") and path.endswith("/cancel"):
            job_id = path[len("/api/jobs/") : -len("/cancel")].strip("/")
            with state.lock:
                job = state.jobs.get(job_id)
            if job is None:
                self._send_json(404, {"error": f"Unknown job '{job_id}'"})
                return
            job.cancel_event.set()
            job.status = "cancelled"
            job.phase = "cancelled"
            self._send_json(200, job.to_dict())
            return

        if path.startswith("/api/jobs/") and path.endswith("/favorite"):
            job_id = path[len("/api/jobs/") : -len("/favorite")].strip("/")
            updated = state.toggle_favorite(job_id)
            if updated is None:
                self._send_json(404, {"error": f"Unknown job '{job_id}'"})
                return
            self._send_json(200, updated)
            return

        self._send_json(404, {"error": "Not found"})

    def do_DELETE(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        state: StudioState = self.server.state  # type: ignore[attr-defined]
        if path.startswith("/api/jobs/"):
            job_id = path[len("/api/jobs/") :].strip("/")
            if state.delete_job(job_id):
                self._send_json(200, {"deleted": job_id})
            else:
                self._send_json(404, {"error": f"Unknown job '{job_id}'"})
            return
        self._send_json(404, {"error": "Not found"})

    def _stream_sse(self, job: RenderJob) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        q: queue.Queue[dict[str, Any] | None] = queue.Queue()
        with job.lock:
            job.subscribers.append(q)
        try:
            initial = json.dumps({"type": "status", **job.to_dict()})
            self.wfile.write(f"data: {initial}\n\n".encode("utf-8"))
            self.wfile.flush()
            if job.status in ("done", "error", "cancelled"):
                return
            while True:
                item = q.get(timeout=30.0)
                if item is None:
                    break
                self.wfile.write(f"data: {json.dumps(item)}\n\n".encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, queue.Empty):
            pass
        finally:
            with job.lock:
                if q in job.subscribers:
                    job.subscribers.remove(q)


def _bind_loopback_port(preferred_port: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred_port))
            return preferred_port
        except OSError:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])


def create_studio_server(
    port: int = 8090,
    model_dir: Path | None = None,
    output_dir: Path | None = None,
    backend_factory: Callable[[Path], Any] | None = None,
    h3_model_dir: Path | None = None,
    h3_backend_factory: Callable[[Path], Any] | None = None,
) -> StudioServer:
    """Create a loopback StudioServer with automatic open-port fallback."""
    chosen_port = _bind_loopback_port(port)
    mdir = model_dir or Path.home() / ".veystrix-render" / "models" / "nemotron-image-30b-g64"
    odir = output_dir or Path.cwd() / "outputs"
    state = StudioState(
        model_dir=mdir,
        output_dir=odir,
        backend_factory=backend_factory,
        h3_model_dir=h3_model_dir,
        h3_backend_factory=h3_backend_factory,
    )
    return StudioServer(("127.0.0.1", chosen_port), state)


def start_web_studio(
    port: int = 8090,
    open_browser: bool = True,
    model_dir: Path | None = None,
    output_dir: Path | None = None,
    h3_model_dir: Path | None = None,
) -> None:
    """Start the local Web Studio, print its URL, and open/redirect in the default browser."""
    server = create_studio_server(
        port=port,
        model_dir=model_dir,
        output_dir=output_dir,
        h3_model_dir=h3_model_dir,
    )
    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}/"
    print(f"Veystrix-Render Studio v{__version__} listening on {url}")
    if open_browser:
        threading.Timer(0.25, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
