"""Lightweight loopback HTTP + SSE Web Studio server for Veystrix-Render."""

from __future__ import annotations

import base64
import io
import json
import queue
import socket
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
from veystrix_render.backends.ar_image.prompt_grid import (
    RESOLUTION_PRESETS,
    parse_resolution,
)
from veystrix_render.backends.ar_image.runner import (
    NemotronImageRunner,
    inspect_model_status,
)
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


@dataclass
class RenderJob:
    """Tracks a single image generation job and its SSE subscribers."""

    job_id: str
    model: str
    prompt: str
    width: int
    height: int
    seed: int
    temperature: float
    live_preview: bool
    reference_images: list[Image.Image] = field(default_factory=list)
    status: str = "queued"  # queued | running | done | cancelled | error
    phase: str = "queued"
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    elapsed_sec: float = 0.0
    rows_done: int = 0
    rows_total: int = 64
    tokens_per_sec: float = 0.0
    pool_resident_mb: float = 0.0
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
            "status": self.status,
            "phase": self.phase,
            "error": self.error,
            "created_at": self.created_at,
            "elapsed_sec": round(self.elapsed_sec, 2),
            "rows_done": self.rows_done,
            "rows_total": self.rows_total,
            "tokens_per_sec": round(self.tokens_per_sec, 2),
            "pool_resident_mb": round(self.pool_resident_mb, 1),
            "permalink": f"/r/{self.job_id}",
            "image_url": f"/api/jobs/{self.job_id}/image.png" if self.image_path else None,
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
    """In-memory + disk-backed state for the Web Studio."""

    def __init__(
        self,
        model_dir: Path,
        output_dir: Path,
        backend_factory: Callable[[Path], Any] | None = None,
        h3_model_dir: Path | None = None,
        h3_backend_factory: Callable[[Path], Any] | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        local_bf16 = Path.home() / "models" / "MiniMax-H3-Image-MLX-bf16"
        default_h3 = local_bf16 if local_bf16.exists() else (
            Path.home() / ".veystrix-render" / "models" / "minimax-h3-image"
        )
        self.h3_model_dir = Path(h3_model_dir or default_h3)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.backend_factory = backend_factory or (lambda mdir: NemotronImageRunner(mdir))
        self.h3_backend_factory = h3_backend_factory or (lambda mdir: MiniMaxH3Runner(mdir))
        self.jobs: dict[str, RenderJob] = {}
        self.lock = threading.Lock()

    def create_job(self, payload: dict[str, Any]) -> RenderJob:
        model = str(payload.get("model", "h3-image"))
        if model not in ("nemotron", "h3-image"):
            raise ValueError(f"Unsupported model '{model}'")

        prompt = str(payload.get("prompt", "")).strip()
        if not prompt:
            raise ValueError("Prompt must not be empty")

        raw_refs = payload.get("reference_images") or []
        ref_images = _decode_data_url_images(list(raw_refs)) if raw_refs else []

        size_str = str(payload.get("size", "1024x1024"))
        if model == "h3-image":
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
        else:
            width, height = parse_resolution(size_str)
            rows_total = height // 16

        seed = int(payload.get("seed", 42))
        temperature = float(payload.get("temperature", 0.9))
        live_preview = bool(payload.get("live_preview", False))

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
            reference_images=ref_images,
            rows_total=rows_total,
        )
        with self.lock:
            self.jobs[job_id] = job

        worker = threading.Thread(target=self._run_job, args=(job,), daemon=True)
        worker.start()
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
            event: dict[str, Any] = {"type": "progress", **job.to_dict()}
            if prog.preview_png is not None:
                job.preview_png = prog.preview_png
                event["preview_b64"] = base64.b64encode(prog.preview_png).decode("ascii")
            job.publish(event)
            return False

        try:
            if job.model == "h3-image":
                runner = self.h3_backend_factory(self.h3_model_dir)
                png_bytes = runner.generate_image(
                    prompt=job.prompt,
                    width=job.width,
                    height=job.height,
                    seed=job.seed,
                    on_progress=_on_progress,
                    reference_images=job.reference_images or None,
                )
            else:
                runner_ar = self.backend_factory(self.model_dir)
                png_bytes = runner_ar.generate_image(
                    prompt=job.prompt,
                    width=job.width,
                    height=job.height,
                    seed=job.seed,
                    temperature=job.temperature,
                    live_preview=job.live_preview,
                    on_progress=_on_progress,
                )

            if job.cancel_event.is_set():
                job.status = "cancelled"
            else:
                out_path = self.output_dir / f"{job.job_id}.png"
                out_path.write_bytes(png_bytes)
                meta_path = self.output_dir / f"{job.job_id}.json"
                job.image_path = out_path
                job.elapsed_sec = time.monotonic() - t0
                job.rows_done = job.rows_total
                job.status = "done"
                job.phase = "done"
                meta_path.write_text(json.dumps(job.to_dict(), indent=2), encoding="utf-8")
        except Exception as exc:
            job.elapsed_sec = time.monotonic() - t0
            if job.cancel_event.is_set():
                job.status = "cancelled"
                job.phase = "cancelled"
            else:
                job.status = "error"
                job.phase = "error"
                job.error = str(exc)

        job.publish({"type": "done", **job.to_dict()})
        job.publish(None)

    def list_gallery(self) -> list[dict[str, Any]]:
        with self.lock:
            done_jobs = [j.to_dict() for j in self.jobs.values() if j.status == "done"]
        done_jobs.sort(key=lambda d: d["created_at"], reverse=True)
        return done_jobs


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

        if path == "/api/status":
            st = inspect_model_status(state.model_dir)
            h3_st = inspect_h3_status(state.h3_model_dir)
            self._send_json(
                200,
                {
                    "version": __version__,
                    "model_dir": str(st.model_dir),
                    "weights_ready": st.weights_ready,
                    "decoder_ready": st.decoder_ready,
                    "tokenizer_ready": st.tokenizer_ready,
                    "message": st.message,
                    "presets": list(RESOLUTION_PRESETS.keys()),
                    "models": {
                        "h3-image": {
                            "label": "MiniMax-H3-Image (6-step DiT)",
                            "ready": h3_st.ready,
                            "message": h3_st.message,
                            "license_badge": H3_COMMUNITY_LICENSE_NOTICE,
                        },
                        "nemotron": {
                            "label": "Nemotron-Labs-Image-30B-A3B (AR-MoE)",
                            "ready": st.weights_ready,
                            "message": st.message,
                            "license_badge": "NVIDIA Non-Commercial Research & Evaluation License",
                        },
                    },
                },
            )
            return

        if path == "/api/gallery":
            self._send_json(200, {"items": state.list_gallery()})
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
                job = state.create_job(payload)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(
                202,
                {
                    "job_id": job.job_id,
                    "redirect_url": f"/r/{job.job_id}",
                    **job.to_dict(),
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
            self._send_json(200, job.to_dict())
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
