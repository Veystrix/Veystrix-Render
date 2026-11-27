"""Unit tests for the local Web Studio HTTP/SSE/redirect server and CLI."""

import io
import json
import socket
import threading
import time
import urllib.request
from pathlib import Path

from PIL import Image

from veystrix_render import __version__
from veystrix_render.backends.base import GenerationProgress
from veystrix_render.cli import build_parser
from veystrix_render.web.server import create_studio_server


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class _FakeBackend:
    def generate_image(
        self,
        prompt: str,
        width: int = 1024,
        height: int = 1024,
        seed: int = 42,
        temperature: float = 0.9,
        top_p: float = 1.0,
        live_preview: bool = False,
        on_progress=None,
    ) -> bytes:
        if on_progress is not None:
            on_progress(
                GenerationProgress(
                    step=10,
                    max_tokens=100,
                    tokens_per_sec=12.5,
                    rows_done=1,
                    rows_total=height // 16,
                    pool_resident_mb=512.0,
                )
            )
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), color=(20, 120, 220)).save(buf, format="PNG")
        return buf.getvalue()


def test_web_redirects_sse_and_gallery(tmp_path: Path) -> None:
    server = create_studio_server(
        port=0,
        model_dir=tmp_path / "model",
        output_dir=tmp_path / "out",
        backend_factory=lambda _mdir: _FakeBackend(),
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        opener = urllib.request.build_opener(_NoRedirect)

        # 1. Root redirect: / -> /studio
        try:
            opener.open(f"http://127.0.0.1:{port}/")
            assert False, "Expected 302 redirect"
        except urllib.error.HTTPError as err:
            assert err.code == 302
            assert err.headers["Location"] == "/studio"

        # 2. Permalink redirect: /r/<job_id> -> /studio?job=<job_id>
        try:
            opener.open(f"http://127.0.0.1:{port}/r/abc123")
            assert False, "Expected 302 redirect"
        except urllib.error.HTTPError as err:
            assert err.code == 302
            assert err.headers["Location"] == "/studio?job=abc123"

        # 3. /api/status
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status") as resp:
            assert resp.status == 200
            status = json.loads(resp.read().decode("utf-8"))
            assert status["version"] == __version__

        # 4. POST /api/generate -> SSE -> gallery & PNG download
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/generate",
            data=json.dumps({"model": "nemotron", "prompt": "test mountain", "size": "1024x1024", "seed": 7}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 202
            job_info = json.loads(resp.read().decode("utf-8"))
            job_id = job_info["job_id"]
            assert job_info["redirect_url"] == f"/r/{job_id}"

        # Wait briefly for fake backend completion
        for _ in range(40):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/jobs/{job_id}") as resp:
                j = json.loads(resp.read().decode("utf-8"))
                if j["status"] == "done":
                    break
            time.sleep(0.02)

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/gallery") as resp:
            gal = json.loads(resp.read().decode("utf-8"))
            assert len(gal["items"]) == 1
            assert gal["items"][0]["job_id"] == job_id

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/jobs/{job_id}/image.png") as resp:
            assert resp.status == 200
            assert resp.read()[:4] == b"\x89PNG"
    finally:
        server.shutdown()
        server.server_close()


def test_port_auto_fallback(tmp_path: Path) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        busy_port = busy.getsockname()[1]

        server = create_studio_server(
            port=busy_port,
            model_dir=tmp_path / "m",
            output_dir=tmp_path / "o",
        )
        try:
            assert server.server_address[1] != busy_port
        finally:
            server.server_close()


def test_cli_parser_and_version(capsys) -> None:
    parser = build_parser()
    args = parser.parse_args(["web", "--port", "8095", "--no-open"])
    assert args.command == "web"
    assert args.port == 8095
    assert args.no_open is True

    gen_args = parser.parse_args(["generate", "sunset", "--size", "1184x880", "--seed", "7", "--live-preview"])
    assert gen_args.command == "generate"
    assert gen_args.size == "1184x880"
    assert gen_args.seed == 7
    assert gen_args.live_preview is True
