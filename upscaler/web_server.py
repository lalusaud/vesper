"""Loopback-only HTTP adapter for running the desktop UI in a normal browser."""
from __future__ import annotations

import json
import mimetypes
import os
from pathlib import Path
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, unquote, urlparse
from uuid import uuid4

from . import desktop_bridge
from .core.probe import IMAGE_EXTENSIONS

PROJECT_DIR = Path(__file__).resolve().parents[1]
# VESPER_DATA_DIR relocates browser-mode uploads/outputs (see engine_setup.py).
_DATA_DIR = os.environ.get("VESPER_DATA_DIR")
WEB_DATA_DIR = Path(_DATA_DIR) / "web-data" if _DATA_DIR else PROJECT_DIR / "web-data"
UPLOAD_DIR = WEB_DATA_DIR / "uploads"
OUTPUT_DIR = WEB_DATA_DIR / "outputs"
MEDIA_LOCK = threading.Lock()
MEDIA_FILES: dict[str, Path] = {}
VIDEO_EXTENSIONS = {".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi"}
OUTPUT_EXTENSIONS = {".mp4", ".png"}
ALLOWED_HOSTS = {"127.0.0.1:8765", "localhost:8765", "127.0.0.1:5173", "localhost:5173", "127.0.0.1:5174", "localhost:5174"}
ALLOWED_ORIGINS = {"http://127.0.0.1:5173", "http://localhost:5173", "http://127.0.0.1:5174", "http://localhost:5174", "http://127.0.0.1:8765", "http://localhost:8765"}
LOOPBACK_CLIENTS = {"127.0.0.1", "::1", "::ffff:127.0.0.1"}


def _upload_ttl_seconds() -> float:
    """Retention window for uploaded videos in seconds (VESPER_UPLOAD_TTL_HOURS, 0 disables)."""
    try:
        hours = float(os.environ.get("VESPER_UPLOAD_TTL_HOURS", "72"))
    except ValueError:
        hours = 72.0
    return hours * 3600


def purge_expired_uploads(now: float | None = None) -> list[str]:
    """Delete uploaded videos older than the retention window."""
    ttl = _upload_ttl_seconds()
    if ttl <= 0:
        return []
    now = time.time() if now is None else now
    removed: list[str] = []
    if not UPLOAD_DIR.is_dir():
        return removed
    for candidate in UPLOAD_DIR.iterdir():
        try:
            if not candidate.is_file():
                continue
            if now - candidate.stat().st_mtime > ttl:
                candidate.unlink()
                removed.append(candidate.name)
        except OSError:
            continue
    return removed


def _apply_extra_origins() -> None:
    """Extend the allowed Origin/Host lists with configured entries, for example
    the address a reverse proxy or a tailnet interface publishes the UI on."""
    raw = os.environ.get("VESPER_EXTRA_ORIGINS", "")
    for item in raw.split(","):
        item = item.strip()
        if not item or item in ALLOWED_ORIGINS:
            continue
        ALLOWED_ORIGINS.add(item)
        ALLOWED_HOSTS.add(item.split("://", 1)[-1])


def _inside(path: str | Path, *roots: Path) -> Path:
    resolved = Path(path).expanduser().resolve()
    for root in roots:
        try:
            resolved.relative_to(root.resolve())
            return resolved
        except ValueError:
            continue
    raise ValueError("Browser mode can only access files imported through this browser session or exports created by the app.")


def _register_media(path: str | Path) -> tuple[str, Path]:
    resolved = _inside(path, UPLOAD_DIR, OUTPUT_DIR)
    if not resolved.is_file():
        raise FileNotFoundError("Media file does not exist.")
    media_id = uuid4().hex
    with MEDIA_LOCK:
        MEDIA_FILES[media_id] = resolved
    return media_id, resolved


class BrowserHandler(BaseHTTPRequestHandler):
    server_version = "VesperBrowser/1.0"

    def log_message(self, format: str, *args) -> None:
        print("[browser] " + format % args)

    def _check_local_request(self) -> bool:
        # Header checks alone cannot stop non-browser LAN clients when the port
        # is reachable remotely (for example VESPER_WEB_HOST=0.0.0.0 in Docker);
        # peer address validation keeps the service local-only.
        if self.client_address[0] not in LOOPBACK_CLIENTS:
            self.send_error(403, "Browser service accepts loopback connections only.")
            return False
        if self.headers.get("Host", "") not in ALLOWED_HOSTS:
            self.send_error(403, "Browser service accepts loopback requests only.")
            return False
        origin = self.headers.get("Origin")
        if origin and origin not in ALLOWED_ORIGINS:
            self.send_error(403, "Cross-origin requests are not allowed.")
            return False
        return True

    def _json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 1024 * 1024:
            raise ValueError("Invalid request body.")
        return json.loads(self.rfile.read(length))

    def do_GET(self) -> None:
        if not self._check_local_request():
            return
        parsed = urlparse(self.path)
        if parsed.path == "/api/events":
            self._events()
            return
        match = re.fullmatch(r"/api/media/([a-f0-9]{32})", parsed.path)
        if match:
            with MEDIA_LOCK:
                media_path = MEDIA_FILES.get(match.group(1))
            if not media_path or not media_path.is_file():
                self.send_error(404, "Media not found.")
                return
            self._serve_media(media_path, download="download" in parse_qs(parsed.query))
            return
        if parsed.path == "/api/health":
            try:
                self._json(200, desktop_bridge._handle("health", {}))
            except Exception as error:
                self._json(500, {"error": str(error)})
            return
        self.send_error(404)

    def do_HEAD(self) -> None:
        if not self._check_local_request():
            return
        parsed = urlparse(self.path)
        match = re.fullmatch(r"/api/media/([a-f0-9]{32})", parsed.path)
        if match:
            with MEDIA_LOCK:
                media_path = MEDIA_FILES.get(match.group(1))
            if media_path and media_path.is_file():
                self._serve_media(media_path, download="download" in parse_qs(parsed.query), head=True)
                return
        self.send_error(404)

    def _events(self) -> None:
        subscriber = desktop_bridge.subscribe_events()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        try:
            self.wfile.write(b": connected\n\n")
            self.wfile.flush()
            while True:
                try:
                    event = subscriber.get(timeout=15)
                    data = json.dumps(event, ensure_ascii=False).encode("utf-8")
                    self.wfile.write(b"data: " + data + b"\n\n")
                except __import__("queue").Empty:
                    self.wfile.write(b": keepalive\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            desktop_bridge.unsubscribe_events(subscriber)

    def _serve_media(self, path: Path, download: bool = False, head: bool = False) -> None:
        size = path.stat().st_size
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        headers = {"Accept-Ranges": "bytes", "Content-Type": content_type, "Cache-Control": "no-store"}
        range_header = self.headers.get("Range")
        start, end, status = 0, max(0, size - 1), 200
        if range_header:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header)
            if not match:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            if not match.group(1):
                suffix = int(match.group(2) or "0")
                start = max(0, size - suffix)
            else:
                start = int(match.group(1))
                end = int(match.group(2)) if match.group(2) else max(0, size - 1)
            end = min(end, max(0, size - 1))
            if start >= size or end < start:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            status = 206
            headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        length = max(0, end - start + 1) if size else 0
        headers["Content-Length"] = str(length)
        if download:
            headers["Content-Disposition"] = f"attachment; filename*=UTF-8''{quote(path.name)}"
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        if head or not size:
            return
        with path.open("rb") as media:
            media.seek(start)
            remaining = length
            while remaining:
                chunk = media.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def do_POST(self) -> None:
        if not self._check_local_request():
            return
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/upload":
                self._upload(parse_qs(parsed.query))
                return
            if parsed.path == "/api/media/register":
                payload = self._read_json()
                media_id, media_path = _register_media(payload["path"])
                self._json(200, {"url": f"/api/media/{media_id}", "downloadUrl": f"/api/media/{media_id}?download=1",
                                 "name": media_path.name})
                return
            if parsed.path == "/api/output":
                payload = self._read_json()
                source = _inside(payload["source"], UPLOAD_DIR)
                preferred = payload.get("preferred")
                path = self._resume_output(preferred) if preferred else self._new_output(payload.get("name", "enhanced.mp4"))
                self._json(200, {"path": str(path)})
                return
            if parsed.path == "/api/request":
                payload = self._read_json()
                method, params = payload.get("method"), payload.get("params") or {}
                self._validate_request_paths(method, params)
                self._json(200, {"result": desktop_bridge._handle(method, params)})
                return
            self.send_error(404)
        except Exception as error:
            self._json(400, {"error": str(error)})

    def _upload(self, query: dict[str, list[str]]) -> None:
        name = Path(unquote((query.get("name") or ["video.mp4"])[0])).name
        suffix = Path(name).suffix.lower()
        if suffix not in VIDEO_EXTENSIONS and suffix not in IMAGE_EXTENSIONS:
            raise ValueError("Choose an MP4, MOV, MKV, WEBM, AVI, or M4V video, or a PNG, JPG, WEBP, BMP, or TIFF image.")
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            raise ValueError("The selected file is empty.")
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        target = UPLOAD_DIR / f"{uuid4().hex}_{name}"
        remaining = length
        try:
            with target.open("wb") as output:
                while remaining:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise ValueError("The browser upload ended before the full file arrived.")
                    output.write(chunk)
                    remaining -= len(chunk)
        except Exception:
            target.unlink(missing_ok=True)
            raise
        purged = purge_expired_uploads()
        if purged:
            print(f"[browser] Purged {len(purged)} expired upload(s)", flush=True)
        self._json(200, {"path": str(target), "name": name, "bytes": length})

    def _new_output(self, suggested: str) -> Path:
        name = Path(suggested).name
        stem = Path(name).stem or "enhanced"
        suffix = Path(name).suffix.lower()
        if suffix not in OUTPUT_EXTENSIONS:
            suffix = ".mp4"
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        candidate = OUTPUT_DIR / f"{stem}{suffix}"
        counter = 2
        while candidate.exists():
            candidate = OUTPUT_DIR / f"{stem}_{counter}{suffix}"
            counter += 1
        return candidate

    def _resume_output(self, preferred: str) -> Path:
        path = _inside(preferred, OUTPUT_DIR)
        if path.suffix.lower() not in OUTPUT_EXTENSIONS:
            raise ValueError("Enhanced exports must use the MP4 or PNG format.")
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        return path

    def _validate_request_paths(self, method: str, params: dict) -> None:
        if method in {"probe_video", "probe_image"}:
            params["path"] = str(_inside(params["path"], UPLOAD_DIR))
        elif method in {"start_process", "start_image_process"}:
            params["source"] = str(_inside(params["source"], UPLOAD_DIR))
            params["output"] = str(_inside(params["output"], OUTPUT_DIR))
        elif method not in {"health", "process_status", "preview_frame", "cancel_process", "download_model"}:
            raise ValueError("Unknown browser request.")


class LoopbackHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> None:
    host = os.environ.get("VESPER_WEB_HOST", "127.0.0.1")
    _apply_extra_origins()
    global_server = LoopbackHTTPServer((host, int(os.environ.get("OVE_WEB_PORT", "8765"))), BrowserHandler)
    desktop_bridge._web_server_mode = True
    purged = purge_expired_uploads()
    if purged:
        print(f"[browser] Purged {len(purged)} expired upload(s) at startup", flush=True)
    display_host = "127.0.0.1" if host == "0.0.0.0" else host
    print(f"Browser API listening on http://{display_host}:{global_server.server_port}")
    try:
        global_server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        global_server.server_close()


if __name__ == "__main__":
    main()
