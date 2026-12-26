"""JSON-lines bridge used by the Electron desktop shell."""
from __future__ import annotations

import base64
import json
import platform
import queue
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from .core.backends import RealESRGANBackend, RealESRGANImageBackend, RIFEBackend, SeedVR2Backend
from .core.cancellation import ProcessingCancelled
from .core.engine_setup import DEFAULT_ENGINE_REPO, DEFAULT_SEEDVR2_REPO, gpu_memory_info
from .core.model_catalog import (
    MODELS, MODELS_DIR, delete_model_download, download_model, enabled_models,
    format_size, get_model, model_disk_bytes, model_is_downloaded, set_model_enabled,
    seedvr2_unsupported_reason, rife_unsupported_reason,
)
from .core.probe import check_compatibility, probe_image, probe_video
from .core.image_pipeline import ImagePipeline
from .core.pipeline import VideoPipeline
from .core.profiles import OUTPUT_PROFILES

_write_lock = threading.Lock()
_preview_lock = threading.Lock()
_event_lock = threading.Lock()
_event_subscribers: set[queue.Queue] = set()
_web_server_mode = False
_active_preview_dir: Path | None = None
_active_job: dict | None = None
_model_download_lock = threading.Lock()
_model_downloads: set[str] = set()


def send(message: dict) -> None:
    if message.get("event"):
        with _event_lock:
            subscribers = tuple(_event_subscribers)
        for subscriber in subscribers:
            try:
                subscriber.put_nowait(message)
            except queue.Full:
                try:
                    subscriber.get_nowait()
                    subscriber.put_nowait(message)
                except (queue.Empty, queue.Full):
                    pass
    if _web_server_mode:
        return
    with _write_lock:
        sys.stdout.write(json.dumps(message, ensure_ascii=False) + "\n")
        sys.stdout.flush()


def subscribe_events() -> queue.Queue:
    subscriber: queue.Queue = queue.Queue(maxsize=128)
    with _event_lock:
        _event_subscribers.add(subscriber)
    return subscriber


def unsubscribe_events(subscriber: queue.Queue) -> None:
    with _event_lock:
        _event_subscribers.discard(subscriber)


def _models() -> list[dict]:
    detected, detail, gpu_memory_mib = gpu_memory_info()
    enabled = enabled_models(MODELS_DIR)
    entries = []
    for model in MODELS:
        unsupported = rife_unsupported_reason() if model.engine == "rife" else seedvr2_unsupported_reason(model, detected, detail, gpu_memory_mib)
        entries.append({"key": model.key, "name": model.name, "description": model.description,
                        "bestFor": model.best_for or model.description,
                        "engine": model.engine, "unsupported": unsupported,
                        "estimatedBytes": model.estimated_bytes, "size": format_size(model.estimated_bytes),
                        "downloaded": model_is_downloaded(model, MODELS_DIR),
                        "diskBytes": model_disk_bytes(model, MODELS_DIR), "enabled": enabled[model.key],
                        "minimumGpuMiB": model.minimum_gpu_mib,
                        "files": [{"name": weight.filename, "size": weight.estimated_bytes, "url": weight.url}
                                  for weight in model.weights]})
    return entries


def _ffmpeg_preview(path: Path) -> str | None:
    """Downscale any media file to a base64 JPEG data URL for the workspace preview."""
    if not shutil.which("ffmpeg"):
        return None
    result = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", "0", "-i", str(path),
                             "-frames:v", "1", "-vf", "scale=1000:-2:force_original_aspect_ratio=decrease",
                             "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1"], capture_output=True, check=False)
    if result.returncode or not result.stdout:
        result = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path), "-frames:v", "1",
                                 "-vf", "scale=1000:-2:force_original_aspect_ratio=decrease", "-f", "image2pipe",
                                 "-vcodec", "mjpeg", "pipe:1"], capture_output=True, check=False)
    if result.returncode or not result.stdout:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(result.stdout).decode("ascii")


def _preview(path: Path) -> str | None:
    try:
        if path.suffix.lower() in {".jpg", ".jpeg"} and path.is_file() and path.stat().st_size:
            # SeedVR2 previews are already high-quality JPEGs; re-encoding them
            # through FFmpeg visibly softens the enhanced frame, so keep the
            # original bytes and their native resolution.
            return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
    except OSError:
        pass
    return _ffmpeg_preview(path)


def _engine_repo() -> Path:
    candidates = [DEFAULT_ENGINE_REPO, Path.home() / "src" / "Real-ESRGAN", Path.home() / "Real-ESRGAN"]
    return next((path for path in candidates if (path / "inference_realesrgan_video.py").is_file()), DEFAULT_ENGINE_REPO)


def _handle(method: str, params: dict):
    global _active_preview_dir, _active_job
    if method == "health":
        checks = check_compatibility()
        engine = _engine_repo()
        detection = {"darwin": platform.system() == "Darwin", "gpu": gpu_memory_info()}
        return {"checks": [{"name": name, "ok": ok, "detail": detail} for name, ok, detail in checks],
                "models": _models(), "modelsDirectory": str(MODELS_DIR),
                "engineReady": (engine / "inference_realesrgan_video.py").is_file(),
                "engineDirectory": str(engine),
                "seedVR2Ready": (DEFAULT_SEEDVR2_REPO / "inference_cli.py").is_file(),
                "seedVR2Directory": str(DEFAULT_SEEDVR2_REPO),
                "gpu": {"detected": detection["gpu"][0], "detail": detection["gpu"][1],
                        "memoryMiB": detection["gpu"][2], "darwin": detection["darwin"]}}
    if method == "probe_video":
        path = Path(params["path"]).expanduser()
        info = probe_video(path)
        return {"path": str(path), "name": path.name, "width": info.width, "height": info.height,
                "fps": info.fps, "duration": info.duration, "hasAudio": info.has_audio, "preview": _preview(path)}
    if method == "probe_image":
        path = Path(params["path"]).expanduser()
        info = probe_image(path)
        return {"path": str(path), "name": path.name, "width": info.width, "height": info.height,
                "preview": _ffmpeg_preview(path)}
    if method == "preview_frame":
        index = max(0, int(params["index"]))
        with _preview_lock:
            directory = _active_preview_dir
        frame = directory / f"{index:08d}.jpg" if directory else None
        if frame and frame.is_file():
            return {"index": index, "preview": _preview(frame)}
        return {"index": index, "preview": None}
    if method == "cancel_process":
        with _preview_lock:
            job = _active_job
            backend = job.get("backend") if job else None
            if job:
                job["cancel_event"].set()
        if backend:
            backend.cancel()
        return {"accepted": job is not None}
    if method == "process_status":
        with _preview_lock:
            if not _active_job:
                return {"active": False}
            output_exists = Path(_active_job["output"]).is_file()
            completed = bool(_active_job.get("completed") and output_exists)
            return {"active": not completed, "completed": completed,
                    "source": _active_job["source"], "output": _active_job["output"],
                    "model": _active_job["model"], "profile": _active_job["profile"],
                    "percent": _active_job["percent"], "status": _active_job["status"],
                    "completedFrames": _active_job["completedFrames"], "totalFrames": _active_job["totalFrames"]}
    if method == "set_model_enabled":
        model = get_model(str(params["key"]))
        enabled = set_model_enabled(model.key, bool(params["enabled"]), MODELS_DIR)
        models = _models()
        send({"event": "models_changed", "models": models})
        return {"models": models, "enabled": enabled[model.key]}
    if method == "delete_model":
        model = get_model(str(params["key"]))
        with _preview_lock:
            if _active_job and _active_job.get("model") == model.key:
                raise RuntimeError("This model is being used by the active processing job and cannot be deleted yet.")
        with _model_download_lock:
            if model.key in _model_downloads:
                raise RuntimeError("This model is currently downloading and cannot be deleted yet.")
        freed = delete_model_download(model, MODELS_DIR)
        models = _models()
        send({"event": "model_deleted", "key": model.key, "models": models, "freedBytes": freed})
        return {"models": models, "freedBytes": freed}
    if method == "download_model":
        key = params["key"]
        model = next((item for item in MODELS if item.key == key), None)
        if model is None:
            raise ValueError(f"Unknown model: {key}")
        unsupported = rife_unsupported_reason() if model.engine == "rife" else None
        if unsupported:
            raise RuntimeError(unsupported)
        with _model_download_lock:
            if key in _model_downloads:
                return {"started": False, "alreadyDownloading": True}
            _model_downloads.add(key)
        def work():
            try:
                download_model(model, MODELS_DIR,
                               lambda percent, status: send({"event": "model_progress", "key": key, "percent": percent, "status": status}))
                send({"event": "model_downloaded", "key": key, "models": _models()})
            except Exception as error:
                send({"event": "model_error", "key": key, "error": str(error)})
            finally:
                with _model_download_lock:
                    _model_downloads.discard(key)
        threading.Thread(target=work, daemon=True).start()
        return {"started": True}
    if method == "start_process":
        params = dict(params)
        with _preview_lock:
            if _active_job is not None:
                raise RuntimeError("A job is already being processed. Wait for it to finish or cancel it before starting another.")
        profile = params.get("profile", "full_hd")
        if profile not in OUTPUT_PROFILES:
            raise ValueError(f"Unknown output profile: {profile}")
        model = get_model(params["model"])
        if not enabled_models(MODELS_DIR).get(model.key, True):
            raise ValueError(f"{model.name} is disabled. Enable it in Settings → Models before processing.")
        if profile == "60fps" and model.engine != "rife":
            raise ValueError("The 60 FPS profile requires the RIFE model.")
        if model.engine == "rife" and profile != "60fps":
            raise ValueError("RIFE requires the 60 FPS profile.")
        source, output = Path(params["source"]), Path(params["output"])
        preview_dir = output.parent / f".{output.stem}_live_preview"
        shutil.rmtree(preview_dir, ignore_errors=True)
        job = {"cancel_event": threading.Event(), "backend": None, "source": str(source), "output": str(output),
               "model": params["model"], "profile": profile, "percent": 0,
               "status": "Starting enhancement…", "completedFrames": 0, "totalFrames": 0}
        with _preview_lock:
            _active_preview_dir = preview_dir
            _active_job = job
        def work():
            global _active_preview_dir, _active_job
            try:
                model_key = params["model"]
                model = get_model(model_key)
                if model.engine == "rife":
                    unsupported = rife_unsupported_reason()
                    if unsupported:
                        raise RuntimeError(unsupported)
                    backend = RIFEBackend(models_dir=MODELS_DIR)
                elif model.engine == "seedvr2":
                    unsupported = seedvr2_unsupported_reason(model, *gpu_memory_info())
                    if unsupported:
                        raise RuntimeError(f"{model.name} cannot run on this machine. {unsupported}")
                    backend = SeedVR2Backend(model_name=model_key, models_dir=MODELS_DIR)
                else:
                    backend = RealESRGANBackend(_engine_repo(), model_name=model_key)
                with _preview_lock:
                    job["backend"] = backend
                if job["cancel_event"].is_set():
                    backend.cancel()

                def report_progress(percent: int, status: str) -> None:
                    with _preview_lock:
                        job["percent"] = percent
                        job["status"] = status
                    send({"event": "process_progress", "percent": percent, "status": status})
                    if "inference" in status:
                        match = re.search(r"\b(\d+)\s*/\s*(\d+)\b", status)
                        if match:
                            with _preview_lock:
                                job["completedFrames"] = int(match.group(1))
                                job["totalFrames"] = int(match.group(2))
                            send({"event": "process_frames", "completed": int(match.group(1)), "total": int(match.group(2))})

                backend.prepare(report_progress)
                def preview_ready(frame_path: Path) -> None:
                    preview = _preview(frame_path)
                    if preview:
                        send({"event": "process_preview", "preview": preview})
                VideoPipeline(backend).process(source, output, profile,
                    report_progress,
                    preview=preview_ready, cancel_event=job["cancel_event"])
                with _preview_lock:
                    job["completed"] = True
                    job["status"] = "Export complete"
                    job["percent"] = 100
                # Avoid delaying completion on an optional JPEG thumbnail
                # decode. The output video itself supplies the comparison view.
                send({"event": "process_done", "output": str(output), "preview": None})
            except ProcessingCancelled:
                output.unlink(missing_ok=True)
                send({"event": "process_cancelled"})
            except Exception as error:
                send({"event": "process_error", "error": str(error)})
            finally:
                shutil.rmtree(preview_dir, ignore_errors=True)
                with _preview_lock:
                    if _active_job is job:
                        _active_job = None
                        _active_preview_dir = None
        threading.Thread(target=work, daemon=True).start()
        return {"started": True}
    if method == "start_image_process":
        params = dict(params)
        with _preview_lock:
            if _active_job is not None:
                raise RuntimeError("A job is already being processed. Wait for it to finish or cancel it before starting another.")
        profile = params.get("profile", "full_hd")
        if profile not in OUTPUT_PROFILES or profile == "60fps":
            raise ValueError("Image upscaling supports the HD, Full HD, and 4K profiles.")
        model = get_model(params["model"])
        if model.engine != "realesrgan":
            raise ValueError(f"{model.name} cannot upscale still images. Choose a Real-ESRGAN model.")
        if not enabled_models(MODELS_DIR).get(model.key, True):
            raise ValueError(f"{model.name} is disabled. Enable it in Settings → Models before processing.")
        source, output = Path(params["source"]), Path(params["output"])
        if output.suffix.lower() != ".png":
            raise ValueError("Enhanced image exports must use the PNG format.")
        job = {"cancel_event": threading.Event(), "backend": None, "source": str(source), "output": str(output),
               "model": params["model"], "profile": profile, "percent": 0,
               "status": "Starting upscaling…", "completedFrames": 0, "totalFrames": 0}
        with _preview_lock:
            _active_job = job
        def work():
            global _active_job
            try:
                backend = RealESRGANImageBackend(_engine_repo(), model_name=params["model"])
                with _preview_lock:
                    job["backend"] = backend
                if job["cancel_event"].is_set():
                    backend.cancel()

                def report_progress(percent: int, status: str) -> None:
                    with _preview_lock:
                        job["percent"] = percent
                        job["status"] = status
                    send({"event": "process_progress", "percent": percent, "status": status})

                backend.prepare(report_progress)
                ImagePipeline(backend).process(source, output, profile, report_progress,
                                               cancel_event=job["cancel_event"])
                with _preview_lock:
                    job["completed"] = True
                    job["status"] = "Upscale complete"
                    job["percent"] = 100
                send({"event": "process_done", "output": str(output), "preview": None})
            except ProcessingCancelled:
                output.unlink(missing_ok=True)
                send({"event": "process_cancelled"})
            except Exception as error:
                send({"event": "process_error", "error": str(error)})
            finally:
                with _preview_lock:
                    if _active_job is job:
                        _active_job = None
        threading.Thread(target=work, daemon=True).start()
        return {"started": True}
    raise ValueError(f"Unknown request: {method}")


def main() -> None:
    for line in sys.stdin:
        request = None
        try:
            request = json.loads(line)
            result = _handle(request["method"], request.get("params", {}))
            send({"id": request["id"], "result": result})
        except Exception as error:
            send({"id": request.get("id") if request else None, "error": str(error)})


if __name__ == "__main__":
    main()
