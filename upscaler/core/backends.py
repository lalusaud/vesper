"""Pluggable frame/video processing backends."""
from __future__ import annotations
from abc import ABC, abstractmethod
from pathlib import Path
import os, re, subprocess
import sys
import threading
import time
from typing import Callable
from .model_catalog import get_model, download_model, expose_weights_to_upstream
from .engine_setup import DEFAULT_ENGINE_RUNTIME, ensure_realesrgan
from .cancellation import ProcessingCancelled

Progress = Callable[[int, str], None]
Preview = Callable[[Path], None]
CHECKPOINT_CHUNK_FRAMES = 120

class VideoBackend(ABC):
    name: str
    @abstractmethod
    def run(self, source: Path, frames_dir: Path, scale: int, progress: Progress,
            preview: Preview | None = None, checkpoint_dir: Path | None = None) -> None: ...

class RealESRGANBackend(VideoBackend):
    """Adapter for xinntao/Real-ESRGAN's official video inference script."""
    name = "Real-ESRGAN"
    def __init__(self, repo: str | Path, python: str | None = None, model_name: str = "realesr-general-x4v3",
                 runtime: str | Path = DEFAULT_ENGINE_RUNTIME):
        self.repo = Path(repo).expanduser()
        self.runtime = Path(runtime).expanduser()
        self.script_path: Path | None = None
        self.cancel_event = threading.Event()
        self._process_lock = threading.Lock()
        self._process: subprocess.Popen | None = None
        if python:
            self.python = python
        else:
            suffix = Path("Scripts/python.exe") if os.name == "nt" else Path("bin/python")
            candidates = (self.repo / ".venv" / suffix, self.repo / "venv" / suffix)
            self.python = str(next((p for p in candidates if p.is_file()), Path(sys.executable)))
        self.model_name = model_name

    def prepare(self, progress: Progress) -> None:
        self.python = str(ensure_realesrgan(self.repo, self.runtime, progress, self.cancel_event))
        self.script_path = self.runtime / "inference_realesrgan_video.py"

    def cancel(self) -> None:
        self.cancel_event.set()
        with self._process_lock:
            process = self._process
        if process and process.poll() is None:
            process.terminate()

    def run(self, source: Path, frames_dir: Path, scale: int, progress: Progress,
            preview: Preview | None = None, checkpoint_dir: Path | None = None) -> None:
        if self.cancel_event.is_set():
            raise ProcessingCancelled("Processing cancelled by user")
        script = self.script_path or (self.repo / "inference_realesrgan_video.py")
        if not script.is_file():
            raise FileNotFoundError(f"Real-ESRGAN video script not found: {script}\nClone https://github.com/xinntao/Real-ESRGAN and install its requirements.")
        model = get_model(self.model_name)
        download_model(model, progress=progress)
        if self.cancel_event.is_set():
            raise ProcessingCancelled("Processing cancelled by user")
        expose_weights_to_upstream(self.repo, model)
        live_preview_dir = frames_dir.with_name(frames_dir.name.removesuffix("_frames") + "_live_preview")
        cmd = [self.python, str(script), "-i", str(source), "-n", model.key,
               "-s", str(scale), "--suffix", "upscaled", "-o", str(frames_dir),
               "--preview_frame", str(frames_dir / "first_enhanced.jpg"),
               "--preview_frames_dir", str(live_preview_dir)]
        if checkpoint_dir:
            cmd.extend(["--checkpoint_dir", str(checkpoint_dir), "--checkpoint_chunk_frames",
                        str(CHECKPOINT_CHUNK_FRAMES)])
        env = os.environ.copy()
        env.setdefault("PYTHONUNBUFFERED", "1")
        existing_pythonpath = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(self.repo) + (os.pathsep + existing_pythonpath if existing_pythonpath else "")
        proc = subprocess.Popen(cmd, cwd=self.repo, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        with self._process_lock:
            self._process = proc
        if self.cancel_event.is_set() and proc.poll() is None:
            proc.terminate()
        preview_path = frames_dir / "first_enhanced.jpg"
        preview_state = {"sent": False}

        def publish_preview() -> None:
            if not preview or preview_state["sent"] or not preview_path.is_file():
                return
            try:
                if preview_path.stat().st_size > 0:
                    preview_state["sent"] = True
                    preview(preview_path)
            except Exception:
                # A failed preview must not interrupt the actual video export.
                pass

        def watch_preview() -> None:
            while proc.poll() is None and not preview_state["sent"]:
                publish_preview()
                if not preview_state["sent"]:
                    time.sleep(0.15)

        preview_watcher = threading.Thread(target=watch_preview, daemon=True)
        preview_watcher.start()
        assert proc.stdout
        for line in proc.stdout:
            m = re.search(r"(\d+)%", line)
            if m:
                progress(min(99, int(m.group(1))), line.strip())
            else:
                fraction = re.search(r"(\d+)/(\d+)", line)
                if fraction and int(fraction.group(2)) > 0:
                    percent = int(100 * int(fraction.group(1)) / int(fraction.group(2)))
                    progress(min(99, percent), line.strip())
        code = proc.wait()
        publish_preview()
        preview_watcher.join(timeout=1)
        with self._process_lock:
            self._process = None
        if self.cancel_event.is_set():
            raise ProcessingCancelled("Processing cancelled by user")
        if code:
            raise RuntimeError(f"Real-ESRGAN exited with status {code}. Check its PyTorch device support, dependencies, and model weights.")
        progress(100, "Upscaling complete")

class RIFEBackend(VideoBackend):
    """Future extension point; not yet implemented."""
    name = "RIFE (planned)"
    def run(self, source: Path, frames_dir: Path, scale: int, progress: Progress,
            preview: Preview | None = None, checkpoint_dir: Path | None = None) -> None:
        raise NotImplementedError("RIFE frame interpolation is planned for a later milestone.")

class TemporalRestorationBackend(VideoBackend):
    """Future extension point for temporal denoising/restoration."""
    name = "Temporal restoration (planned)"
    def run(self, source: Path, frames_dir: Path, scale: int, progress: Progress,
            preview: Preview | None = None, checkpoint_dir: Path | None = None) -> None:
        raise NotImplementedError("Temporal restoration is planned for a later milestone.")
