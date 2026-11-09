"""Pluggable frame/video processing backends."""
from __future__ import annotations
from abc import ABC, abstractmethod
from pathlib import Path
import json, os, re, subprocess
import sys
import threading
import time
from typing import Callable
from .model_catalog import get_model, download_model, expose_weights_to_upstream, MODELS_DIR
from .engine_setup import DEFAULT_ENGINE_RUNTIME, ensure_realesrgan, DEFAULT_SEEDVR2_REPO, DEFAULT_SEEDVR2_RUNTIME, ensure_seedvr2_cli
from .cancellation import ProcessingCancelled
from .probe import probe_video

Progress = Callable[[int, str], None]
Preview = Callable[[Path], None]
CHECKPOINT_CHUNK_FRAMES = 120

STRUCTURED_PROGRESS_PATTERN = re.compile(r"OVE-PROGRESS:\s*(\{.*\})")


def parse_engine_progress(line: str) -> tuple[int, str] | None:
    """Parse a structured OVE-PROGRESS line emitted by the engine runner, falling
    back to the tqdm percentage/fraction text written by the upstream script."""
    structured = STRUCTURED_PROGRESS_PATTERN.search(line)
    if structured:
        try:
            payload = json.loads(structured.group(1))
            completed, total = int(payload.get("completed", 0)), int(payload.get("total", 0))
            if total > 0 and 0 <= completed <= total:
                percent = min(99, round(100 * completed / total))
                stage = payload.get("stage") or "inference"
                return percent, f"{stage}: {completed}/{total} frames"
        except (ValueError, TypeError):
            pass
    # SeedVR2-CLI emits explicit "progress: completed/total" markers per chunk window.
    milestone = re.search(r"progress:\s*(\d+)/(\d+)", line)
    if milestone and int(milestone.group(2)) > 0:
        return min(99, round(100 * int(milestone.group(1)) / int(milestone.group(2)))), line.strip()
    match = re.search(r"(\d+)%", line)
    if match:
        return min(99, int(match.group(1))), line.strip()
    fraction = re.search(r"(\d+)/(\d+)", line)
    if fraction and int(fraction.group(2)) > 0:
        return min(99, round(100 * int(fraction.group(1)) / int(fraction.group(2)))), line.strip()
    return None

class VideoBackend(ABC):
    name: str
    @abstractmethod
    def run(self, source: Path, frames_dir: Path, scale: float, progress: Progress,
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

    def run(self, source: Path, frames_dir: Path, scale: float, progress: Progress,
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
            progress_event = parse_engine_progress(line)
            if progress_event:
                progress(*progress_event)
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

def seedvr2_command(python: str, repo: Path, source: Path, output: Path, checkpoint: str,
                    models_dir: Path, resolution: int) -> list[str]:
    """Build the SeedVR2-CLI invocation. SDPA attention is used because the sparse
    sage kernels rely on Triton paths that are untested outside datacenter GPUs."""
    return [python, str(repo / "inference_cli.py"), str(source),
            "--output", str(output),
            "--dit_model", checkpoint,
            "--model_dir", str(models_dir),
            "--resolution", str(resolution),
            "--batch_size", "5", "--chunk_size", "33", "--temporal_overlap", "3",
            "--attention_mode", "sdpa", "--memory_policy", "auto",
            "--video_backend", "ffmpeg", "--resume", "--seed", "42"]


class SeedVR2Backend(VideoBackend):
    """Adapter for delvilo/SeedVR2-CLI (ByteDance SeedVR2 diffusion restoration).

    The CLI writes resumable checkpoint chunks alongside the output, so reruns
    with --resume continue where the previous attempt stopped."""
    name = "SeedVR2"

    def __init__(self, repo: str | Path = DEFAULT_SEEDVR2_REPO,
                 runtime: str | Path = DEFAULT_SEEDVR2_RUNTIME,
                 model_name: str = "seedvr2-3b-fp8", models_dir: Path | None = None):
        self.repo = Path(repo).expanduser().resolve()
        self.runtime = Path(runtime).expanduser().resolve()
        self.python = self.runtime / "bin/python"
        self.model_name = model_name
        self.models_dir = Path(models_dir).expanduser() if models_dir else MODELS_DIR
        self.cancel_event = threading.Event()
        self._process_lock = threading.Lock()
        self._process: subprocess.Popen | None = None

    def prepare(self, progress: Progress) -> None:
        self.python = ensure_seedvr2_cli(self.repo, self.runtime, progress, self.cancel_event)

    def cancel(self) -> None:
        self.cancel_event.set()
        with self._process_lock:
            process = self._process
        if process and process.poll() is None:
            process.terminate()

    def run(self, source: Path, frames_dir: Path, scale: float, progress: Progress,
            preview: Preview | None = None, checkpoint_dir: Path | None = None) -> None:
        if self.cancel_event.is_set():
            raise ProcessingCancelled("Processing cancelled by user")
        if not (self.repo / "inference_cli.py").is_file():
            self.prepare(progress)
        if not (self.repo / "inference_cli.py").is_file():
            raise FileNotFoundError(f"SeedVR2 engine script not found: {self.repo / 'inference_cli.py'}")
        model = get_model(self.model_name)
        download_model(model, progress=progress)
        if self.cancel_event.is_set():
            raise ProcessingCancelled("Processing cancelled by user")
        info = probe_video(source)
        if info.fps <= 0:
            raise ValueError("Could not determine input frame rate")
        short_edge = min(info.width, info.height)
        # SeedVR2's --resolution is the target short edge. Use the selected
        # profile's scale for enlargement; the pipeline applies the final fitted
        # profile dimensions after the model returns its video.
        resolution = max(round(short_edge * scale), short_edge)
        output = frames_dir / "seedvr2.mp4"
        cmd = seedvr2_command(str(self.python), self.repo, source, output,
                              model.weights[0].filename, self.models_dir, resolution)
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        existing_pythonpath = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(self.repo) + (os.pathsep + existing_pythonpath if existing_pythonpath else "")
        proc = subprocess.Popen(cmd, cwd=self.repo, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        with self._process_lock:
            self._process = proc
        if self.cancel_event.is_set() and proc.poll() is None:
            proc.terminate()
        assert proc.stdout
        for line in proc.stdout:
            progress_event = parse_engine_progress(line)
            if progress_event:
                progress(*progress_event)
        code = proc.wait()
        with self._process_lock:
            self._process = None
        if self.cancel_event.is_set():
            raise ProcessingCancelled("Processing cancelled by user")
        if code:
            raise RuntimeError(f"SeedVR2 exited with status {code}. Check the model weights and GPU memory available.")
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError("SeedVR2 completed without producing an output video")
        progress(100, "Restoration complete")

class RIFEBackend(VideoBackend):
    """Future extension point; not yet implemented."""
    name = "RIFE (planned)"
    def run(self, source: Path, frames_dir: Path, scale: float, progress: Progress,
            preview: Preview | None = None, checkpoint_dir: Path | None = None) -> None:
        raise NotImplementedError("RIFE frame interpolation is planned for a later milestone.")

class TemporalRestorationBackend(VideoBackend):
    """Future extension point for temporal denoising/restoration."""
    name = "Temporal restoration (planned)"
    def run(self, source: Path, frames_dir: Path, scale: float, progress: Progress,
            preview: Preview | None = None, checkpoint_dir: Path | None = None) -> None:
        raise NotImplementedError("Temporal restoration is planned for a later milestone.")
