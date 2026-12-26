"""Pluggable frame/video processing backends."""
from __future__ import annotations
from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path
import json, os, re, shutil, subprocess
import sys
import threading
import time
from collections import deque
from typing import Callable
from .model_catalog import get_model, download_model, expose_weights_to_upstream, MODELS_DIR, model_is_downloaded, rife_unsupported_reason
from .engine_setup import DEFAULT_ENGINE_RUNTIME, ensure_realesrgan, DEFAULT_SEEDVR2_REPO, DEFAULT_SEEDVR2_RUNTIME, ensure_seedvr2_cli
from .cancellation import ProcessingCancelled
from .probe import probe_video

Progress = Callable[[int, str], None]
Preview = Callable[[Path], None]
CHECKPOINT_CHUNK_FRAMES = 120
SEEDVR2_PREVIEW_FILTER = "scale=w='min(1920,iw)':h='min(1080,ih)':force_original_aspect_ratio=decrease"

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
        recent_output: deque[str] = deque(maxlen=40)
        for line in proc.stdout:
            recent_output.append(line.rstrip())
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
            detail = "\n".join(recent_output).strip()
            message = f"Real-ESRGAN exited with status {code}."
            if detail:
                message += f"\nRecent engine output:\n{detail}"
            else:
                message += " No diagnostic output was reported. Check its PyTorch device support, dependencies, and model weights."
            raise RuntimeError(message)
        progress(100, "Upscaling complete")

class RealESRGANImageBackend:
    """Adapter for xinntao/Real-ESRGAN's official image inference script.

    Shares the engine checkout, isolated runtime, and model library with
    RealESRGANBackend, but runs the still-image runner and writes a single
    upscaled PNG instead of a video."""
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
        self.script_path = self.runtime / "inference_realesrgan_image.py"

    def cancel(self) -> None:
        self.cancel_event.set()
        with self._process_lock:
            process = self._process
        if process and process.poll() is None:
            process.terminate()

    def run(self, source: Path, output_dir: Path, scale: float, progress: Progress,
            tile: int = 0) -> Path:
        """Upscale one still image and return the path of the produced PNG."""
        if self.cancel_event.is_set():
            raise ProcessingCancelled("Processing cancelled by user")
        script = self.script_path or (self.repo / "inference_realesrgan.py")
        if not script.is_file():
            raise FileNotFoundError(f"Real-ESRGAN image script not found: {script}\nClone https://github.com/xinntao/Real-ESRGAN and install its requirements.")
        model = get_model(self.model_name)
        download_model(model, progress=progress)
        if self.cancel_event.is_set():
            raise ProcessingCancelled("Processing cancelled by user")
        expose_weights_to_upstream(self.repo, model)
        output_dir.mkdir(parents=True, exist_ok=True)
        cmd = [self.python, str(script), "-i", str(source), "-n", model.key,
               "-s", str(scale), "--suffix", "upscaled", "--ext", "png",
               "--tile", str(tile), "-o", str(output_dir)]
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
        assert proc.stdout
        recent_output: deque[str] = deque(maxlen=40)
        for line in proc.stdout:
            recent_output.append(line.rstrip())
            if self.cancel_event.is_set() and proc.poll() is None:
                proc.terminate()
        code = proc.wait()
        with self._process_lock:
            self._process = None
        if self.cancel_event.is_set():
            raise ProcessingCancelled("Processing cancelled by user")
        if code:
            detail = "\n".join(recent_output).strip()
            message = f"Real-ESRGAN image inference exited with status {code}."
            if detail:
                message += f"\nRecent engine output:\n{detail}"
            else:
                message += " No diagnostic output was reported. Check its PyTorch device support, dependencies, and model weights."
            raise RuntimeError(message)
        produced = output_dir / f"{source.stem}_upscaled.png"
        if not produced.is_file():
            candidates = sorted(output_dir.glob("*_upscaled.png"))
            if not candidates:
                raise RuntimeError("Real-ESRGAN completed without producing an upscaled image")
            produced = candidates[0]
        return produced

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


def seedvr2_chunk_previews(chunks_dir: Path, live_preview_dir: Path, first_enhanced: Path,
                           preview: Preview | None, state: dict, cursor: int) -> int:
    """Extract preview JPEGs from finalized SeedVR2 checkpoint chunks.

    Each chunk file stores only the frames that belong to the final output and
    is atomically renamed when complete, so sequential extraction of
    ``chunk_*.mp4`` in numeric order produces correctly indexed previews."""
    entries = []
    for chunk_file in sorted(chunks_dir.glob("chunk_*.mp4")):
        if chunk_file in state["seen"]:
            continue
        entries.append(chunk_file)
    if not entries:
        return cursor
    live_preview_dir.mkdir(parents=True, exist_ok=True)
    for chunk_file in entries:
        pattern = str(live_preview_dir / "%08d.jpg")
        result = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                                 "-i", str(chunk_file),
                                 "-vf", SEEDVR2_PREVIEW_FILTER,
                                 "-q:v", "2", "-start_number", str(cursor), pattern],
                                capture_output=True, text=True, check=False)
        written = 0
        while (live_preview_dir / f"{cursor + written:08d}.jpg").is_file():
            written += 1
        if written and not state["sent"]:
            try:
                first = live_preview_dir / f"{cursor:08d}.jpg"
                shutil.copy2(first, first_enhanced)
                if preview:
                    preview(first_enhanced)
                state["sent"] = True
            except Exception:
                pass
        cursor += written
        state["seen"].add(chunk_file)
    return cursor


def seedvr2_output_previews(output: Path, live_preview_dir: Path, start: int, fps: float) -> int:
    """Extract the remaining preview JPEGs straight from the finished output.

    SeedVR2-CLI deletes its checkpoint chunks as soon as the final video is
    assembled, so the final chunk can be missed by chunk polling; accurate
    input seek skips the already-extracted prefix and the first written frame
    lands on index `start`."""
    live_preview_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(live_preview_dir / "%08d.jpg")
    # Aim between `start-1` and `start` so rounding can never swallow frame `start`.
    seek_seconds = max(0.0, (start - 0.5) / fps)
    result = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                             "-ss", f"{seek_seconds:.6f}", "-i", str(output),
                             "-vf", SEEDVR2_PREVIEW_FILTER,
                             "-q:v", "2", "-start_number", str(start), pattern],
                            capture_output=True, text=True, check=False)
    written = 0
    while (live_preview_dir / f"{start + written:08d}.jpg").is_file():
        written += 1
    return start + written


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
        live_preview_dir = frames_dir.with_name(frames_dir.name.removesuffix("_frames") + "_live_preview")
        first_enhanced = frames_dir / "first_enhanced.jpg"
        total_frames = max(1, round(info.duration * info.fps))
        preview_state = {"seen": set(), "sent": False, "cursor": 0, "reported": 0}
        preview_stop = threading.Event()
        chunks_dir = frames_dir / f".{output.name}_chunks"

        def report_preview_progress() -> None:
            completed = min(preview_state["cursor"], total_frames)
            if completed <= preview_state["reported"]:
                return
            preview_state["reported"] = completed
            progress(min(99, round(completed * 100 / total_frames)),
                     f"inference: {completed}/{total_frames} frames")

        def watch_chunks() -> None:
            while True:
                if chunks_dir.is_dir():
                    try:
                        preview_state["cursor"] = seedvr2_chunk_previews(
                            chunks_dir, live_preview_dir, first_enhanced,
                            preview, preview_state, preview_state["cursor"])
                        report_preview_progress()
                    except Exception:
                        # A preview failure must never interrupt the actual export.
                        pass
                if preview_stop.wait(0.4):
                    # run() performs the final sweep itself before cleanup.
                    return

        proc = subprocess.Popen(cmd, cwd=self.repo, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        with self._process_lock:
            self._process = proc
        if self.cancel_event.is_set() and proc.poll() is None:
            proc.terminate()
        preview_watcher = threading.Thread(target=watch_chunks, daemon=True)
        preview_watcher.start()
        assert proc.stdout
        recent_output: deque[str] = deque(maxlen=16)
        try:
            for line in proc.stdout:
                text = line.strip()
                recent_output.append(text[-240:])
                progress_event = parse_engine_progress(text)
                if progress_event:
                    progress(*progress_event)
            code = proc.wait()
        finally:
            preview_stop.set()
            preview_watcher.join()
        with self._process_lock:
            self._process = None
        if self.cancel_event.is_set():
            raise ProcessingCancelled("Processing cancelled by user")
        if code:
            details = "\n".join(recent_output) or "(CLI returned no output)"
            raise RuntimeError(f"SeedVR2 exited with status {code}. Check the model weights and GPU memory available. Recent CLI output:\n{details}")
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError("SeedVR2 completed without producing an output video")
        # Extract any chunk finalized since the watcher's last sweep before the
        # pipeline deletes the work directory. Checkpoint chunks are removed by
        # the CLI once the video is assembled, so also backfill the tail (and a
        # fully cached rerun's frames) straight from the finished output.
        if chunks_dir.is_dir():
            try:
                preview_state["cursor"] = seedvr2_chunk_previews(
                    chunks_dir, live_preview_dir, first_enhanced,
                    preview, preview_state, preview_state["cursor"])
                report_preview_progress()
            except Exception:
                pass
        if preview_state["cursor"] < total_frames:
            try:
                preview_state["cursor"] = seedvr2_output_previews(
                    output, live_preview_dir, preview_state["cursor"], info.fps)
                report_preview_progress()
                if preview and not preview_state["sent"] and preview_state["cursor"]:
                    preview(first_enhanced)
                    preview_state["sent"] = True
            except Exception:
                pass
        progress(100, "Restoration complete")

class RIFEBackend(VideoBackend):
    """Portable RIFE ncnn-vulkan backend for exact 60 FPS frame interpolation."""
    name = "RIFE"
    output_fps = 60.0

    def __init__(self, models_dir: str | Path = MODELS_DIR):
        self.models_dir = Path(models_dir).expanduser()
        self.runtime = self.models_dir / "rife-ncnn-vulkan"
        self.cancel_event = threading.Event()
        self._process_lock = threading.Lock()
        self._process: subprocess.Popen | None = None

    def prepare(self, progress: Progress) -> None:
        unsupported = rife_unsupported_reason()
        if unsupported:
            raise RuntimeError(unsupported)
        model = get_model("rife-60fps")
        if not model_is_downloaded(model, self.models_dir):
            raise FileNotFoundError("RIFE 60 FPS model is not downloaded yet. Select the 60 FPS profile to download it.")

    def cancel(self) -> None:
        self.cancel_event.set()
        with self._process_lock:
            process = self._process
        if process and process.poll() is None:
            process.terminate()

    def run(self, source: Path, frames_dir: Path, scale: float, progress: Progress,
            preview: Preview | None = None, checkpoint_dir: Path | None = None) -> None:
        self.prepare(lambda *_: None)
        if self.cancel_event.is_set():
            raise ProcessingCancelled("Processing cancelled by user")
        info = probe_video(source)
        input_dir = frames_dir.with_name(frames_dir.name.removesuffix("_frames") + "_rife_input")
        output_dir = frames_dir / "rife_frames"
        shutil.rmtree(input_dir, ignore_errors=True)
        shutil.rmtree(output_dir, ignore_errors=True)
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        live_dir = frames_dir.with_name(frames_dir.name.removesuffix("_frames") + "_live_preview")
        live_dir.mkdir(parents=True, exist_ok=True)

        def run_command(command: list[str], stage: str, on_line=None) -> list[str]:
            proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, bufsize=1)
            with self._process_lock:
                self._process = proc
            if self.cancel_event.is_set() and proc.poll() is None:
                proc.terminate()
            output = deque(maxlen=20)
            assert proc.stdout
            for line in proc.stdout:
                output.append(line.rstrip())
                if on_line:
                    on_line(line.rstrip())
                if self.cancel_event.is_set() and proc.poll() is None:
                    proc.terminate()
            code = proc.wait()
            with self._process_lock:
                self._process = None
            if self.cancel_event.is_set():
                raise ProcessingCancelled("Processing cancelled by user")
            if code:
                detail = "\n".join(output)
                raise RuntimeError(f"RIFE {stage} failed (exit {code}). {detail}")
            return output

        try:
            run_command(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
                         "-map", "0:v:0", "-fps_mode", "passthrough", "-q:v", "2",
                         str(input_dir / "frame%08d.jpg")], "frame decode")
        except Exception:
            shutil.rmtree(input_dir, ignore_errors=True)
            raise
        source_frames = len(list(input_dir.glob("frame*.jpg")))
        if source_frames < 2:
            raise RuntimeError("RIFE needs at least two decoded source frames.")
        output_frames = max(2, round(source_frames * self.output_fps / info.fps))
        progress(2, f"RIFE prepared {source_frames} source frames · target {self.output_fps:.0f} FPS")
        command = [str(self.runtime / ("rife-ncnn-vulkan.exe" if os.name == "nt" else "rife-ncnn-vulkan")),
                   "-i", str(input_dir), "-o", str(output_dir), "-n", str(output_frames),
                   "-m", str(self.runtime / "rife-v4.6"), "-f", "%08d.jpg", "-v"]
        completed: set[int] = set()
        first_preview_sent = False

        def report_interpolation(line: str) -> None:
            nonlocal first_preview_sent
            if " -> " not in line or not line.rstrip().endswith("done"):
                return
            output_name = line.split(" -> ", 1)[1].rsplit(" done", 1)[0].strip()
            generated = Path(output_name)
            try:
                frame_number = int(generated.stem)
            except ValueError:
                return
            completed.add(frame_number)
            if generated.is_file():
                preview_path = live_dir / f"{frame_number - 1:08d}.jpg"
                try:
                    os.link(generated, preview_path)
                except OSError:
                    shutil.copy2(generated, preview_path)
                if preview and frame_number == 1 and not first_preview_sent:
                    first_preview_sent = True
                    preview(generated)
            done_count = len(completed)
            progress(min(99, round(done_count * 100 / output_frames)),
                     f"inference: {done_count}/{output_frames} frames")

        try:
            run_command(command, "interpolation", report_interpolation)
        finally:
            shutil.rmtree(input_dir, ignore_errors=True)
        if len(completed) != output_frames or len(list(output_dir.glob("*.jpg"))) != output_frames:
            raise RuntimeError(f"RIFE produced {len(list(output_dir.glob('*.jpg')))} of {output_frames} output frames.")
        progress(100, f"RIFE interpolation complete · {output_frames} frames at 60 FPS")

class TemporalRestorationBackend(VideoBackend):
    """Future extension point for temporal denoising/restoration."""
    name = "Temporal restoration (planned)"
    def run(self, source: Path, frames_dir: Path, scale: float, progress: Progress,
            preview: Preview | None = None, checkpoint_dir: Path | None = None) -> None:
        raise NotImplementedError("Temporal restoration is planned for a later milestone.")
