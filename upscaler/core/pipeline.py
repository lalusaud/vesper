"""Video pipeline: run AI backend and mux enhanced frames with source audio."""
from __future__ import annotations
import json
import os
import shutil, subprocess
from pathlib import Path
from threading import Event
from .probe import probe_video
from .backends import VideoBackend, Progress, Preview, CHECKPOINT_CHUNK_FRAMES
from .cancellation import ProcessingCancelled

def _run_mux(command: list[str], cancel_event: Event | None) -> subprocess.CompletedProcess:
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    while True:
        try:
            stdout, stderr = process.communicate(timeout=0.2)
            break
        except subprocess.TimeoutExpired:
            if cancel_event and cancel_event.is_set():
                process.terminate()
                try:
                    stdout, stderr = process.communicate(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    stdout, stderr = process.communicate()
                raise ProcessingCancelled("Processing cancelled by user")
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)

class VideoPipeline:
    def __init__(self, backend: VideoBackend, ffmpeg: str = "ffmpeg", ffprobe: str = "ffprobe"):
        self.backend, self.ffmpeg, self.ffprobe = backend, ffmpeg, ffprobe
    def process(self, source: Path, output: Path, scale: int, progress: Progress,
                preview: Preview | None = None, cancel_event: Event | None = None) -> Path:
        if cancel_event and cancel_event.is_set(): raise ProcessingCancelled("Processing cancelled by user")
        if scale not in (2, 4): raise ValueError("Scale must be 2× or 4×")
        info = probe_video(source, self.ffprobe)
        if info.fps <= 0: raise ValueError("Could not determine input frame rate")
        output.parent.mkdir(parents=True, exist_ok=True)
        work = output.parent / f".{output.stem}_frames"
        checkpoint_dir = work / "chunks"
        manifest_path = work / "job.json"
        partial_output = output.parent / f".{output.stem}.partial.mp4"
        source_stat = source.stat()
        job_manifest = {
            "version": 1,
            "source": str(source.resolve()),
            "source_size": source_stat.st_size,
            "source_mtime_ns": source_stat.st_mtime_ns,
            "output": str(output.resolve()),
            "backend": type(self.backend).__qualname__,
            "model": getattr(self.backend, "model_name", None),
            "scale": scale,
            "width": info.width,
            "height": info.height,
            "fps": info.fps,
            "chunk_frames": CHECKPOINT_CHUNK_FRAMES,
        }
        if work.exists():
            try:
                previous = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                previous = None
            if previous != job_manifest:
                shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True, exist_ok=True)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        manifest_tmp = work / "job.json.tmp"
        manifest_tmp.write_text(json.dumps(job_manifest, sort_keys=True, indent=2), encoding="utf-8")
        os.replace(manifest_tmp, manifest_path)
        partial_output.unlink(missing_ok=True)
        completed = False
        try:
            self.backend.run(source, work, scale, lambda p, s: progress(round(p * .85), s),
                             preview=preview, checkpoint_dir=checkpoint_dir)
            if cancel_event and cancel_event.is_set(): raise ProcessingCancelled("Processing cancelled by user")
            # Real-ESRGAN video inference writes an MP4 directly; consume that movie when present.
            backend_video = next(iter(sorted(work.glob("*.mp4"))), None)
            if backend_video:
                mux = [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(backend_video), "-i", str(source),
                       "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", "-c:a", "copy",
                       "-shortest", "-movflags", "+faststart", str(partial_output)]
                r = _run_mux(mux, cancel_event)
                if r.returncode: raise RuntimeError("FFmpeg audio mux failed: " + r.stderr[-2000:])
                if cancel_event and cancel_event.is_set(): raise ProcessingCancelled("Processing cancelled by user")
                os.replace(partial_output, output)
                progress(100, "Export complete")
                completed = True
                return output
            frames = sorted(work.glob("**/*upscaled*.png")) + sorted(work.glob("**/*upscaled*.jpg"))
            if not frames:
                # Accept backends that emit plain numbered frames.
                frames = sorted(work.glob("**/*.png")) + sorted(work.glob("**/*.jpg"))
            if not frames: raise RuntimeError("Backend completed without producing frames")
            # Some backends emit image sequences. Ensure their numbering is contiguous.
            normalized = work / "normalized"
            normalized.mkdir()
            for idx, frame in enumerate(frames):
                if cancel_event and cancel_event.is_set(): raise ProcessingCancelled("Processing cancelled by user")
                shutil.copy2(frame, normalized / f"frame{idx:08d}{frame.suffix.lower()}")
            ext = frames[0].suffix.lower()
            mux = [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-framerate", f"{info.fps:.8f}", "-i", str(normalized / f"frame%08d{ext}"),
                   "-i", str(source), "-map", "0:v:0", "-map", "1:a?", "-c:v", "libx264", "-preset", "medium",
                   "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "copy", "-shortest", "-movflags", "+faststart", str(partial_output)]
            r = _run_mux(mux, cancel_event)
            if r.returncode: raise RuntimeError("FFmpeg encode/mux failed: " + r.stderr[-2000:])
            if cancel_event and cancel_event.is_set(): raise ProcessingCancelled("Processing cancelled by user")
            os.replace(partial_output, output)
            progress(100, "Export complete")
            completed = True
            return output
        except ProcessingCancelled:
            partial_output.unlink(missing_ok=True)
            shutil.rmtree(work, ignore_errors=True)
            raise
        except Exception:
            partial_output.unlink(missing_ok=True)
            raise
        finally:
            if completed:
                shutil.rmtree(work, ignore_errors=True)
