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
from .profiles import OUTPUT_PROFILES, profile_output_size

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

    def _mux(self, input_args: list[str], video_codec_args: list[str], source: Path,
             partial_output: Path, cancel_event: Event | None) -> None:
        """Encode/mux the enhanced video, falling back from audio stream copy to AAC
        when the source audio codec is not compatible with the MP4 container."""
        audio_variants = (["-c:a", "copy"], ["-c:a", "aac", "-b:a", "192k"])
        last_error = ""
        for index, audio_args in enumerate(audio_variants):
            command = [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", *input_args,
                       "-i", str(source), "-map", "0:v:0", "-map", "1:a?",
                       *video_codec_args, *audio_args, "-shortest", "-movflags", "+faststart",
                       str(partial_output)]
            result = _run_mux(command, cancel_event)
            if cancel_event and cancel_event.is_set():
                raise ProcessingCancelled("Processing cancelled by user")
            if not result.returncode:
                return
            partial_output.unlink(missing_ok=True)
            attempted = "audio stream copy" if index == 0 else "audio AAC re-encode"
            last_error = f"Attempted {attempted}: " + (result.stderr or result.stdout)[-2000:]
        raise RuntimeError("FFmpeg audio mux failed: " + last_error)

    def process(self, source: Path, output: Path, profile: str, progress: Progress,
                preview: Preview | None = None, cancel_event: Event | None = None) -> Path:
        if cancel_event and cancel_event.is_set(): raise ProcessingCancelled("Processing cancelled by user")
        if profile not in OUTPUT_PROFILES:
            raise ValueError(f"Scale/profile must be one of: {', '.join(OUTPUT_PROFILES)}")
        info = probe_video(source, self.ffprobe)
        if info.fps <= 0: raise ValueError("Could not determine input frame rate")
        output_width, output_height, scale = profile_output_size(info.width, info.height, profile)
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
            "profile": profile,
            "scale": scale,
            "output_width": output_width,
            "output_height": output_height,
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
                backend_info = probe_video(backend_video, self.ffprobe)
                if (backend_info.width, backend_info.height) == (output_width, output_height):
                    video_args = ["-c:v", "copy"]
                else:
                    video_args = ["-vf", f"scale={output_width}:{output_height}:flags=lanczos",
                                  "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"]
                self._mux(["-i", str(backend_video)], video_args, source, partial_output, cancel_event)
                os.replace(partial_output, output)
                progress(100, "Export complete")
                completed = True
                return output
            # Some backends emit image sequences. Clean any stale normalization folder from a
            # previous run first so its files are never picked up or double-counted by the globs.
            normalized = work / "normalized"
            shutil.rmtree(normalized, ignore_errors=True)
            frames = sorted(work.glob("**/*upscaled*.png")) + sorted(work.glob("**/*upscaled*.jpg"))
            if not frames:
                # Accept backends that emit plain numbered frames.
                frames = sorted(work.glob("**/*.png")) + sorted(work.glob("**/*.jpg"))
            if not frames: raise RuntimeError("Backend completed without producing frames")
            # Ensure the fallback numbering is contiguous across mixed extensions.
            frames = sorted(set(frames), key=lambda frame: frame.name)
            normalized.mkdir()
            for idx, frame in enumerate(frames):
                if cancel_event and cancel_event.is_set(): raise ProcessingCancelled("Processing cancelled by user")
                shutil.copy2(frame, normalized / f"frame{idx:08d}{frame.suffix.lower()}")
            ext = frames[0].suffix.lower()
            output_fps = getattr(self.backend, "output_fps", info.fps)
            self._mux(["-framerate", f"{output_fps:.8f}", "-start_number", "0", "-i", str(normalized / f"frame%08d{ext}")],
                      ["-vf", f"scale={output_width}:{output_height}:flags=lanczos",
                       "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p"],
                      source, partial_output, cancel_event)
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
