"""Image pipeline: upscale a still image and fit it to the selected output profile."""
from __future__ import annotations
import os
import shutil
import subprocess
from pathlib import Path
from threading import Event

from .backends import Progress
from .cancellation import ProcessingCancelled
from .probe import probe_image
from .profiles import OUTPUT_PROFILES, profile_output_size

# Large photos are upscaled in tiles to bound GPU memory; smaller images run whole.
IMAGE_TILE_THRESHOLD = 2048
IMAGE_TILE_SIZE = 512


class ImagePipeline:
    def __init__(self, backend, ffmpeg: str = "ffmpeg"):
        self.backend, self.ffmpeg = backend, ffmpeg

    def process(self, source: Path, output: Path, profile: str, progress: Progress,
                cancel_event: Event | None = None) -> Path:
        if cancel_event and cancel_event.is_set():
            raise ProcessingCancelled("Processing cancelled by user")
        if profile not in OUTPUT_PROFILES or profile == "60fps":
            raise ValueError("Image upscaling supports the HD, Full HD, and 4K profiles.")
        info = probe_image(source)
        output_width, output_height, scale = profile_output_size(info.width, info.height, profile)
        output.parent.mkdir(parents=True, exist_ok=True)
        work = output.parent / f".{output.stem}_image_work"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        partial_output = output.parent / f".{output.stem}.partial.png"
        partial_output.unlink(missing_ok=True)
        try:
            tile = IMAGE_TILE_SIZE if max(info.width, info.height) > IMAGE_TILE_THRESHOLD else 0
            progress(5, f"Upscaling {info.width} × {info.height} image" +
                        (f" in {IMAGE_TILE_SIZE}px tiles" if tile else ""))
            upscaled = self.backend.run(source, work, scale, progress, tile=tile)
            if cancel_event and cancel_event.is_set():
                raise ProcessingCancelled("Processing cancelled by user")
            result_info = probe_image(upscaled)
            if (result_info.width, result_info.height) == (output_width, output_height):
                os.replace(upscaled, output)
            else:
                progress(90, f"Fitting output to {output_width} × {output_height}")
                command = [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(upscaled),
                           "-vf", f"scale={output_width}:{output_height}:flags=lanczos", str(partial_output)]
                result = subprocess.run(command, capture_output=True, text=True, check=False)
                if cancel_event and cancel_event.is_set():
                    raise ProcessingCancelled("Processing cancelled by user")
                if result.returncode or not partial_output.is_file():
                    raise RuntimeError("FFmpeg image export failed: " + (result.stderr or result.stdout)[-2000:])
                os.replace(partial_output, output)
            progress(100, "Upscale complete")
            return output
        except ProcessingCancelled:
            partial_output.unlink(missing_ok=True)
            raise
        except Exception:
            partial_output.unlink(missing_ok=True)
            raise
        finally:
            shutil.rmtree(work, ignore_errors=True)