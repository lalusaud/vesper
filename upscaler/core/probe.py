"""FFprobe helpers and system compatibility checks."""
from __future__ import annotations
import json, platform, shutil, subprocess
from dataclasses import dataclass
from pathlib import Path

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    duration: float
    has_audio: bool


@dataclass(frozen=True)
class ImageInfo:
    width: int
    height: int


def _display_dimensions(stream: dict, fmt: dict | None = None) -> tuple[int, int]:
    """Return width/height after applying 90°/270° rotation metadata, matching the
    frames FFmpeg produces when it auto-rotates during decode (phone videos are
    often stored landscape with a rotation tag)."""
    width, height = int(stream["width"]), int(stream["height"])
    rotation = 0
    for side in stream.get("side_data_list") or []:
        value = side.get("rotation")
        if value is not None:
            try:
                rotation = int(float(value))
            except (TypeError, ValueError):
                rotation = 0
            break
    if not rotation:
        for tags in (stream.get("tags") or {}, (fmt or {}).get("tags") or {}):
            value = tags.get("rotate")
            if value:
                try:
                    rotation = int(float(value))
                except (TypeError, ValueError):
                    rotation = 0
                break
    if abs(rotation) % 360 in {90, 270}:
        width, height = height, width
    return width, height


def probe_video(path: str | Path, ffprobe: str = "ffprobe") -> VideoInfo:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Video not found: {p}")
    cmd = [ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(p)]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "ffprobe failed")
    data = json.loads(result.stdout)
    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    if not video:
        raise ValueError("Input has no video stream")
    rate = video.get("avg_frame_rate", "0/1")
    a, _, b = rate.partition("/")
    try:
        numerator = float(a)
        denominator = float(b) if b else 1.0
    except ValueError:
        numerator, denominator = 0.0, 1.0
    fps = numerator / denominator if denominator else 0.0
    duration = float(video.get("duration") or data.get("format", {}).get("duration") or 0)
    width, height = _display_dimensions(video, data.get("format"))
    return VideoInfo(width, height, fps, duration,
                     any(s.get("codec_type") == "audio" for s in data.get("streams", [])))


def probe_image(path: str | Path, ffprobe: str = "ffprobe") -> ImageInfo:
    """Read still-image dimensions with FFprobe, which handles PNG/JPEG/WEBP/BMP/TIFF."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Image not found: {p}")
    if p.suffix.lower() not in IMAGE_EXTENSIONS:
        supported = ", ".join(sorted(ext.lstrip(".").upper() for ext in IMAGE_EXTENSIONS))
        raise ValueError(f"Unsupported image format '{p.suffix}'. Supported formats: {supported}.")
    cmd = [ffprobe, "-v", "error", "-show_streams", "-of", "json", str(p)]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "ffprobe failed")
    data = json.loads(result.stdout)
    stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    if not stream:
        raise ValueError("Input has no image stream")
    width, height = int(stream["width"]), int(stream["height"])
    if width <= 0 or height <= 0:
        raise ValueError("Could not determine image dimensions")
    return ImageInfo(width, height)


def check_compatibility() -> list[tuple[str, bool, str]]:
    system = platform.system()
    supported_os = system in {"Linux", "Darwin", "Windows"}
    ffmpeg = shutil.which("ffmpeg") is not None
    ffprobe = shutil.which("ffprobe") is not None
    nvidia = shutil.which("nvidia-smi") is not None
    gpu_ok = False
    gpu_detail = "nvidia-smi not found"
    if nvidia:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
        gpu_ok = r.returncode == 0 and bool(r.stdout.strip())
        gpu_detail = r.stdout.strip().splitlines()[0] if gpu_ok else "NVIDIA driver not responding"
    return [("Supported desktop OS", supported_os, platform.platform()),
            ("FFmpeg", ffmpeg, shutil.which("ffmpeg") or "Install ffmpeg"),
            ("FFprobe", ffprobe, shutil.which("ffprobe") or "Install ffmpeg"),
            ("NVIDIA GPU driver (optional on macOS)", gpu_ok or system == "Darwin", gpu_detail if system != "Darwin" else "Not available on macOS; PyTorch may use CPU or Apple MPS")]
