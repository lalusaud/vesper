"""Supported video models and their upstream weights/runtime packages."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import platform
import shutil
import tempfile
import threading
import zipfile
from urllib.request import urlopen


@dataclass(frozen=True)
class Weight:
    filename: str
    url: str
    estimated_bytes: int


@dataclass(frozen=True)
class Model:
    key: str
    name: str
    description: str
    weights: tuple[Weight, ...]
    engine: str = "realesrgan"
    minimum_gpu_mib: int = 0
    best_for: str = ""

    @property
    def estimated_bytes(self) -> int:
        return sum(weight.estimated_bytes for weight in self.weights)


MIB = 1024 * 1024
RIFE_ARCHIVES = {
    "darwin": ("https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-macos.zip",
               "4a63a1f3c9c715773c57d2ee51df1b315ed20cd6c63103e45c483ecc4400b595", "rife-ncnn-vulkan"),
    "win32": ("https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-windows.zip",
              "d8e4d772d26cd8006ef0ad0bc82eb191b53c68677d1ae2f42506d74cbbbea606", "rife-ncnn-vulkan.exe"),
    "linux": ("https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/rife-ncnn-vulkan-20221029-ubuntu.zip",
              "1e2c7ee7fa7daa326542d50622f0afedc80cf6f1858bda411d16385ffa5cdf68", "rife-ncnn-vulkan"),
}
MODELS = (
    Model("rife-60fps", "RIFE 60 FPS", "Frame interpolation · keeps source resolution", (
        Weight("rife-ncnn-vulkan.zip", "https://github.com/nihui/rife-ncnn-vulkan/releases/tag/20221029", 416 * MIB),
    ), engine="rife", best_for="Increasing frame rate to 60 FPS while keeping the source resolution; ideal for smoother motion."),
    Model("realesr-general-x4v3", "Real-ESRGAN General x4 v3", "General footage · compact · recommended", (
        Weight("realesr-general-x4v3.pth", "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth", 17 * MIB),
        Weight("realesr-general-wdn-x4v3.pth", "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth", 17 * MIB),
    ), best_for="Everyday live-action footage, faces, and landscapes. A compact, balanced choice for general upscaling."),
    Model("realesr-animevideov3", "Real-ESRGAN AnimeVideo v3", "Animation/video · lightweight", (
        Weight("realesr-animevideov3.pth", "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth", 3 * MIB),
    ), best_for="Anime, cartoons, and other clean animation, especially when speed and a small model matter."),
    Model("RealESRGAN_x4plus", "Real-ESRGAN x4plus", "General restoration · larger model", (
        Weight("RealESRGAN_x4plus.pth", "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth", 67 * MIB),
    ), best_for="Live-action footage needing stronger detail reconstruction than the compact general model."),
    Model("RealESRNet_x4plus", "RealESRNet x4plus", "General restoration · smoother output", (
        Weight("RealESRNet_x4plus.pth", "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth", 67 * MIB),
    ), best_for="A smoother, more conservative restoration when you want less aggressive texture sharpening."),
    Model("RealESRGAN_x4plus_anime_6B", "Real-ESRGAN Anime 6B", "Anime artwork · compact", (
        Weight("RealESRGAN_x4plus_anime_6B.pth", "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth", 18 * MIB),
    ), best_for="Anime artwork and cel-shaded animation."),
    Model("seedvr2-3b-fp8", "SeedVR2 3B FP8", "Diffusion restoration · one-step · recommended", (
        Weight("seedvr2_ema_3b_fp8_e4m3fn.safetensors", "https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/seedvr2_ema_3b_fp8_e4m3fn.safetensors", 3391544696),
        Weight("ema_vae_fp16.safetensors", "https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/ema_vae_fp16.safetensors", 501324814),
    ), engine="seedvr2", minimum_gpu_mib=8 * 1024,
       best_for="General video restoration with a balance of quality, speed, and GPU memory use."),
    Model("seedvr2-3b-fp16", "SeedVR2 3B FP16", "Diffusion restoration · higher precision · slower", (
        Weight("seedvr2_ema_3b_fp16.safetensors", "https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/seedvr2_ema_3b_fp16.safetensors", 6783018808),
        Weight("ema_vae_fp16.safetensors", "https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/ema_vae_fp16.safetensors", 501324814),
    ), engine="seedvr2", minimum_gpu_mib=10 * 1024,
       best_for="General footage where FP16 precision is preferred and additional processing time is acceptable."),
    Model("seedvr2-7b-fp8", "SeedVR2 7B FP8", "Diffusion restoration · flagship quality · slowest", (
        Weight("seedvr2_ema_7b_fp8_e4m3fn_mixed_block35_fp16.safetensors", "https://huggingface.co/AInVFX/SeedVR2_comfyUI/resolve/main/seedvr2_ema_7b_fp8_e4m3fn_mixed_block35_fp16.safetensors", 8466296338),
        Weight("ema_vae_fp16.safetensors", "https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/ema_vae_fp16.safetensors", 501324814),
    ), engine="seedvr2", minimum_gpu_mib=12 * 1024,
       best_for="Complex or heavily degraded footage when the larger 7B restoration model is worth the extra runtime."),
    Model("seedvr2-7b-fp16", "SeedVR2 7B FP16", "Diffusion restoration · maximum fidelity · very slow", (
        Weight("seedvr2_ema_7b_fp16.safetensors", "https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/seedvr2_ema_7b_fp16.safetensors", 16479334424),
        Weight("ema_vae_fp16.safetensors", "https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/ema_vae_fp16.safetensors", 501324814),
    ), engine="seedvr2", minimum_gpu_mib=18 * 1024,
       best_for="High-end restoration when maximum precision is the priority and the GPU has sufficient VRAM."),
)

# Keep downloaded weights in the application's model library. VESPER_DATA_DIR
# relocates it (the packaged desktop app uses the user's Application Support folder).
_DATA_DIR = os.environ.get("VESPER_DATA_DIR")
MODELS_DIR = Path(_DATA_DIR) / "models" if _DATA_DIR else Path(__file__).resolve().parents[2] / "models"
MODEL_SETTINGS_FILE = "library-settings.json"
_model_settings_lock = threading.Lock()


def get_model(key: str) -> Model:
    try:
        return next(model for model in MODELS if model.key == key)
    except StopIteration as exc:
        raise ValueError(f"Unknown AI model: {key}") from exc


def seedvr2_unsupported_reason(model: Model, detected: bool, detail: str, gpu_memory_mib: int) -> str | None:
    """Explain why a SeedVR2 model cannot run on this machine, or None when it can."""
    if model.engine != "seedvr2":
        return None
    if not detected:
        return (f"SeedVR2 requires an NVIDIA CUDA GPU ({detail}). "
                "The Real-ESRGAN models also work on CPU and macOS.")
    if gpu_memory_mib and gpu_memory_mib < model.minimum_gpu_mib:
        required = model.minimum_gpu_mib / 1024
        return (f"SeedVR2 needs at least {required:.0f} GiB of GPU memory "
                f"({gpu_memory_mib // 1024} GiB detected) — {detail}.")
    return None


def model_weight_dir(models_dir: str | Path = MODELS_DIR) -> Path:
    return Path(models_dir).expanduser()


def model_is_downloaded(model: Model, models_dir: str | Path = MODELS_DIR) -> bool:
    if model.engine == "rife":
        runtime = Path(models_dir).expanduser() / "rife-ncnn-vulkan"
        binary = runtime / ("rife-ncnn-vulkan.exe" if os.name == "nt" else "rife-ncnn-vulkan")
        return binary.is_file() and (runtime / "rife-v4.6" / "flownet.param").is_file() and (runtime / "rife-v4.6" / "flownet.bin").is_file()
    directory = model_weight_dir(models_dir)
    return all((directory / weight.filename).is_file() and (directory / weight.filename).stat().st_size > 1024 for weight in model.weights)


def enabled_models(models_dir: str | Path = MODELS_DIR) -> dict[str, bool]:
    """Read model availability preferences; an unset model defaults to enabled."""
    settings_path = model_weight_dir(models_dir) / MODEL_SETTINGS_FILE
    try:
        preferences = json.loads(settings_path.read_text(encoding="utf-8")).get("enabled", {})
    except (OSError, ValueError, AttributeError):
        preferences = {}
    if not isinstance(preferences, dict):
        preferences = {}
    return {model.key: bool(preferences.get(model.key, True)) for model in MODELS}


def set_model_enabled(key: str, enabled: bool, models_dir: str | Path = MODELS_DIR) -> dict[str, bool]:
    model = get_model(key)
    with _model_settings_lock:
        current = enabled_models(models_dir)
        current[model.key] = bool(enabled)
        directory = model_weight_dir(models_dir)
        directory.mkdir(parents=True, exist_ok=True)
        settings_path = directory / MODEL_SETTINGS_FILE
        temporary = settings_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps({"enabled": current}, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(settings_path)
        return current


def model_disk_bytes(model: Model, models_dir: str | Path = MODELS_DIR) -> int:
    directory = model_weight_dir(models_dir)
    if model.engine == "rife":
        runtime = directory / "rife-ncnn-vulkan"
        return sum(path.stat().st_size for path in runtime.rglob("*") if path.is_file()) if runtime.is_dir() else 0
    return sum(path.stat().st_size for weight in model.weights
               if (path := directory / weight.filename).is_file())


def delete_model_download(model: Model | str, models_dir: str | Path = MODELS_DIR) -> int:
    """Remove one model's files without deleting weight files shared with another installed model."""
    model = get_model(model) if isinstance(model, str) else model
    directory = model_weight_dir(models_dir)
    freed = 0
    if model.engine == "rife":
        runtime = directory / "rife-ncnn-vulkan"
        freed = model_disk_bytes(model, directory)
        shutil.rmtree(runtime, ignore_errors=True)
        return freed
    for weight in model.weights:
        path = directory / weight.filename
        shared_installed = any(
            other.key != model.key
            and any(other_weight.filename == weight.filename for other_weight in other.weights)
            and model_is_downloaded(other, directory)
            for other in MODELS
        )
        if not shared_installed and path.is_file():
            freed += path.stat().st_size
            path.unlink(missing_ok=True)
        partial = path.with_suffix(path.suffix + ".download")
        if partial.exists():
            freed += partial.stat().st_size
            partial.unlink(missing_ok=True)
    return freed


def format_size(byte_count: int) -> str:
    if byte_count >= 1024**3:
        return f"{byte_count / 1024**3:.2f} GiB"
    return f"{byte_count / MIB:.0f} MiB"


def download_model(model: Model, models_dir: str | Path = MODELS_DIR, progress=None) -> None:
    """Download official weights atomically into the project's models folder."""
    if model.engine == "rife":
        download_rife_runtime(Path(models_dir).expanduser(), progress)
        return
    directory = model_weight_dir(models_dir)
    directory.mkdir(parents=True, exist_ok=True)
    total = model.estimated_bytes
    completed = sum((directory / w.filename).stat().st_size for w in model.weights if (directory / w.filename).is_file())
    for weight in model.weights:
        target = directory / weight.filename
        if target.is_file() and target.stat().st_size > 1024:
            continue
        temp = target.with_suffix(target.suffix + ".download")
        try:
            with urlopen(weight.url, timeout=30) as response, temp.open("wb") as out:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    completed += len(chunk)
                    if progress:
                        progress(min(99, int(completed * 100 / max(total, 1))), f"Downloading {model.name} · {format_size(completed)}")
            if temp.stat().st_size <= 1024:
                raise RuntimeError(f"Downloaded weight appears incomplete: {weight.filename}")
            temp.replace(target)
        except Exception:
            temp.unlink(missing_ok=True)
            raise
    if not model_is_downloaded(model, directory):
        raise RuntimeError(f"Model download did not complete: {model.name}")


def rife_unsupported_reason() -> str | None:
    """Return a platform-specific explanation if no official bundled RIFE runtime exists."""
    sys_platform = sys_platform_key()
    if sys_platform not in RIFE_ARCHIVES:
        return "RIFE's bundled engine currently supports macOS, Windows, and x86-64 Linux."
    if sys_platform == "linux" and platform.machine().lower() not in {"x86_64", "amd64"}:
        return "RIFE's bundled engine currently supports x86-64 Linux; this build does not include Linux ARM64."
    if sys_platform == "windows" and platform.machine().lower() not in {"x86_64", "amd64"}:
        return "RIFE's bundled engine currently supports Windows x86-64."
    return None


def download_rife_runtime(models_dir: Path = MODELS_DIR, progress=None) -> None:
    """Install the official portable RIFE v4.6 runtime, verifying its pinned archive."""
    unsupported = rife_unsupported_reason()
    if unsupported:
        raise RuntimeError(unsupported)
    url, expected_hash, binary_name = RIFE_ARCHIVES[sys_platform_key()]
    models_dir.mkdir(parents=True, exist_ok=True)
    archive_fd, archive_name = tempfile.mkstemp(prefix="rife-", suffix=".zip", dir=models_dir)
    os.close(archive_fd)
    archive = Path(archive_name)
    stage = models_dir / ".rife-ncnn-vulkan.installing"
    try:
        digest = hashlib.sha256()
        received = 0
        with urlopen(url, timeout=60) as response, archive.open("wb") as output:
            total = int(response.headers.get("Content-Length", 416 * MIB))
            while True:
                chunk = response.read(MIB)
                if not chunk:
                    break
                output.write(chunk)
                digest.update(chunk)
                received += len(chunk)
                if progress:
                    progress(min(95, int(received * 95 / max(total, 1))),
                             f"Downloading {model_display_name()} · {format_size(received)}")
        if digest.hexdigest() != expected_hash:
            raise RuntimeError("The downloaded RIFE package failed its SHA-256 integrity check.")
        shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir()
        with zipfile.ZipFile(archive) as package:
            names = package.namelist()
            binary_member = next((name for name in names if Path(name).name == binary_name), None)
            model_members = [name for name in names if "/rife-v4.6/" in f"/{name}" and not name.endswith("/")]
            license_member = next((name for name in names if Path(name).name.lower().startswith("license")), None)
            support_members = [name for name in names if Path(name).suffix.lower() == ".dll"] if os.name == "nt" else []
            if not binary_member or not any(name.endswith("/rife-v4.6/flownet.param") for name in model_members) or not any(name.endswith("/rife-v4.6/flownet.bin") for name in model_members):
                raise RuntimeError("The official RIFE archive is missing its executable or v4.6 model files.")
            for member in [binary_member, *model_members, *support_members, *([license_member] if license_member else [])]:
                info = package.getinfo(member)
                relative = Path(info.filename)
                if relative.is_absolute() or ".." in relative.parts:
                    raise RuntimeError("The RIFE archive contains an invalid file path.")
                target = stage / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with package.open(info) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
        binary_path = next(stage.rglob(binary_name))
        model_dir = next(stage.rglob("rife-v4.6"))
        install = models_dir / "rife-ncnn-vulkan"
        final_stage = models_dir / ".rife-ncnn-vulkan.ready"
        if install.exists():
            shutil.rmtree(install)
        # Normalize the layout expected by the backend and preserve the upstream license.
        shutil.rmtree(final_stage, ignore_errors=True)
        final_stage.mkdir()
        shutil.copy2(binary_path, final_stage / binary_name)
        shutil.copytree(model_dir, final_stage / "rife-v4.6", dirs_exist_ok=True)
        if os.name == "nt":
            for support_file in stage.rglob("*.dll"):
                if support_file.name.lower() != "vulkan-1.dll":
                    shutil.copy2(support_file, final_stage / support_file.name)
        for notice in stage.rglob("*"):
            if notice.is_file() and notice.name.lower().startswith("license"):
                shutil.copy2(notice, final_stage / notice.name)
                break
        if os.name != "nt":
            (final_stage / binary_name).chmod(0o755)
        final_stage.replace(install)
        if progress:
            progress(100, "RIFE 60 FPS model ready")
    finally:
        archive.unlink(missing_ok=True)
        shutil.rmtree(stage, ignore_errors=True)


def sys_platform_key() -> str:
    return {"Darwin": "darwin", "Windows": "win32", "Linux": "linux"}.get(platform.system(), "unknown")


def model_display_name() -> str:
    return "RIFE 60 FPS model"


def expose_weights_to_upstream(repo: str | Path, model: Model, models_dir: str | Path = MODELS_DIR) -> None:
    """Link centrally stored weights where the upstream inference script expects them."""
    source_dir = model_weight_dir(models_dir)
    target_dir = Path(repo).expanduser() / "weights"
    target_dir.mkdir(parents=True, exist_ok=True)
    for weight in model.weights:
        source = source_dir / weight.filename
        target = target_dir / weight.filename
        if not source.is_file():
            raise FileNotFoundError(f"Model weight is missing: {source}")
        if target.is_symlink() and target.resolve() == source.resolve():
            continue
        if target.exists() or target.is_symlink():
            target.unlink()
        try:
            target.symlink_to(source)
        except OSError:
            # Some filesystems disallow symlinks; retain one canonical download and copy only as fallback.
            from shutil import copy2
            copy2(source, target)

