"""Supported Real-ESRGAN video models and their upstream weight files."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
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

    @property
    def estimated_bytes(self) -> int:
        return sum(weight.estimated_bytes for weight in self.weights)


MIB = 1024 * 1024
MODELS = (
    Model("realesr-general-x4v3", "Real-ESRGAN General x4 v3", "General footage · compact · recommended", (
        Weight("realesr-general-x4v3.pth", "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth", 17 * MIB),
        Weight("realesr-general-wdn-x4v3.pth", "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth", 17 * MIB),
    )),
    Model("realesr-animevideov3", "Real-ESRGAN AnimeVideo v3", "Animation/video · lightweight", (
        Weight("realesr-animevideov3.pth", "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth", 3 * MIB),
    )),
    Model("RealESRGAN_x4plus", "Real-ESRGAN x4plus", "General restoration · larger model", (
        Weight("RealESRGAN_x4plus.pth", "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth", 67 * MIB),
    )),
    Model("RealESRNet_x4plus", "RealESRNet x4plus", "General restoration · smoother output", (
        Weight("RealESRNet_x4plus.pth", "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth", 67 * MIB),
    )),
    Model("RealESRGAN_x4plus_anime_6B", "Real-ESRGAN Anime 6B", "Anime artwork · compact", (
        Weight("RealESRGAN_x4plus_anime_6B.pth", "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth", 18 * MIB),
    )),
)

# Keep downloaded weights in the application's project-local model library.
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def get_model(key: str) -> Model:
    try:
        return next(model for model in MODELS if model.key == key)
    except StopIteration as exc:
        raise ValueError(f"Unknown Real-ESRGAN model: {key}") from exc


def model_weight_dir(models_dir: str | Path = MODELS_DIR) -> Path:
    return Path(models_dir).expanduser()


def model_is_downloaded(model: Model, models_dir: str | Path = MODELS_DIR) -> bool:
    directory = model_weight_dir(models_dir)
    return all((directory / weight.filename).is_file() and (directory / weight.filename).stat().st_size > 1024 for weight in model.weights)


def format_size(byte_count: int) -> str:
    if byte_count >= 1024**3:
        return f"{byte_count / 1024**3:.2f} GiB"
    return f"{byte_count / MIB:.0f} MiB"


def download_model(model: Model, models_dir: str | Path = MODELS_DIR, progress=None) -> None:
    """Download official weights atomically into the project's models folder."""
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

