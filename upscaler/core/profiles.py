"""Output profiles define maximum UHD/HD canvas sizes while preserving source aspect ratio."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OutputProfile:
    key: str
    name: str
    width: int
    height: int


OUTPUT_PROFILES = {
    profile.key: profile
    for profile in (
        OutputProfile("hd", "HD", 1280, 720),
        OutputProfile("full_hd", "Full HD", 1920, 1080),
        OutputProfile("4k", "4K", 3840, 2160),
    )
}


def profile_output_size(width: int, height: int, profile_key: str) -> tuple[int, int, float]:
    """Return even output dimensions fitted inside the selected profile and the model scale."""
    if profile_key not in OUTPUT_PROFILES:
        names = ", ".join(OUTPUT_PROFILES)
        raise ValueError(f"Scale/profile must be one of: {names}")
    if width <= 0 or height <= 0:
        raise ValueError("Video dimensions must be positive")
    profile = OUTPUT_PROFILES[profile_key]
    scale = min(profile.width / width, profile.height / height)

    def even_dimension(value: float) -> int:
        return max(2, int(value) // 2 * 2)

    return even_dimension(width * scale), even_dimension(height * scale), scale
