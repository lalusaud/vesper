"""Output profiles define target video dimensions or frame rate."""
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
        OutputProfile("60fps", "60 FPS", 0, 0),
    )
}


def profile_output_size(width: int, height: int, profile_key: str) -> tuple[int, int, float]:
    """Return even output dimensions fitted inside the selected profile and model scale.

    Portrait sources are fitted inside the profile with its dimensions swapped, so
    vertical content uses the full profile budget (Full HD means 1080×1920 for a
    vertical source) instead of being letterboxed into a landscape box.
    The 60 FPS profile is frame interpolation, so it retains the source dimensions.
    """
    if profile_key not in OUTPUT_PROFILES:
        names = ", ".join(OUTPUT_PROFILES)
        raise ValueError(f"Scale/profile must be one of: {names}")
    if width <= 0 or height <= 0:
        raise ValueError("Video dimensions must be positive")
    profile = OUTPUT_PROFILES[profile_key]
    if profile_key == "60fps":
        return max(2, width // 2 * 2), max(2, height // 2 * 2), 1.0
    profile_width, profile_height = profile.width, profile.height
    if height > width:
        profile_width, profile_height = profile_height, profile_width
    scale = min(profile_width / width, profile_height / height)

    def even_dimension(value: float) -> int:
        return max(2, int(value) // 2 * 2)

    return even_dimension(width * scale), even_dimension(height * scale), scale
