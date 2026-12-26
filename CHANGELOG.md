# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-26

### Added

- **Image upscaling.** A new **Image** mode (Video | Image toggle in the top bar) imports and upscales still images — PNG, JPEG, WEBP, BMP, and TIFF — with the Real-ESRGAN models and exports lossless PNG. Large photos (long edge over 2048 px) are upscaled in 512 px tiles to bound GPU memory. Images share the video engine, runtime, and model library; only the Real-ESRGAN models are offered (RIFE and SeedVR2 are video-only) and the 60 FPS profile is video-only.
  - New `upscaler/core/image_pipeline.py` (`ImagePipeline`), `RealESRGANImageBackend`, and `probe_image()`.
  - Engine setup now also generates a cross-platform image inference runner (CUDA → MPS → CPU, half precision only on CUDA, fatal exits on read/inference/save failures).
  - Desktop and browser shells gained image open/save dialogs, an **Import Image…** menu item (⌘I / Ctrl+I), and `chooseImage` / `chooseImageOutput` bridge methods.
  - Image results use the same before/after wipe comparison as video, with a **Download enhanced image** export.
- **Orientation-aware output profiles.** Portrait sources are now fitted inside the selected profile with its dimensions swapped, so vertical content uses the full profile budget — Full HD means 1080×1920 for a vertical source instead of letterboxing into a landscape box. The output-dimensions preview and the Profiles labels/tooltips reflect the rotated bounds.
- **Rotation metadata is honored.** `probe_video()` now applies 90°/270° rotation (both the modern display-matrix side data and the legacy `rotate` tag), matching the frames FFmpeg auto-rotates during decode, so phone videos stored landscape but tagged portrait are detected as portrait.

### Changed

- README: expanded the licensing table (what each upstream component downloads and under which license) and added a contributing section.

### Fixed

- Rotated sources (e.g. phone videos stored landscape with a rotation tag) previously had output dimensions computed from the stored orientation, which could squash the result. Probing now reports display orientation, so the profile fit matches the decoded frames.

[Unreleased]: https://github.com/lalusaud/vesper/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/lalusaud/vesper/compare/v0.2.0...v0.3.0