# Vesper

A local-first desktop MVP for Windows, macOS, and Linux that upscales both video and still images. The primary desktop shell is Electron + React; a small Python service coordinates FFmpeg, Real-ESRGAN, and SeedVR2 processing. A PySide6 interface remains available as a fallback. This is an early vertical slice, not a Topaz Video AI replacement. The default general-scenes Real-ESRGAN model is a compact general-purpose option; upstream model documentation should be reviewed for quality and performance tradeoffs.

## Download

**macOS (Apple Silicon):** grab the `Vesper-<version>-arm64.dmg` asset from the [latest release](https://github.com/lalusaud/vesper/releases/latest), open it, and drag Vesper into Applications. The disk image is self-contained — a portable Python runtime and FFmpeg/FFprobe ship inside the app, so a clean Mac needs no Python, FFmpeg, or Node installation. The build is unsigned for now: on first launch, right-click the app and choose **Open** to clear the Gatekeeper prompt. Engine and model downloads then land in `~/Library/Application Support`.

Windows and Linux installers are not published yet — use the setup guides below to run from source.

## Screenshots

| Main workspace | Editor with video |
|---|---|
| ![Main workspace](docs/images/vesper-main.png) | ![Editor with video](docs/images/vesper-editor.png) |

| Model library | Settings |
|---|---|
| ![Model library](docs/images/vesper-models.png) | ![Settings](docs/images/vesper-settings.png) |

## Features

- Import common video formats, inspect dimensions, frame rate, duration, and audio presence.
- Upscale still images (PNG, JPEG, WEBP, BMP, TIFF) with the Real-ESRGAN models. Switch the workspace to **Image** mode, pick an HD, Full HD, or 4K profile, and export a lossless PNG; large photos are upscaled in tiles to bound GPU memory.
- HD (1280×720), Full HD (1920×1080), and 4K (3840×2160) output profiles, fitted to each source's aspect ratio and orientation — vertical sources use the profile rotated (Full HD means 1080×1920), and rotation metadata is honored. Plus a 60 FPS RIFE interpolation profile that preserves source dimensions.
- Real-ESRGAN video inference, scaled to fit the selected output profile.
- SeedVR2 diffusion restoration (ByteDance's one-step video restoration, via the Apache-2.0 SeedVR2-CLI wrapper) as an alternative engine: offered only when an NVIDIA CUDA GPU is detected and offered with per-model GPU-memory requirements. SeedVR2 is far slower per frame than Real-ESRGAN but often restores fine detail in one step.
- Selectable official video models with downloaded/not-downloaded status and a size confirmation before fetching weights.
- Progress reporting and MP4/H.264 export with source audio stream copied when present.
- Before/after video playback with a seekable timeline; completed frames are marked in green and seeking into that range loads the corresponding enhanced preview frame. The full enhanced video compares in sync after export.
- RIFE v4.6 frame interpolation to 60 FPS through the portable ncnn Vulkan engine; the UI selects RIFE and downloads its verified platform package automatically when 60 FPS is selected.
- Local processing; source media is not uploaded.

## Browser mode (same computer)

To use the app in a regular browser, create the project environment once if you have not already, then run:

```bash
npm run web
```

Open `http://127.0.0.1:5174`. Browser mode uses the browser's video or image picker, uploads the selected file to a local project folder, runs inference on this computer, and offers the finished export as a browser download. Browser exports are stored in the ignored `web-data/outputs/` folder. Desktop exports default to the source video's folder. Uploaded files are deleted after 72 hours by default; set `VESPER_UPLOAD_TTL_HOURS` (0 disables deletion) to change retention. The browser API listens only on loopback; it is not exposed to other devices.

## Docker on Linux servers and DGX Spark

Docker Compose runs the browser UI, local API, FFmpeg, and AI runtime together. Use one profile at a time; the UI port is published on host loopback only. Uploaded videos, completed exports, downloaded models, and the Real-ESRGAN environment persist in `web-data/`, `models/`, and `engine/` beside the Compose file.

On a regular Linux machine without a GPU, build and run the CPU profile:

```bash
docker compose --profile cpu up --build -d
```

On an NVIDIA Linux server such as the RTX 3060 Ti target, install Docker Compose and NVIDIA Container Toolkit, then use the GPU profile:

```bash
docker compose --profile nvidia up --build -d
```

The NVIDIA profile passes the host GPU into the container. On first processing, Vesper installs CUDA PyTorch and Real-ESRGAN dependencies into the persistent project-local engine environment.

On DGX Spark, start the default slim Spark profile:

```bash
docker compose --profile spark up --build -d
```

The slim Spark profile uses a compact Node.js base image, so the image itself stays small. On first processing it installs CUDA PyTorch aarch64 wheels into the project-local engine environment (several GB, one time) together with the Real-ESRGAN dependencies and the selected model. GB10 (compute capability 12.1) runs the sm_120/PTX kernels shipped in those wheels through Blackwell forward compatibility, and the first run may JIT-compile a few kernels briefly.

If you prefer NVIDIA's preinstalled PyTorch stack instead:

```bash
docker login nvcr.io
# Username: $oauthtoken; password: your NGC API key
docker compose --profile spark-ngc up --build -d
```

The `spark-ngc` profile uses NVIDIA's `nvcr.io/nvidia/pytorch:25.11-py3` image (~19 GB), including its ARM64-compatible CUDA/PyTorch stack. Set `VESPER_SPARK_IMAGE` in the environment to choose another compatible image tag. Both Spark paths still download the Real-ESRGAN source and selected model on first run.


Open `http://127.0.0.1:5174` on the server itself. To access a remote server from your Mac, keep the SSH tunnel open in a terminal:

```bash
ssh -N -L 5174:127.0.0.1:5174 <user>@<server-address>
```

Then open `http://127.0.0.1:5174` on the Mac. Only the browser UI port is published, and it is bound to loopback on the server. The API remains inside the container, and each container reports its status through a Docker healthcheck on `/api/health`. Stop a profile with `docker compose --profile <cpu|nvidia|spark|spark-ngc> down`; persistent data folders are left in place. Do not run multiple profiles at once because they share the same host port.

The container definitions provide a reproducible deployment path, but actual DGX Spark throughput and every upstream Python dependency combination still need validation on Spark hardware. Do not expose port 5174 directly to an untrusted network; use SSH tunneling, a Tailscale network, or a separately secured reverse proxy.

### Access from other devices over Tailscale

If the server runs Tailscale, a `.env` file beside the Compose file can publish the UI on the tailnet interface and tell the API to accept that origin:

```bash
# In the project .env file (git-ignored)
VESPER_UI_BIND=<server-tailscale-name-or-ip>
VESPER_EXTRA_ORIGINS=http://<server-tailscale-name-or-ip>:5174
```

`VESPER_UI_BIND` accepts a specific address (the server's own Tailscale IP keeps the rest of the network safe) or `0.0.0.0` to bind every interface. Set `VESPER_EXTRA_ORIGINS` to a comma-separated list matching the URL you will actually open, for example both the MagicDNS name and the numeric IP. Then recreate the container:

```bash
docker compose --profile spark up -d
```

Open `http://<server-tailscale-name-or-ip>:5174` from any device in your tailnet. Names resolve through the tailnet's MagicDNS. The app has no login, so every tailnet member can use it (tailnet-ACL-restrict this if needed). The API port itself is never published; remote browser traffic still reaches the API through the container-internal proxy on loopback only.


Real-ESRGAN processing checkpoints every 120 frames (about four seconds at 30 fps). If the app or browser service stops unexpectedly, restart it and start the same source, model, profile, and output path again to reuse completed chunks. The browser remembers the pending output path; in the desktop app, keep the same export path to resume. Manually cancelling a job removes its checkpoints.

Stop the command with Ctrl+C when finished. Use `npm run dev` to launch the native desktop app.

## Ubuntu desktop setup

Native desktop target: Ubuntu 22.04/24.04 x86_64 with NVIDIA RTX 3060 Ti. For a Linux server or DGX Spark deployment, use the Docker Compose instructions above.

Install FFmpeg, Python 3.10–3.12, and Node.js 22 or newer:

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip ffmpeg
cd /path/to/vesper
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
npm install
npm run dev
```

On first processing, the app automatically downloads the Real-ESRGAN source and creates an isolated Python environment under the project's `engine/` folder, installs PyTorch and upstream dependencies, downloads the selected model into `models/`, then starts the export. Setup and model-download progress appears in the app. The model list includes RIFE 60 FPS, general x4 v3, AnimeVideo v3, x4plus, RealESRNet x4plus, Anime 6B, and four SeedVR2 variants (3B/7B in FP8/FP16). Selecting the 60 FPS profile selects RIFE and downloads its platform package into `models/rife-ncnn-vulkan/` (about 416 MiB to download; the app extracts only the runtime and v4.6 model). RIFE supports macOS, Windows, and x86-64 Linux; Linux requires a Vulkan loader/driver, and the official bundled runtime does not support Linux ARM64. SeedVR2 has its own engine checkout (`engine/SeedVR2-CLI`) and isolated runtime (`engine/seedvr2-runtime`), and shares the `models/` folder; its cards are shown as unsupported on machines without a suitable NVIDIA GPU. If an existing checkout was detected, that source is reused; **File → Locate AI Engine…** can select a different checkout. Check **System** for OS, FFmpeg, FFprobe, and NVIDIA driver visibility. This checks driver visibility only; it does not validate PyTorch device availability, VRAM headroom, codecs, or ARM64 support. First-run setup downloads several Python packages (including PyTorch) and can take time and disk space.

## macOS setup

Prefer an installer? The [DMG](#download) bundles Python and FFmpeg — the setup below is only needed to run from source.

The interface, FFmpeg import/export, and Real-ESRGAN pipeline can also run on macOS. The managed runner uses Apple MPS on supported Apple Silicon systems and CPU otherwise. macOS does not use NVIDIA CUDA here. First-run setup downloads PyTorch and model packages, so test a short clip before processing long footage.

```bash
# Install Homebrew FFmpeg if needed
brew install ffmpeg
brew install python@3.12
bash setup-macos.sh
npm run dev
```

The setup script creates `.venv` inside the project and installs the Python processing service there, avoiding Homebrew's externally managed Python restriction (PEP 668). The AI engine uses a separate Python 3.10–3.12 environment because the current BasicSR build does not support Python 3.13+. `npm run dev` launches the desktop UI and connects it to the local Python service. For the older PySide6 interface, use `.venv/bin/vesper`.

No separate Real-ESRGAN install is required. On first processing, the app creates its own isolated engine environment. PyTorch can use Apple MPS on supported Apple Silicon configurations; otherwise it can fall back to CPU and may be substantially slower.

To use an existing Real-ESRGAN checkout instead, select **File → Locate AI Engine…**. The app creates its isolated runtime in the project and does not modify system Python.

For manual development setup, upstream dependencies are:

```bash
git clone https://github.com/xinntao/Real-ESRGAN.git ~/src/Real-ESRGAN
cd ~/src/Real-ESRGAN
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision
python -m pip install basicsr facexlib gfpgan
python -m pip install -r requirements.txt
python setup.py develop
```

If the app previously failed during engine setup, fully quit and reopen it before retrying. The automatic setup now creates Real-ESRGAN's generated version metadata and adapts BasicSR's legacy torchvision import in the project-local engine environment.

If inference errors or is very slow, try a short, low-resolution clip and confirm PyTorch imports in the same Real-ESRGAN virtual environment. macOS compatibility is source-level and has not yet been validated end-to-end on Apple Silicon or Intel hardware.

## Windows setup

Install Python 3.10–3.12, Node.js 22 or newer, Git, and an FFmpeg build that includes `ffmpeg` and `ffprobe` on PATH. For NVIDIA acceleration, install a compatible NVIDIA driver and PyTorch build; on Windows without a supported GPU, inference can run on CPU and will be slower.

In PowerShell, from this project folder:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
npm install
npm run dev
```

No separate engine installation is required. The first processing run downloads upstream source and installs dependencies in an isolated project environment. Weights are stored in this project's `models` folder after confirmation.

## Run from source / developer checks

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
npm install
npm run dev
# Optional legacy UI:
python -m upscaler.app
python -m pytest
```

For a short sample, choose a source with audio and export to MP4. The output is H.264 at CRF 18 with original audio copied when possible. Frames are processed sequentially by upstream inference; higher output profiles take longer and use more memory. The preview compares representative stills and is not a synchronized playback viewer.

## Architecture

- `core/probe.py`: FFprobe metadata for video and still images, and basic system checks.
- `core/backends.py`: `VideoBackend` interface, Real-ESRGAN, SeedVR2, and RIFE adapters, a Real-ESRGAN still-image adapter, plus a future temporal-restoration slot.
- `core/pipeline.py`: model call, frame normalization, FFmpeg encode/mux.
- `core/image_pipeline.py`: still-image upscale, profile fitting, and PNG export.
- `desktop/main.cjs` and `desktop/preload.cjs`: secure Electron shell and native file dialogs.
- `renderer/src`: React desktop workspace, model library, comparison viewer, and progress controls.
- `upscaler/desktop_bridge.py`: JSON-lines bridge to the Python processing service.
- `ui/window.py`: optional PySide6 fallback workflow.

## Compatibility notes

- Ubuntu x86_64 + RTX 3060 Ti is the first target. CUDA and PyTorch versions must be compatible with the installed NVIDIA driver.
- Windows, macOS, and Linux use the same Electron/React UI and FFmpeg workflow. Inference acceleration depends on the platform: NVIDIA CUDA on compatible Windows/Linux systems, Apple MPS on supported Apple Silicon systems, or CPU fallback.
- DGX Spark GB10 is ARM64. The slim Spark profile installs CUDA PyTorch aarch64 wheels at first run and was smoke-tested on GB10 hardware (sm_121 is served by the wheels' Blackwell forward-compatible kernels); the NGC fallback profile reuses the NVIDIA PyTorch container's preinstalled stack instead. Long-running throughput on Spark still needs validation before production use.
- FFmpeg export currently uses `libx264`; ensure the installed FFmpeg build includes it. Audio is stream-copied, so an unusual source audio codec may not fit MP4; transcode audio or choose a different container if muxing fails.
- The backend selects `realesr-general-x4v3` for general scenes. The model has a native 4× output scale; Vesper adjusts its output to fit the selected HD, Full HD, or 4K profile while retaining the source aspect ratio. Portrait sources are fitted inside the profile with its dimensions swapped, so vertical content uses the full profile budget (e.g. 1080×1920 for Full HD). Actual dimensions can be slightly smaller than the profile bounds for non-16:9 sources.
- Image upscaling uses the same Real-ESRGAN engine and model library as video, but only the Real-ESRGAN models are offered (RIFE interpolates frames and SeedVR2 restores video). Images export as lossless PNG; the 60 FPS profile is video-only.

## Licensing

Vesper's application code is licensed under the Apache License 2.0; see [`LICENSE`](LICENSE).

Vesper does not include model checkpoints or runtime archives in this repository. On first use it downloads source code and weights from the upstream projects below, each under its own license and terms:

| Component | What Vesper downloads | License |
|---|---|---|
| [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | Source code and model checkpoints (`.pth`) | [BSD 3-Clause](https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE) for the source; upstream publishes no separate license for the checkpoints — review the upstream repository before redistribution or commercial use |
| [SeedVR2](https://github.com/ByteDance-Seed/SeedVR) (ByteDance) | Source code and model weights (3B/7B) | [Apache License 2.0](https://huggingface.co/ByteDance-Seed/SeedVR2-3B), covering both code and weights |
| [SeedVR2-CLI](https://github.com/delvilo/SeedVR2-CLI) | Wrapper that runs SeedVR2 | Apache License 2.0 |
| [rife-ncnn-vulkan](https://github.com/nihui/rife-ncnn-vulkan) | Portable runtime package and v4.6 model | [MIT](https://github.com/nihui/rife-ncnn-vulkan/blob/master/LICENSE); the release package retains its bundled license notice, which Vesper keeps after extraction |

FFmpeg, PyTorch, PySide6, Electron, React, and other dependencies retain their own licenses and terms. FFmpeg's applicable license can depend on how it was built: the macOS DMG bundles static ffmpeg/ffprobe builds from [ffmpeg.martin-riedl.de](https://ffmpeg.martin-riedl.de), which include libx264 and are therefore GPL-built; the source setup guides instead use a separately installed FFmpeg.

## Contributing

Contributions are welcome — bug reports, fixes, documentation, and new engines all help.

1. Fork the repository and create a branch from `main`.
2. Set up a development environment as described in [Run from source / developer checks](#run-from-source--developer-checks).
3. Make your change. Keep pull requests focused; one fix or feature per PR is easiest to review.
4. Run the checks before pushing:

   ```bash
   python -m pytest        # Python tests
   npm run typecheck       # TypeScript checks
   ```

   The same checks run in CI on every push and pull request, along with a Docker build.
5. Open a pull request against `main` with a short description of what changed and why. If your change affects behavior visible in the UI, screenshots are appreciated.

A few notes for contributors:

- Do not commit model weights, downloaded runtimes, or generated media; `models/`, `engine/`, and `web-data/` are git-ignored for this reason.
- New inference backends should implement the `VideoBackend` interface in `upscaler/core/backends.py` so they slot into the existing pipeline.
- Vesper is local-first by design: please do not add features that upload user media to external services.
