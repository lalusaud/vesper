# Vesper

A local-first desktop MVP for Windows, macOS, and Linux. The primary desktop shell is Electron + React; a small Python service reuses the FFmpeg and Real-ESRGAN processing pipeline. A PySide6 interface remains available as a fallback. This is an early vertical slice, not a Topaz Video AI replacement. The default general-scenes Real-ESRGAN model is a compact general-purpose option; upstream model documentation should be reviewed for quality and performance tradeoffs.

## Features

- Import common video formats, inspect dimensions, frame rate, duration, and audio presence.
- 2× or 4× Real-ESRGAN video inference through the upstream project's script.
- Selectable official video models with downloaded/not-downloaded status and a size confirmation before fetching weights.
- Progress reporting and MP4/H.264 export with source audio stream copied when present.
- Before/after video playback with a seekable timeline; completed frames are marked in green and seeking into that range loads the corresponding enhanced preview frame. The full enhanced video compares in sync after export.
- Backend interface reserved for RIFE frame interpolation and temporal restoration.
- Local processing; source media is not uploaded.

## Browser mode (same computer)

To use the app in a regular browser, create the project environment once if you have not already, then run:

```bash
npm run web
```

Open `http://127.0.0.1:5174`. Browser mode uses the browser's video picker, uploads the selected video to a local project folder, runs inference on this computer, and offers the finished export as a browser download. Browser exports are stored in the ignored `web-data/outputs/` folder. Desktop exports default to the source video's folder. The browser API listens only on loopback; it is not exposed to other devices.

Real-ESRGAN processing checkpoints every 120 frames (about four seconds at 30 fps). If the app or browser service stops unexpectedly, restart it and start the same source, model, scale, and output path again to reuse completed chunks. The browser remembers the pending output path; in the desktop app, keep the same export path to resume. Manually cancelling a job removes its checkpoints.

Stop the command with Ctrl+C when finished. Use `npm run dev` to launch the native desktop app.

## Ubuntu setup

Tested target: Ubuntu 22.04/24.04 x86_64 with NVIDIA RTX 3060 Ti. DGX Spark is a separate ARM64 target and is not yet validated; install an ARM64-compatible PyTorch/CUDA stack and confirm upstream Real-ESRGAN dependencies before expecting inference to work.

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

On first processing, the app automatically downloads the Real-ESRGAN source and creates an isolated Python environment under the project's `engine/` folder, installs PyTorch and upstream dependencies, downloads the selected model into `models/`, then starts the export. Setup and model-download progress appears in the app. The model list includes general x4 v3, AnimeVideo v3, x4plus, RealESRNet x4plus, and Anime 6B. If an existing checkout was detected, that source is reused; **File → Locate AI Engine…** can select a different checkout. Check **System** for OS, FFmpeg, FFprobe, and NVIDIA driver visibility. This checks driver visibility only; it does not validate PyTorch device availability, VRAM headroom, codecs, or ARM64 support. First-run setup downloads several Python packages (including PyTorch) and can take time and disk space.

## macOS setup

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

For a short sample, choose a source with audio and export to MP4. The output is H.264 at CRF 18 with original audio copied when possible. Frames are processed sequentially by upstream inference; expect long runtimes and large output dimensions at 4×. The preview compares representative stills and is not a synchronized playback viewer.

## Architecture

- `core/probe.py`: FFprobe metadata and basic system checks.
- `core/backends.py`: `VideoBackend` interface; Real-ESRGAN adapter plus future RIFE and temporal restoration slots.
- `core/pipeline.py`: model call, frame normalization, FFmpeg encode/mux.
- `desktop/main.cjs` and `desktop/preload.cjs`: secure Electron shell and native file dialogs.
- `renderer/src`: React desktop workspace, model library, comparison viewer, and progress controls.
- `upscaler/desktop_bridge.py`: JSON-lines bridge to the Python processing service.
- `ui/window.py`: optional PySide6 fallback workflow.

## Compatibility notes

- Ubuntu x86_64 + RTX 3060 Ti is the first target. CUDA and PyTorch versions must be compatible with the installed NVIDIA driver.
- Windows, macOS, and Linux use the same Electron/React UI and FFmpeg workflow. Inference acceleration depends on the platform: NVIDIA CUDA on compatible Windows/Linux systems, Apple MPS on supported Apple Silicon systems, or CPU fallback.
- DGX Spark GB10 is ARM64 and needs its own dependency and performance validation. Do not assume x86 wheels, binaries, or the upstream script work there unchanged.
- FFmpeg export currently uses `libx264`; ensure the installed FFmpeg build includes it. Audio is stream-copied, so an unusual source audio codec may not fit MP4; transcode audio or choose a different container if muxing fails.
- The backend selects `realesr-general-x4v3` for general scenes. This upstream model has a native 4× output scale; the requested 2× output is generated with the script's output scaling option. Review upstream documentation and test output quality on representative footage.

## Licensing

Vesper's application code is licensed under the Apache License 2.0; see [`LICENSE`](LICENSE).

Vesper downloads the Real-ESRGAN source code and selected model checkpoints from the upstream project when needed. The upstream Real-ESRGAN source is licensed under the [BSD 3-Clause License](https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE). Model checkpoints are separate artifacts: review the upstream release and any model-specific notices before redistributing them or using them in a product. Vesper does not include downloaded checkpoints in this repository.

FFmpeg, PyTorch, PySide6, Electron, React, and other dependencies retain their own licenses and terms. FFmpeg's applicable license can depend on how it was built; Vesper's setup guides use a separately installed FFmpeg rather than shipping an FFmpeg binary.
