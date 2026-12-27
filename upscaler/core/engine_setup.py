"""First-run bootstrap for an isolated Real-ESRGAN runtime."""
from __future__ import annotations

import os
import json
import re
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from collections import deque
from typing import Callable
from threading import Event, Thread
from .cancellation import ProcessingCancelled

Progress = Callable[[int, str], None]
# Pin the upstream checkout so first-run setup stays reproducible; the master
# branch can change at any time and break the scripted patches below. Override
# with VESPER_ENGINE_REF (tag, branch, or commit SHA) if a different snapshot is needed.
ENGINE_REPOSITORY = "xinntao/Real-ESRGAN"
ENGINE_REF = os.environ.get("VESPER_ENGINE_REF") or "a4abfb2979a7bbff3f69f58f58ae324608821e27"
ENGINE_ARCHIVE = f"https://codeload.github.com/{ENGINE_REPOSITORY}/zip/{ENGINE_REF}"
SEEDVR2_REPOSITORY = "delvilo/SeedVR2-CLI"
SEEDVR2_REF = os.environ.get("VESPER_SEEDVR2_REF") or "c7086f2de4144789b568ec94605c27b59c5f28e1"
SEEDVR2_ARCHIVE = f"https://codeload.github.com/{SEEDVR2_REPOSITORY}/zip/{SEEDVR2_REF}"
PROJECT_DIR = Path(__file__).resolve().parents[2]
# VESPER_DATA_DIR relocates writable app data (the engine checkout and its
# runtime venv). The packaged desktop app points it at the user's Application
# Support folder so nothing is written inside the read-only .app bundle.
_DATA_DIR = os.environ.get("VESPER_DATA_DIR")
ENGINE_DIR = Path(_DATA_DIR) / "engine" if _DATA_DIR else PROJECT_DIR / "engine"
DEFAULT_ENGINE_REPO = ENGINE_DIR / "Real-ESRGAN"
DEFAULT_ENGINE_RUNTIME = ENGINE_DIR / "runtime"
DEFAULT_SEEDVR2_REPO = ENGINE_DIR / "SeedVR2-CLI"
DEFAULT_SEEDVR2_RUNTIME = ENGINE_DIR / "seedvr2-runtime"

_CHECKPOINT_RUNNER_HELPER = r'''
def _ove_report_progress(completed, total):
    import json
    if total <= 0 or (completed % 10 != 0 and completed != total):
        return
    payload = json.dumps({'completed': int(completed), 'total': int(total)})
    print(f'OVE-PROGRESS: {payload}', flush=True)


def _ove_write_preview(args, frame, frame_index):
    preview_frame = getattr(args, 'preview_frame', None)
    if preview_frame and frame_index == 0:
        cv2.imwrite(preview_frame, frame)
    preview_dir = getattr(args, 'preview_frames_dir', None)
    if preview_dir:
        os.makedirs(preview_dir, exist_ok=True)
        frame_height, frame_width = frame.shape[:2]
        preview_width = min(1280, frame_width)
        preview_height = max(1, round(frame_height * preview_width / frame_width))
        preview = cv2.resize(frame, (preview_width, preview_height), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(preview_dir, f'{frame_index:08d}.jpg'), preview,
                    [cv2.IMWRITE_JPEG_QUALITY, 88])


def _ove_checkpointed_video(args, reader, upsampler, face_enhancer, device,
                            height, width, fps, video_save_path):
    checkpoint_dir = os.path.abspath(args.checkpoint_dir)
    os.makedirs(checkpoint_dir, exist_ok=True)
    total_frames = len(reader)
    chunk_frames = max(1, int(args.checkpoint_chunk_frames))
    chunk_count = (total_frames + chunk_frames - 1) // chunk_frames

    for stale in glob.glob(os.path.join(checkpoint_dir, '*.part.mp4')):
        try:
            os.remove(stale)
        except OSError:
            pass

    completed_chunks = set()
    for chunk_index in range(chunk_count):
        path = os.path.join(checkpoint_dir, f'{chunk_index:08d}.mp4')
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            continue
        expected = min(chunk_frames, total_frames - chunk_index * chunk_frames)
        cap = cv2.VideoCapture(path)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
        cap.release()
        if frame_count == expected:
            completed_chunks.add(chunk_index)
        else:
            try:
                os.remove(path)
            except OSError:
                pass

    completed_frame_count = sum(
        min(chunk_frames, total_frames - index * chunk_frames) for index in completed_chunks)
    print(f'Resuming inference: {completed_frame_count}/{total_frames} frames already checkpointed', flush=True)
    pbar = tqdm(total=total_frames, unit='frame', desc='inference')
    current_chunk = -1
    chunk_cap = None
    writer = None
    frame_index = 0
    try:
        while True:
            img = reader.get_frame()
            if img is None:
                break
            chunk_index = frame_index // chunk_frames
            if chunk_index != current_chunk:
                if chunk_cap is not None:
                    chunk_cap.release()
                    chunk_cap = None
                current_chunk = chunk_index
                chunk_path = os.path.join(checkpoint_dir, f'{chunk_index:08d}.mp4')
                if chunk_index in completed_chunks:
                    chunk_cap = cv2.VideoCapture(chunk_path)
                    if not chunk_cap.isOpened():
                        raise RuntimeError(f'Could not reopen completed checkpoint {chunk_path}')
                else:
                    part_path = os.path.join(checkpoint_dir, f'{chunk_index:08d}.part.mp4')
                    writer = Writer(args, None, height, width, part_path, fps)

            if chunk_index in completed_chunks:
                ok, output = chunk_cap.read()
                if not ok:
                    raise RuntimeError(f'Checkpoint chunk {chunk_index + 1} ended before its expected frame count')
            else:
                try:
                    if face_enhancer:
                        _, _, output = face_enhancer.enhance(img, has_aligned=False,
                                                           only_center_face=False, paste_back=True)
                    else:
                        output, _ = upsampler.enhance(img, outscale=args.outscale)
                except RuntimeError as error:
                    raise RuntimeError(f'Upscaling frame {frame_index + 1} failed: {error}') from error
                writer.write_frame(output)

            _ove_write_preview(args, output, frame_index)
            if device is not None and getattr(device, 'type', None) == 'cuda':
                torch.cuda.synchronize(device)
            pbar.update(1)
            _ove_report_progress(frame_index + 1, total_frames)
            frame_index += 1

            chunk_finished = frame_index % chunk_frames == 0 or frame_index == total_frames
            if chunk_finished:
                if writer is not None:
                    writer.close()
                    return_code = getattr(writer.stream_writer, 'returncode', 0)
                    writer = None
                    if return_code:
                        raise RuntimeError(f'FFmpeg failed while writing checkpoint chunk {chunk_index + 1}')
                    part_path = os.path.join(checkpoint_dir, f'{chunk_index:08d}.part.mp4')
                    chunk_path = os.path.join(checkpoint_dir, f'{chunk_index:08d}.mp4')
                    if not os.path.isfile(part_path) or os.path.getsize(part_path) == 0:
                        raise RuntimeError(f'FFmpeg did not create checkpoint chunk {chunk_index + 1}')
                    os.replace(part_path, chunk_path)
                    completed_chunks.add(chunk_index)
                print(f'inference: {frame_index}/{total_frames} frames checkpointed', flush=True)

        if frame_index != total_frames:
            raise RuntimeError(f'Video decoder returned {frame_index} of {total_frames} expected frames')
    finally:
        if chunk_cap is not None:
            chunk_cap.release()
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
        try:
            reader.close()
        except Exception:
            pass
        pbar.close()

    list_path = os.path.join(checkpoint_dir, 'concat.txt')
    with open(list_path, 'w', encoding='utf-8') as playlist:
        for chunk_index in range(chunk_count):
            chunk_path = os.path.abspath(os.path.join(checkpoint_dir, f'{chunk_index:08d}.mp4'))
            escaped = chunk_path.replace('\\', '/').replace("'", "'\\''")
            playlist.write(f"file '{escaped}'\n")
    partial_video = video_save_path + '.partial.mp4'
    try:
        os.remove(partial_video)
    except FileNotFoundError:
        pass
    result = subprocess.run([args.ffmpeg_bin, '-hide_banner', '-loglevel', 'error', '-y',
                             '-f', 'concat', '-safe', '0', '-i', list_path,
                             '-c', 'copy', '-movflags', '+faststart', partial_video],
                            capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError('Could not assemble checkpoint chunks: ' + (result.stderr or result.stdout)[-2000:])
    os.replace(partial_video, video_save_path)
    print('Checkpoint chunks assembled', flush=True)
'''


def _python_in(runtime: Path) -> Path:
    return runtime / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _python_version(command: list[str]) -> tuple[int, int] | None:
    try:
        result = subprocess.run(command + ["-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"],
                                capture_output=True, text=True, check=False, timeout=10)
        if result.returncode == 0:
            major, minor = result.stdout.strip().split(".", 1)
            return int(major), int(minor)
    except (OSError, subprocess.TimeoutExpired, ValueError):
        pass
    return None


def _supported_engine_python() -> list[str] | None:
    """BasicSR's legacy setup requires Python 3.10–3.12 (3.13+ breaks version discovery)."""
    candidates: list[list[str]] = []
    if os.name == "nt":
        launcher = shutil.which("py")
        if launcher:
            candidates.extend([[launcher, f"-3.{minor}"] for minor in (12, 11, 10)])
    for minor in (12, 11, 10):
        executable = shutil.which(f"python3.{minor}")
        if executable:
            candidates.append([executable])
        if platform.system() == "Darwin":
            for prefix in (Path("/opt/homebrew"), Path("/usr/local")):
                versioned = prefix / "opt" / f"python@3.{minor}" / "bin" / f"python3.{minor}"
                if versioned.is_file():
                    candidates.append([str(versioned)])
    current = [sys.executable]
    if current not in candidates:
        candidates.append(current)
    for command in candidates:
        version = _python_version(command)
        if version and version[0] == 3 and 10 <= version[1] <= 12:
            return command
    return None


def _extract_engine(archive: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        # The archive's top folder depends on the downloaded ref (master, a tag, or a SHA).
        first = bundle.infolist()[0].filename if bundle.infolist() else ""
        prefix = first.split("/", 1)[0] + "/"
        for member in bundle.infolist():
            if not member.filename.startswith(prefix):
                continue
            relative = Path(member.filename[len(prefix):])
            if not relative.parts or relative.is_absolute() or ".." in relative.parts:
                continue
            destination = target / relative
            if member.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(member) as src, destination.open("wb") as dst:
                shutil.copyfileobj(src, dst)


def _ensure_realesrgan_version(repo: Path) -> None:
    """The upstream source archive omits version.py because its setup.py normally generates it."""
    version_file = repo / "realesrgan" / "version.py"
    source_version = repo / "VERSION"
    if version_file.is_file() or not source_version.is_file():
        return
    version = source_version.read_text(encoding="utf-8").strip()
    parts = tuple(int(part) if part.isdigit() else part for part in version.split("."))
    version_file.write_text(
        f"# Generated by Vesper engine setup.\n"
        f"__version__ = {version!r}\n"
        "__gitsha__ = 'unknown'\n"
        f"version_info = {parts!r}\n",
        encoding="utf-8",
    )


def _run(command: list[str], cwd: Path, progress: Progress, start: int, end: int, label: str,
         cancel_event: Event | None = None) -> None:
    if cancel_event and cancel_event.is_set():
        raise ProcessingCancelled("Processing cancelled by user")
    progress(start, label)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)

    def watch_cancel() -> None:
        if cancel_event is None:
            return
        while process.poll() is None:
            if cancel_event.wait(0.15):
                if process.poll() is None:
                    process.terminate()
                return

    watcher = Thread(target=watch_cancel, daemon=True)
    watcher.start()
    assert process.stdout
    recent_output = deque(maxlen=18)
    for line in process.stdout:
        stripped = line.strip()
        if stripped:
            recent_output.append(stripped[-240:])
            progress(start, stripped[-180:])
    code = process.wait()
    watcher.join(timeout=0.25)
    if cancel_event and cancel_event.is_set():
        raise ProcessingCancelled("Processing cancelled by user")
    if code:
        details = "\n".join(recent_output) or "(installer returned no output)"
        raise RuntimeError(f"{label} failed (exit {code}). Recent installer output:\n{details}")
    progress(end, f"{label} complete")


def _runtime_import_error(python: Path, repo: Path) -> str | None:
    if not python.is_file():
        return f"Engine Python was not created: {python}"
    env = os.environ.copy()
    existing_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(repo) + (os.pathsep + existing_path if existing_path else "")
    result = subprocess.run(
        [str(python), "-c", "import torch, cv2, ffmpeg; from basicsr.archs.rrdbnet_arch import RRDBNet; from basicsr.utils.download_util import load_file_from_url; from realesrgan import RealESRGANer; from realesrgan.archs.srvgg_arch import SRVGGNetCompact"],
        capture_output=True, text=True, env=env,
    )
    return None if result.returncode == 0 else (result.stderr or result.stdout or "Unknown import error")[-2400:]


def _system_torch_info(command: list[str]) -> dict | None:
    """Return the preinstalled PyTorch details used by NVIDIA container images."""
    script = (
        "import json, torch, torchvision, numpy; "
        "print(json.dumps({'torch': torch.__version__, 'torchvision': torchvision.__version__, "
        "'numpy': numpy.__version__, 'path': torch.__file__, 'cuda': torch.version.cuda, "
        "'available': torch.cuda.is_available()}))"
    )
    try:
        result = subprocess.run(command + ["-c", script], capture_output=True, text=True,
                                check=False, timeout=60)
        if result.returncode == 0:
            return json.loads(result.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.TimeoutExpired, ValueError, json.JSONDecodeError):
        pass
    return None


def _runtime_uses_system_torch(python: Path, runtime: Path) -> bool:
    info = _system_torch_info([str(python)])
    if not info or not info.get("path"):
        return False
    try:
        Path(info["path"]).resolve().relative_to(runtime.resolve())
    except ValueError:
        return True
    return False


def _patch_basicsr_torchvision_import(python: Path) -> bool:
    """Adapt BasicSR 1.4.x to torchvision versions that removed functional_tensor."""
    result = subprocess.run(
        [str(python), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        capture_output=True, text=True, check=False,
    )
    if result.returncode:
        return False
    source = Path(result.stdout.strip()) / "basicsr" / "data" / "degradations.py"
    if not source.is_file():
        return False
    text = source.read_text(encoding="utf-8")
    outdated = "from torchvision.transforms.functional_tensor import rgb_to_grayscale"
    compatible = "from torchvision.transforms.functional import rgb_to_grayscale"
    if outdated not in text:
        return False
    source.write_text(text.replace(outdated, compatible), encoding="utf-8")
    return True


def _runtime_works(python: Path, repo: Path) -> bool:
    return _runtime_import_error(python, repo) is None


def gpu_detected() -> bool:
    """Best-effort CUDA GPU detection that also works inside containers,
    where the nvidia-smi binary may not be present."""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            result = subprocess.run([nvidia_smi, "-L"], capture_output=True, text=True,
                                    check=False, timeout=10)
            if result.returncode == 0 and result.stdout.strip():
                return True
        except (OSError, subprocess.TimeoutExpired):
            pass
    try:
        return any(Path("/dev").glob("nvidia*"))
    except OSError:
        return False


def _write_platform_video_runner(repo: Path, runtime: Path) -> Path:
    """Create a private runner with CPU/MPS support without modifying upstream files."""
    upstream = repo / "inference_realesrgan_video.py"
    text = upstream.read_text(encoding="utf-8")
    reader_close = """    def close(self):
        if self.input_type.startswith('video'):
            self.stream_reader.stdin.close()
            self.stream_reader.wait()"""
    safe_reader_close = """    def close(self):
        if self.input_type.startswith('video'):
            process = self.stream_reader
            try:
                process.stdin.close()
            except (BrokenPipeError, OSError):
                pass
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()"""
    if reader_close not in text:
        raise RuntimeError("Could not prepare safe FFmpeg decoder cleanup")
    text = text.replace(reader_close, safe_reader_close, 1)
    yuv420_format = "pix_fmt='yuv420p'"
    if text.count(yuv420_format) != 2:
        raise RuntimeError("Could not prepare video encoding for odd output dimensions")
    text = text.replace(
        yuv420_format,
        "pix_fmt=('yuv420p' if out_width % 2 == 0 and out_height % 2 == 0 else 'yuv444p')",
    )
    text = text.replace(
        "num_process = num_gpus * args.num_process_per_gpu",
        "num_process = max(1, num_gpus * args.num_process_per_gpu)\n    if getattr(args, 'preview_frames_dir', None) or getattr(args, 'checkpoint_dir', None):\n        num_process = 1",
    )
    old_single_gpu = """if num_process == 1:
        inference_video(args, video_save_path)
        return"""
    new_single_device = """if num_process == 1:
        if num_gpus > 0:
            device = torch.device('cuda:0')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device('mps')
        else:
            device = torch.device('cpu')
        inference_video(args, video_save_path, device=device)
        return"""
    text = text.replace(old_single_gpu, new_single_device)
    text = text.replace(
        "torch.cuda.synchronize(device)",
        "if device is not None and getattr(device, 'type', None) == 'cuda':\n            torch.cuda.synchronize(device)",
    )
    text = text.replace(
        "half=not args.fp32,",
        "half=(device is not None and device.type == 'cuda' and not args.fp32),",
    )
    if "num_process = max(1, num_gpus * args.num_process_per_gpu)" not in text:
        raise RuntimeError("The upstream video script has changed; automatic cross-platform setup cannot adapt it safely")
    if "inference_video(args, video_save_path, device=device)" not in text:
        raise RuntimeError("Could not prepare the upstream script for CPU/MPS inference")
    if "getattr(device, 'type', None) == 'cuda'" not in text:
        raise RuntimeError("Could not prepare CUDA synchronization for CPU/MPS inference")
    if "device.type == 'cuda' and not args.fp32" not in text:
        raise RuntimeError("Could not configure safe precision for CPU/MPS inference")
    preview_argument = "    parser.add_argument('--preview_frame', type=str, default=None)"
    preview_anchor = "    parser.add_argument('--num_process_per_gpu', type=int, default=1)"
    if preview_anchor not in text:
        raise RuntimeError("Could not add the live preview option to the upstream video runner")
    text = text.replace(preview_anchor, preview_anchor + "\n" + preview_argument + "\n    parser.add_argument('--preview_frames_dir', type=str, default=None)\n    parser.add_argument('--checkpoint_dir', type=str, default=None)\n    parser.add_argument('--checkpoint_chunk_frames', type=int, default=120)")
    writer_anchor = "    writer = Writer(args, audio, height, width, video_save_path, fps)"
    checkpoint_call = """    if getattr(args, 'checkpoint_dir', None):
        return _ove_checkpointed_video(args, reader, upsampler, face_enhancer, device,
                                       height, width, fps, video_save_path)
    writer = Writer(args, audio, height, width, video_save_path, fps)"""
    if writer_anchor not in text:
        raise RuntimeError("Could not add checkpointed video processing")
    text = text.replace(writer_anchor, checkpoint_call, 1)
    frame_loop_anchor = "    pbar = tqdm(total=len(reader), unit='frame', desc='inference')"
    frame_loop_setup = """    preview_frames_dir = getattr(args, 'preview_frames_dir', None)
    if preview_frames_dir:
        os.makedirs(preview_frames_dir, exist_ok=True)
    preview_index = 0
    total_frames = len(reader)
    pbar = tqdm(total=len(reader), unit='frame', desc='inference')"""
    if frame_loop_anchor not in text:
        raise RuntimeError("Could not prepare completed-frame preview output")
    text = text.replace(frame_loop_anchor, frame_loop_setup)
    preview_anchor = "            writer.write_frame(output)"
    preview_write = """            writer.write_frame(output)
            preview_frame = getattr(args, 'preview_frame', None)
            if preview_frame and not os.path.exists(preview_frame):
                cv2.imwrite(preview_frame, output)
            if preview_frames_dir:
                frame_height, frame_width = output.shape[:2]
                preview_width = min(1280, frame_width)
                preview_height = max(1, round(frame_height * preview_width / frame_width))
                preview_image = cv2.resize(output, (preview_width, preview_height), interpolation=cv2.INTER_AREA)
                preview_path = os.path.join(preview_frames_dir, f'{preview_index:08d}.jpg')
                cv2.imwrite(preview_path, preview_image, [cv2.IMWRITE_JPEG_QUALITY, 88])
                preview_index += 1
            _ove_report_progress(pbar.n + 1, total_frames)"""
    if preview_anchor not in text:
        raise RuntimeError("Could not add first-frame preview output to the upstream video runner")
    text = text.replace(preview_anchor, preview_write)
    main_anchor = "def main():"
    if main_anchor not in text:
        raise RuntimeError("Could not insert checkpointed video processing")
    text = text.replace(main_anchor, _CHECKPOINT_RUNNER_HELPER + "\n\n" + main_anchor, 1)
    runtime.mkdir(parents=True, exist_ok=True)
    patched = runtime / "inference_realesrgan_video.py"
    patched.write_text(text, encoding="utf-8")
    return patched


_IMAGE_IMPORT_ANCHOR = "import argparse\nimport cv2\nimport glob\nimport os\n"
_IMAGE_TORCH_IMPORT = "import argparse\nimport cv2\nimport glob\nimport os\nimport torch\n"
_IMAGE_RESTORER_ANCHOR = """    # restorer
    upsampler = RealESRGANer(
        scale=netscale,
        model_path=model_path,
        dni_weight=dni_weight,
        model=model,
        tile=args.tile,
        tile_pad=args.tile_pad,
        pre_pad=args.pre_pad,
        half=not args.fp32,
        gpu_id=args.gpu_id)"""
_IMAGE_RESTORER_PATCHED = """    # restorer
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        device = torch.device('cuda:0')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f'Using device: {device}', flush=True)
    upsampler = RealESRGANer(
        scale=netscale,
        model_path=model_path,
        dni_weight=dni_weight,
        model=model,
        tile=args.tile,
        tile_pad=args.tile_pad,
        pre_pad=args.pre_pad,
        half=(device.type == 'cuda' and not args.fp32),
        device=device)"""
_IMAGE_READ_ANCHOR = """        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if len(img.shape) == 3 and img.shape[2] == 4:"""
_IMAGE_READ_PATCHED = """        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise SystemExit(f'Could not read the input image: {path}')
        print(f'Upscaling {imgname} · {img.shape[1]}x{img.shape[0]}', flush=True)
        if len(img.shape) == 3 and img.shape[2] == 4:"""
_IMAGE_ERROR_ANCHOR = """        except RuntimeError as error:
            print('Error', error)
            print('If you encounter CUDA out of memory, try to set --tile with a smaller number.')"""
_IMAGE_ERROR_PATCHED = """        except RuntimeError as error:
            print('Error', error)
            print('If you encounter CUDA out of memory, try to set --tile with a smaller number.')
            raise SystemExit(1)"""
_IMAGE_SAVE_ANCHOR = "            cv2.imwrite(save_path, output)"
_IMAGE_SAVE_PATCHED = """            if not cv2.imwrite(save_path, output):
                raise SystemExit(f'Could not save the upscaled image: {save_path}')
            print(f'Saved {save_path}', flush=True)"""


def _write_platform_image_runner(repo: Path, runtime: Path) -> Path:
    """Create a private image runner with CUDA/MPS/CPU support without modifying upstream files.

    The upstream image script defaults to half precision and has no device selection,
    which breaks on CPU and Apple MPS; it also swallows inference errors and can exit
    successfully without writing an output file. Both behaviors are patched out here."""
    upstream = repo / "inference_realesrgan.py"
    if not upstream.is_file():
        raise RuntimeError(f"Real-ESRGAN image script not found: {upstream}")
    text = upstream.read_text(encoding="utf-8")
    for anchor, label in ((_IMAGE_IMPORT_ANCHOR, "imports"), (_IMAGE_RESTORER_ANCHOR, "device selection"),
                          (_IMAGE_READ_ANCHOR, "image reading"), (_IMAGE_ERROR_ANCHOR, "error handling"),
                          (_IMAGE_SAVE_ANCHOR, "output saving")):
        if text.count(anchor) != 1:
            raise RuntimeError("The upstream image script has changed; automatic cross-platform setup cannot adapt it safely")
    text = text.replace(_IMAGE_IMPORT_ANCHOR, _IMAGE_TORCH_IMPORT, 1)
    text = text.replace(_IMAGE_RESTORER_ANCHOR, _IMAGE_RESTORER_PATCHED, 1)
    text = text.replace(_IMAGE_READ_ANCHOR, _IMAGE_READ_PATCHED, 1)
    text = text.replace(_IMAGE_ERROR_ANCHOR, _IMAGE_ERROR_PATCHED, 1)
    text = text.replace(_IMAGE_SAVE_ANCHOR, _IMAGE_SAVE_PATCHED, 1)
    runtime.mkdir(parents=True, exist_ok=True)
    patched = runtime / "inference_realesrgan_image.py"
    patched.write_text(text, encoding="utf-8")
    return patched


def gpu_memory_info() -> tuple[bool, str, int]:
    """Return (detected, detail, total memory MiB) for the primary NVIDIA GPU,
    or a best-effort fallback probe when nvidia-smi is missing."""
    detail = "nvidia-smi not found"
    memory_mib = 0
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            result = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, check=False, timeout=10)
            if result.returncode == 0 and result.stdout.strip():
                name, _, memory = result.stdout.strip().partition(",")
                memory_mib = int(re.sub(r"\D", "", memory) or 0)
                return True, name.strip() or "NVIDIA GPU", memory_mib
        except (OSError, subprocess.TimeoutExpired, ValueError):
            pass
    try:
        if any(Path("/dev").glob("nvidia*")):
            return True, "NVIDIA GPU (container device probe)", 0
    except OSError:
        pass
    return False, detail, memory_mib


def _unpack_torch_command(python: Path, repo: Path) -> list[str] | None:
    """Choose the PyTorch pip command for the active OS. CUDA/MPS availability is
    handled by PyTorch at runtime; CPU is the fallback."""
    if platform.system() in {"Linux", "Windows"} and gpu_detected():
        return [str(python), "-m", "pip", "install", "torch", "torchvision",
                "--index-url", "https://download.pytorch.org/whl/cu128"]
    if platform.system() in {"Linux", "Windows"}:
        return [str(python), "-m", "pip", "install", "torch", "torchvision",
                "--index-url", "https://download.pytorch.org/whl/cpu"]
    # macOS PyTorch wheels provide MPS where supported by the hardware/OS.
    return [str(python), "-m", "pip", "install", "torch", "torchvision"]


def seedvr2_import_error(python: Path | str, repo: Path | str) -> str | None:
    if not Path(python).is_file():
        return f"SeedVR2 Python was not created: {python}"
    env = os.environ.copy()
    existing_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(repo) + (os.pathsep + existing_path if existing_path else "")
    result = subprocess.run(
        [str(python), "-c",
         "import torch, torchcodec, cv2, einops, omegaconf, diffusers, safetensors, "
         "gguf, psutil, triton, rotary_embedding_torch"],
        capture_output=True, text=True, env=env, check=False,
    )
    return None if result.returncode == 0 else (result.stderr or result.stdout or "Unknown import error")[-2400:]


def ensure_seedvr2_cli(repo: str | Path, runtime: str | Path, progress: Progress,
                       cancel_event: Event | None = None) -> Path:
    """Download the pinned SeedVR2-CLI checkout into a private runtime venv.

    SeedVR2-CLI is a community command line wrapper around ByteDance's SeedVR2
    one-step diffusion video restoration models. Its dependency set deliberately
    excludes PyTorch, so torch must be installed before ``-r requirements.txt``
    for torchcodec to pick a matching build."""
    repo = Path(repo).expanduser().resolve()
    runtime = Path(runtime).expanduser().resolve()
    if cancel_event and cancel_event.is_set():
        raise ProcessingCancelled("Processing cancelled by user")

    if not (repo / "inference_cli.py").is_file():
        progress(2, "Downloading SeedVR2 engine source…")
        repo.parent.mkdir(parents=True, exist_ok=True)
        if repo.exists() and any(repo.iterdir()):
            raise RuntimeError(f"Engine target folder already exists and is not a SeedVR2-CLI checkout: {repo}")
        with tempfile.TemporaryDirectory(prefix="ove-seedvr2-") as temp_dir:
            archive = Path(temp_dir) / "seedvr2.zip"
            request = urllib.request.Request(SEEDVR2_ARCHIVE, headers={"User-Agent": "Vesper/0.1"})
            with urllib.request.urlopen(request, timeout=60) as response, archive.open("wb") as out:
                shutil.copyfileobj(response, out)
            if not zipfile.is_zipfile(archive):
                raise RuntimeError("The SeedVR2 engine source download was not a valid ZIP archive")
            _extract_engine(archive, repo)
        if not (repo / "inference_cli.py").is_file():
            raise RuntimeError("SeedVR2 engine download did not contain inference_cli.py")
        progress(12, "SeedVR2 engine source ready")

    seedvr2_python = _python_in(runtime)
    runtime_version = _python_version([str(seedvr2_python)]) if seedvr2_python.is_file() else None
    if runtime_version and runtime_version[0] == 3 and 10 <= runtime_version[1] <= 12:
        import_error = seedvr2_import_error(seedvr2_python, repo)
        if not import_error:
            progress(100, "SeedVR2 engine is ready")
            return seedvr2_python
        # A stale or partially provisioned runtime: rebuild it from scratch.
        seedvr2_python = None
    else:
        seedvr2_python = None

    if seedvr2_python is None or not seedvr2_python.is_file():
        base_python = _supported_engine_python()
        if base_python is None:
            raise RuntimeError(
                "SeedVR2 needs Python 3.10–3.12. No compatible interpreter was found. "
                "Install Python 3.12, then choose Start Processing again. "
                "On macOS, run: brew install python@3.12")
        progress(16, f"Creating the SeedVR2 environment with Python {'.'.join(map(str, _python_version(base_python)))}…")
        runtime.parent.mkdir(parents=True, exist_ok=True)
        create = subprocess.run(base_python + ["-m", "venv", "--clear", str(runtime)],
                                capture_output=True, text=True, check=False)
        if create.returncode:
            raise RuntimeError("Could not create the SeedVR2 environment:\n" + (create.stderr or create.stdout)[-1800:])
        seedvr2_python = _python_in(runtime)

    _run([str(seedvr2_python), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"],
         repo, progress, 18, 24, "Preparing SeedVR2 build tools", cancel_event)

    torch_command = _unpack_torch_command(seedvr2_python, repo)
    if torch_command:
        try:
            _run(torch_command, repo, progress, 26, 62, "Installing PyTorch for SeedVR2", cancel_event)
        except RuntimeError:
            # aarch64 CUDA wheels sometimes need PyPI as a secondary wheel source.
            retry_command = torch_command + ["--extra-index-url", "https://pypi.org/simple"]
            _run(retry_command, repo, progress, 26, 62, "Installing PyTorch for SeedVR2", cancel_event)

    dependencies = [str(seedvr2_python), "-m", "pip", "install", "-r", "requirements.txt"]
    _run(dependencies, repo, progress, 64, 92, "Installing SeedVR2 dependencies", cancel_event)

    import_error = seedvr2_import_error(seedvr2_python, repo)
    if import_error:
        raise RuntimeError("SeedVR2 dependencies installed, but imports failed:\n" + import_error)
    progress(100, "SeedVR2 engine is ready")
    return seedvr2_python


def ensure_realesrgan(repo: str | Path, runtime: str | Path, progress: Progress,
                      cancel_event: Event | None = None) -> Path:
    """Download upstream source if absent and provision dependencies in a private venv."""
    repo = Path(repo).expanduser().resolve()
    runtime = Path(runtime).expanduser().resolve()
    runtime.parent.mkdir(parents=True, exist_ok=True)
    use_system_torch = os.environ.get("VESPER_USE_SYSTEM_TORCH", "").lower() in {"1", "true", "yes"}
    if cancel_event and cancel_event.is_set():
        raise ProcessingCancelled("Processing cancelled by user")

    system_torch = None
    if use_system_torch:
        system_python = [sys.executable]
        system_version = _python_version(system_python)
        system_torch = _system_torch_info(system_python)
        if not system_version or system_version[0] != 3 or not 10 <= system_version[1] <= 12:
            raise RuntimeError("The container's Python must be version 3.10–3.12 for the Real-ESRGAN dependencies.")
        if not system_torch:
            raise RuntimeError("This GPU container must provide importable PyTorch and torchvision.")
        if not system_torch.get("cuda") or not system_torch.get("available"):
            raise RuntimeError("PyTorch is installed, but CUDA is unavailable in this container. Check GPU passthrough and the NVIDIA container runtime.")

    if not (repo / "inference_realesrgan_video.py").is_file():
        progress(2, "Downloading Real-ESRGAN source…")
        repo.parent.mkdir(parents=True, exist_ok=True)
        if repo.exists() and any(repo.iterdir()):
            raise RuntimeError(f"Engine target folder already exists and is not a Real-ESRGAN checkout: {repo}")
        with tempfile.TemporaryDirectory(prefix="ove-engine-") as temp_dir:
            archive = Path(temp_dir) / "realesrgan.zip"
            request = urllib.request.Request(ENGINE_ARCHIVE, headers={"User-Agent": "Vesper/0.1"})
            with urllib.request.urlopen(request, timeout=60) as response, archive.open("wb") as out:
                shutil.copyfileobj(response, out)
            if not zipfile.is_zipfile(archive):
                raise RuntimeError("The Real-ESRGAN source download was not a valid ZIP archive")
            _extract_engine(archive, repo)
        if not (repo / "inference_realesrgan_video.py").is_file():
            raise RuntimeError("Real-ESRGAN source download did not contain the video inference script")
        progress(14, "Real-ESRGAN source ready")

    _ensure_realesrgan_version(repo)

    python = _python_in(runtime)
    runtime_version = _python_version([str(python)]) if python.is_file() else None
    if runtime_version and runtime_version[0] == 3 and 10 <= runtime_version[1] <= 12:
        has_requested_torch = not use_system_torch or _runtime_uses_system_torch(python, runtime)
        if has_requested_torch:
            _patch_basicsr_torchvision_import(python)
        if has_requested_torch and _runtime_works(python, repo):
            _write_platform_video_runner(repo, runtime)
            _write_platform_image_runner(repo, runtime)
            progress(25, "Real-ESRGAN runtime is ready")
            return python
    else:
        python = None

    if python is None or not python.is_file():
        base_python = [sys.executable] if use_system_torch else _supported_engine_python()
        if base_python is None:
            raise RuntimeError(
                "Real-ESRGAN's BasicSR dependency currently requires Python 3.10–3.12. "
                "No compatible interpreter was found. Install Python 3.12, then choose Start Processing again. "
                "On macOS, run: brew install python@3.12"
            )
        progress(18, f"Creating the isolated AI environment with Python {'.'.join(map(str, _python_version(base_python)))}…")
        runtime.parent.mkdir(parents=True, exist_ok=True)
        venv_command = base_python + ["-m", "venv", "--clear"]
        if use_system_torch:
            venv_command.append("--system-site-packages")
        create = subprocess.run(venv_command + [str(runtime)],
                                 capture_output=True, text=True, check=False)
        if create.returncode:
            raise RuntimeError("Could not create the compatible AI environment:\n" + (create.stderr or create.stdout)[-1800:])
        python = _python_in(runtime)

    build_tools = [str(python), "-m", "pip", "install", "--upgrade", "pip", "setuptools<82", "wheel", "cython"]
    if not use_system_torch:
        build_tools.append("numpy")
    _run(build_tools, repo,
         progress, 20, 28, "Preparing Python build tools", cancel_event)
    # The official PyTorch pip wheels select the platform build for the active OS.
    # CUDA/MPS availability is handled by PyTorch at runtime; CPU is the fallback.
    if use_system_torch:
        torch_command = None
    elif platform.system() in {"Linux", "Windows"} and gpu_detected():
        torch_command = [str(python), "-m", "pip", "install", "torch", "torchvision",
                         "--index-url", "https://download.pytorch.org/whl/cu128"]
    elif platform.system() in {"Linux", "Windows"}:
        torch_command = [str(python), "-m", "pip", "install", "torch", "torchvision",
                         "--index-url", "https://download.pytorch.org/whl/cpu"]
    else:
        # macOS PyTorch wheels provide MPS where supported by the hardware/OS.
        torch_command = [str(python), "-m", "pip", "install", "torch", "torchvision"]
    if torch_command:
        try:
            _run(torch_command, repo,
                 progress, 30, 65, "Installing PyTorch", cancel_event)
        except RuntimeError:
            # Some platform_indexes distributions (notably aarch64 CUDA wheels)
            # have incomplete dependency wheels on the PyTorch index alone;
            # retry once with PyPI available as a second source.
            retry_command = torch_command + ["--extra-index-url", "https://pypi.org/simple"]
            _run(retry_command, repo,
                 progress, 30, 65, "Installing PyTorch", cancel_event)
    # BasicSR's sdist declares torch as a setup-time dependency. Disabling build
    # isolation lets it use the already-installed platform-specific PyTorch wheel.
    dependency_command = [str(python), "-m", "pip", "install", "--no-build-isolation"]
    torch_constraints = runtime / "system-torch-constraints.txt"
    if use_system_torch:
        torch_constraints.write_text(
            f"torch=={system_torch['torch']}\ntorchvision=={system_torch['torchvision']}\n"
            f"numpy=={system_torch['numpy']}\n",
            encoding="utf-8",
        )
        dependency_command.extend(["--constraint", str(torch_constraints)])
    dependency_command.extend(["-r", "requirements.txt", "ffmpeg-python"])
    try:
        _run(dependency_command, repo, progress, 67, 88,
             "Installing Real-ESRGAN dependencies", cancel_event)
    finally:
        torch_constraints.unlink(missing_ok=True)

    # BasicSR 1.4.x imports a torchvision module removed in newer releases.
    # The public functional API provides the same function and works across both.
    _patch_basicsr_torchvision_import(python)
    import_error = _runtime_import_error(python, repo)
    if import_error:
        raise RuntimeError("Engine dependencies installed, but Real-ESRGAN imports failed:\n" + import_error)
    progress(93, "Preparing cross-platform inference runner")
    _write_platform_video_runner(repo, runtime)
    _write_platform_image_runner(repo, runtime)
    progress(99, "Real-ESRGAN is ready")
    return python
