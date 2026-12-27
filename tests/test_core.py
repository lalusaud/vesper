import json
import os
import time
from pathlib import Path
from unittest.mock import patch
import pytest
from upscaler.core.probe import probe_image, probe_video
from upscaler.core.pipeline import VideoPipeline

@patch("upscaler.core.probe.subprocess.run")
def test_probe_video_reads_stream_metadata(mock_run,tmp_path):
    p=tmp_path/"sample.mp4"; p.touch()
    mock_run.return_value.returncode=0
    mock_run.return_value.stdout=json.dumps({"streams":[{"codec_type":"video","width":1280,"height":720,"avg_frame_rate":"30000/1001","duration":"4.0"},{"codec_type":"audio"}],"format":{"duration":"4"}})
    info=probe_video(p)
    assert (info.width,info.height)==(1280,720)
    assert info.fps==pytest.approx(29.97, abs=1e-3) and info.has_audio

@patch("upscaler.core.probe.subprocess.run")
def test_probe_video_survives_unknown_frame_rate(mock_run,tmp_path):
    p=tmp_path/"sample.mp4"; p.touch()
    mock_run.return_value.returncode=0
    mock_run.return_value.stdout=json.dumps({"streams":[{"codec_type":"video","width":1920,"height":1080,"avg_frame_rate":"0/0"}],"format":{}})
    info=probe_video(p)
    assert info.fps==0.0

def test_parse_engine_progress_structured_and_fallback():
    from upscaler.core.backends import parse_engine_progress
    percent,status=parse_engine_progress('OVE-PROGRESS: {"completed": 30, "total": 120}')
    assert percent==25 and "30/120" in status
    assert parse_engine_progress('OVE-PROGRESS: {"completed": 150, "total": 120}') is None
    assert parse_engine_progress("irrelevant text") is None
    assert parse_engine_progress("model downloading  50%")[0]==50
    percent,status=parse_engine_progress("inference: 60/120 frames checkpointed")
    assert percent==50

def test_purge_expired_uploads(monkeypatch,tmp_path):
    from upscaler import web_server
    uploads=tmp_path/"uploads"; uploads.mkdir()
    old,fresh=uploads/"old.mp4",uploads/"fresh.mp4"
    old.write_bytes(b"x"); fresh.write_bytes(b"y")
    past=time.time()-1000
    os.utime(old,(past,past))
    monkeypatch.setattr(web_server,"UPLOAD_DIR",uploads)
    monkeypatch.setattr(web_server,"_upload_ttl_seconds",lambda: 900.0)
    assert web_server.purge_expired_uploads()==["old.mp4"]
    monkeypatch.setattr(web_server,"_upload_ttl_seconds",lambda: 0.0)
    assert web_server.purge_expired_uploads()==[]

def test_extra_origins_config(monkeypatch,tmp_path):
    from upscaler import web_server
    old_origins=set(web_server.ALLOWED_ORIGINS)
    old_hosts=set(web_server.ALLOWED_HOSTS)
    try:
        monkeypatch.setenv("VESPER_EXTRA_ORIGINS","http://spark-a:5174, http://spark-b:5174 ,")
        web_server._apply_extra_origins()
        assert "http://spark-a:5174" in web_server.ALLOWED_ORIGINS
        assert "spark-b:5174" in web_server.ALLOWED_HOSTS
    finally:
        web_server.ALLOWED_ORIGINS.clear(); web_server.ALLOWED_ORIGINS.update(old_origins)
        web_server.ALLOWED_HOSTS.clear(); web_server.ALLOWED_HOSTS.update(old_hosts)

def test_pipeline_rejects_unsupported_scale(tmp_path):
    class Backend: pass
    with pytest.raises(ValueError,match="Scale"):
        VideoPipeline(Backend()).process(tmp_path/"x.mp4",tmp_path/"out.mp4",3,lambda *_:None)

def test_seedvr2_catalog_entries():
    from upscaler.core.model_catalog import get_model, format_size
    model = get_model("seedvr2-3b-fp8")
    assert model.engine == "seedvr2" and model.minimum_gpu_mib >= 8 * 1024
    assert model.weights[0].filename == "seedvr2_ema_3b_fp8_e4m3fn.safetensors"
    assert "ema_vae_fp16.safetensors" in [w.filename for w in model.weights]
    assert model.estimated_bytes > 3 * 1024**3
    assert format_size(model.estimated_bytes).endswith("GiB")

def test_seedvr2_command_flags():
    from upscaler.core.backends import seedvr2_command
    cmd = seedvr2_command("/venv/python", Path("/engine/SeedVR2-CLI"), "/src/in.mp4", "/work/seedvr2.mp4",
                          "seedvr2_ema_3b_fp8_e4m3fn.safetensors", "/models", 720)
    assert cmd[0] == "/venv/python" and cmd[1].endswith("inference_cli.py")
    assert cmd[cmd.index("--attention_mode") + 1] == "sdpa"
    assert "--resume" in cmd and "--video_backend" in cmd
    assert cmd[cmd.index("--resolution") + 1] == "720"
    assert cmd[cmd.index("--model_dir") + 1] == "/models"

def test_seedvr2_unsupported_reason():
    from upscaler.core.model_catalog import get_model, seedvr2_unsupported_reason
    seedvr2 = get_model("seedvr2-3b-fp8")
    realesrgan = get_model("realesr-general-x4v3")
    assert seedvr2_unsupported_reason(realesrgan, False, "nvidia-smi not found", 0) is None
    assert "NVIDIA" in seedvr2_unsupported_reason(seedvr2, False, "nvidia-smi not found", 0)
    assert "8 GiB" in seedvr2_unsupported_reason(seedvr2, True, "Test GPU", 6 * 1024)
    assert seedvr2_unsupported_reason(seedvr2, True, "Test GPU", 24 * 1024) is None

@patch("upscaler.desktop_bridge.gpu_memory_info")
def test_models_report_unsupported_without_gpu(mock_gpu):
    from upscaler import desktop_bridge
    mock_gpu.return_value = (False, "nvidia-smi not found", 0)
    models = desktop_bridge._models()
    by_key = {model["key"]: model for model in models}
    assert "unsupported" in by_key["seedvr2-3b-fp8"]
    assert by_key["realesr-general-x4v3"]["unsupported"] is None

def test_preview_passthrough_keeps_jpeg_bytes(tmp_path):
    from upscaler import desktop_bridge
    raw = b"\xff\xd8\xff\xe0" + b"fake-jpeg-payload" * 40
    frame = tmp_path / "00000003.jpg"
    frame.write_bytes(raw)
    preview = desktop_bridge._preview(frame)
    assert preview and preview.startswith("data:image/jpeg;base64,")
    import base64 as b64
    assert b64.b64decode(preview.split(",", 1)[1]) == raw

def test_parse_engine_progress_seedvr2_resume_lines():
    from upscaler.core.backends import parse_engine_progress
    percent, status = parse_engine_progress("[RESUME] Saved checkpoint chunk 2/11 (33 frames)")
    assert percent == 18
    percent, _ = parse_engine_progress("[RESUME] Resuming from frame 33/72 (1/3 chunks already completed)")
    assert percent == 46
    assert parse_engine_progress("Phase 1: VAE encoding") is None

@patch("upscaler.core.probe.subprocess.run")
def test_probe_image_reads_dimensions(mock_run, tmp_path):
    p = tmp_path / "photo.png"; p.write_bytes(b"\x89PNG\r\n\x1a\n")
    mock_run.return_value.returncode = 0
    mock_run.return_value.stdout = json.dumps({"streams": [{"codec_type": "video", "width": 1920, "height": 1080}]})
    info = probe_image(p)
    assert (info.width, info.height) == (1920, 1080)

def test_probe_image_rejects_unknown_extension(tmp_path):
    p = tmp_path / "photo.avif"; p.write_bytes(b"x")
    with pytest.raises(ValueError, match="Unsupported image format"):
        probe_image(p)

@patch("upscaler.core.probe.subprocess.run")
def test_probe_video_applies_rotation_metadata(mock_run, tmp_path):
    p = tmp_path / "phone.mp4"; p.touch()
    mock_run.return_value.returncode = 0
    mock_run.return_value.stdout = json.dumps({"streams": [{"codec_type": "video", "width": 1920, "height": 1080,
        "avg_frame_rate": "30/1", "side_data_list": [{"side_type": "Display Matrix", "rotation": -90}]}], "format": {}})
    info = probe_video(p)
    assert (info.width, info.height) == (1080, 1920)

@patch("upscaler.core.probe.subprocess.run")
def test_probe_video_reads_rotate_tag(mock_run, tmp_path):
    p = tmp_path / "phone.mp4"; p.touch()
    mock_run.return_value.returncode = 0
    mock_run.return_value.stdout = json.dumps({"streams": [{"codec_type": "video", "width": 1920, "height": 1080,
        "avg_frame_rate": "30/1", "tags": {"rotate": "90"}}], "format": {}})
    info = probe_video(p)
    assert (info.width, info.height) == (1080, 1920)

@patch("upscaler.core.probe.subprocess.run")
def test_probe_video_keeps_landscape_dimensions(mock_run, tmp_path):
    p = tmp_path / "clip.mp4"; p.touch()
    mock_run.return_value.returncode = 0
    mock_run.return_value.stdout = json.dumps({"streams": [{"codec_type": "video", "width": 1920, "height": 1080,
        "avg_frame_rate": "30/1"}], "format": {}})
    info = probe_video(p)
    assert (info.width, info.height) == (1920, 1080)

def test_profile_output_size_orientation():
    from upscaler.core.profiles import profile_output_size
    # Landscape sources fit inside the profile box unchanged.
    assert profile_output_size(1920, 1080, "full_hd") == (1920, 1080, 1.0)
    assert profile_output_size(3840, 2160, "full_hd") == (1920, 1080, 0.5)
    # Portrait sources fit inside the profile with its dimensions swapped.
    assert profile_output_size(1080, 1920, "full_hd") == (1080, 1920, 1.0)
    assert profile_output_size(720, 1280, "full_hd") == (1080, 1920, 1.5)
    assert profile_output_size(1080, 1920, "4k") == (2160, 3840, 2.0)
    # 60 FPS retains source dimensions.
    assert profile_output_size(1080, 1920, "60fps") == (1080, 1920, 1.0)
    # Square sources are unaffected by the orientation swap.
    assert profile_output_size(1000, 1000, "full_hd") == (1080, 1080, 1.08)

def test_image_pipeline_rejects_60fps_profile(tmp_path):
    from upscaler.core.image_pipeline import ImagePipeline
    class Backend: pass
    with pytest.raises(ValueError, match="HD, Full HD, and 4K"):
        ImagePipeline(Backend()).process(tmp_path / "x.png", tmp_path / "out.png", "60fps", lambda *_: None)

def test_image_pipeline_fits_output_to_profile(tmp_path):
    from upscaler.core import image_pipeline
    from upscaler.core.image_pipeline import ImagePipeline
    from upscaler.core.probe import ImageInfo
    from upscaler.core.profiles import profile_output_size
    source = tmp_path / "photo.png"; source.write_bytes(b"x")
    output = tmp_path / "out.png"
    expected_width, expected_height, _ = profile_output_size(1000, 800, "full_hd")

    class FakeBackend:
        def run(self, source, work, scale, progress, tile=0):
            produced = work / f"{source.stem}_upscaled.png"
            produced.write_bytes(b"fake-upscaled")
            return produced

    def fake_probe(path, ffprobe="ffprobe"):
        return ImageInfo(1000, 800) if Path(path) == source else ImageInfo(4000, 3200)

    class FakeResult:
        returncode = 0
        stderr = ""
        stdout = ""

    def run_command(command, **kwargs):
        Path(command[-1]).write_bytes(b"resized")
        return FakeResult()

    with patch.object(image_pipeline, "probe_image", fake_probe):
        with patch("upscaler.core.image_pipeline.subprocess.run", side_effect=run_command) as mock_run:
            result = ImagePipeline(FakeBackend()).process(source, output, "full_hd", lambda *_: None)
    assert result == output
    assert output.read_bytes() == b"resized"
    command = mock_run.call_args[0][0]
    assert command[command.index("-vf") + 1] == f"scale={expected_width}:{expected_height}:flags=lanczos"
    assert not (tmp_path / ".out_image_work").exists()

def test_image_pipeline_copies_when_dimensions_match(tmp_path):
    from upscaler.core import image_pipeline
    from upscaler.core.image_pipeline import ImagePipeline
    from upscaler.core.probe import ImageInfo
    source = tmp_path / "photo.png"; source.write_bytes(b"x")
    output = tmp_path / "out.png"

    class FakeBackend:
        def run(self, source, work, scale, progress, tile=0):
            produced = work / f"{source.stem}_upscaled.png"
            produced.write_bytes(b"fake-upscaled")
            return produced

    def fake_probe(path, ffprobe="ffprobe"):
        return ImageInfo(640, 360) if Path(path) == source else ImageInfo(1280, 720)

    with patch.object(image_pipeline, "probe_image", fake_probe):
        with patch("upscaler.core.image_pipeline.subprocess.run") as mock_run:
            result = ImagePipeline(FakeBackend()).process(source, output, "hd", lambda *_: None)
    assert result == output
    assert output.read_bytes() == b"fake-upscaled"
    mock_run.assert_not_called()

def test_write_platform_image_runner(tmp_path):
    from upscaler.core import engine_setup
    repo = tmp_path / "repo"; repo.mkdir()
    fake_upstream = "\n".join([
        engine_setup._IMAGE_IMPORT_ANCHOR.rstrip("\n"),
        "from basicsr.archs.rrdbnet_arch import RRDBNet",
        "",
        "def main():",
        engine_setup._IMAGE_RESTORER_ANCHOR,
        "    for idx, path in enumerate(paths):",
        engine_setup._IMAGE_READ_ANCHOR,
        "            img_mode = 'RGBA'",
        "        else:",
        "            img_mode = None",
        "        try:",
        "            output, _ = upsampler.enhance(img)",
        engine_setup._IMAGE_ERROR_ANCHOR,
        "        else:",
        engine_setup._IMAGE_SAVE_ANCHOR,
    ]) + "\n"
    (repo / "inference_realesrgan.py").write_text(fake_upstream)
    patched = engine_setup._write_platform_image_runner(repo, tmp_path / "runtime")
    text = patched.read_text()
    assert patched.name == "inference_realesrgan_image.py"
    assert "import torch" in text
    assert "torch.backends.mps.is_available()" in text
    assert "half=(device.type == 'cuda' and not args.fp32)" in text
    assert "device=device" in text
    assert "raise SystemExit(1)" in text
    assert "Could not read the input image" in text
    assert "Could not save the upscaled image" in text
    import ast
    ast.parse(text)

def test_write_platform_image_runner_rejects_changed_upstream(tmp_path):
    from upscaler.core import engine_setup
    repo = tmp_path / "repo"; repo.mkdir()
    (repo / "inference_realesrgan.py").write_text("print('upstream changed')\n")
    with pytest.raises(RuntimeError, match="cannot adapt it safely"):
        engine_setup._write_platform_image_runner(repo, tmp_path / "runtime")

def test_start_image_process_rejects_video_only_models(monkeypatch):
    from upscaler import desktop_bridge
    monkeypatch.setattr(desktop_bridge, "enabled_models", lambda directory: {})
    base = {"source": "/tmp/photo.png", "output": "/tmp/out.png"}
    with pytest.raises(ValueError, match="Real-ESRGAN"):
        desktop_bridge._handle("start_image_process", {**base, "model": "rife-60fps", "profile": "full_hd"})
    with pytest.raises(ValueError, match="Real-ESRGAN"):
        desktop_bridge._handle("start_image_process", {**base, "model": "seedvr2-3b-fp8", "profile": "full_hd"})
    with pytest.raises(ValueError, match="Full HD, and 4K"):
        desktop_bridge._handle("start_image_process", {**base, "model": "realesr-general-x4v3", "profile": "60fps"})
    with pytest.raises(ValueError, match="PNG"):
        desktop_bridge._handle("start_image_process", {**base, "output": "/tmp/out.jpg", "model": "realesr-general-x4v3", "profile": "full_hd"})

def test_web_server_output_and_paths_support_images(monkeypatch, tmp_path):
    from upscaler import web_server
    uploads = tmp_path / "uploads"; uploads.mkdir()
    outputs = tmp_path / "outputs"; outputs.mkdir()
    monkeypatch.setattr(web_server, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(web_server, "OUTPUT_DIR", outputs)
    handler = web_server.BrowserHandler.__new__(web_server.BrowserHandler)
    assert handler._new_output("photo_enhanced.png").name == "photo_enhanced.png"
    assert handler._new_output("photo.jpg").suffix == ".mp4"
    (outputs / "photo_enhanced.png").write_bytes(b"x")
    assert handler._new_output("photo_enhanced.png").name == "photo_enhanced_2.png"
    params = {"path": str(uploads / "photo.png")}
    handler._validate_request_paths("probe_image", params)
    assert params["path"].endswith("photo.png")
    handler._validate_request_paths("start_image_process",
                                    {"source": str(uploads / "photo.png"), "output": str(outputs / "out.png")})
    with pytest.raises(ValueError):
        handler._validate_request_paths("start_image_process",
                                        {"source": "/etc/passwd", "output": str(outputs / "out.png")})

_FAKE_IMAGE_SCRIPT = """
import argparse, os
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument('-i', '--input', required=True)
parser.add_argument('-n', '--model_name', required=True)
parser.add_argument('-o', '--output', required=True)
parser.add_argument('-s', '--outscale', type=float, required=True)
parser.add_argument('--suffix', default='out')
parser.add_argument('--ext', default='auto')
parser.add_argument('-t', '--tile', type=int, default=0)
args = parser.parse_args()
os.makedirs(args.output, exist_ok=True)
stem = Path(args.input).stem
target = Path(args.output) / f"{stem}_{args.suffix}.png"
target.write_bytes(b"fake-upscaled-png")
print(f"Saved {target}", flush=True)
"""

def _image_backend(tmp_path, script_text):
    import sys
    from upscaler.core.backends import RealESRGANImageBackend
    repo = tmp_path / "repo"; repo.mkdir(exist_ok=True)
    runtime = tmp_path / "runtime"; runtime.mkdir(exist_ok=True)
    script = runtime / "inference_realesrgan_image.py"
    script.write_text(script_text)
    backend = RealESRGANImageBackend(repo, python=sys.executable,
                                     model_name="realesr-general-x4v3", runtime=runtime)
    backend.script_path = script
    return backend

def test_image_backend_runs_script_and_finds_output(tmp_path):
    backend = _image_backend(tmp_path, _FAKE_IMAGE_SCRIPT)
    source = tmp_path / "photo.png"; source.write_bytes(b"x")
    work = tmp_path / "work"
    with patch("upscaler.core.backends.download_model"), \
         patch("upscaler.core.backends.expose_weights_to_upstream"):
        produced = backend.run(source, work, 2.0, lambda *_: None)
    assert produced == work / "photo_upscaled.png"
    assert produced.read_bytes() == b"fake-upscaled-png"

def test_image_backend_reports_engine_failure(tmp_path):
    backend = _image_backend(tmp_path, "import sys\nprint('engine boom', file=sys.stderr)\nsys.exit(3)\n")
    source = tmp_path / "photo.png"; source.write_bytes(b"x")
    with patch("upscaler.core.backends.download_model"), \
         patch("upscaler.core.backends.expose_weights_to_upstream"):
        with pytest.raises(RuntimeError, match="exited with status 3"):
            backend.run(source, tmp_path / "work", 2.0, lambda *_: None)

def test_vesper_data_dir_relocates_writable_dirs(tmp_path):
    import subprocess
    import sys
    project_root = Path(__file__).resolve().parents[1]
    code = ("from upscaler.core import engine_setup, model_catalog; from upscaler import web_server; "
            "print(engine_setup.ENGINE_DIR); print(model_catalog.MODELS_DIR); print(web_server.WEB_DATA_DIR)")
    env = dict(os.environ, VESPER_DATA_DIR=str(tmp_path))
    result = subprocess.run([sys.executable, "-c", code], capture_output=True,
                            text=True, env=env, cwd=str(project_root))
    assert result.returncode == 0, result.stderr
    lines = result.stdout.strip().splitlines()
    assert lines[0] == str(tmp_path / "engine")
    assert lines[1] == str(tmp_path / "models")
    assert lines[2] == str(tmp_path / "web-data")
