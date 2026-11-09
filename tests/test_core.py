import json
import os
import time
from pathlib import Path
from unittest.mock import patch
import pytest
from upscaler.core.probe import probe_video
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
