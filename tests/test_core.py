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
